from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id, iter_scene_objects

from ..spatial_constraints import (
    aabb_overlap_ratio_xz,
    build_room_context,
    center_distance,
    collect_scene_object_views,
    direction_relation_holds,
    last_non_stopword_token,
    minimal_angle_difference_degrees,
    min_distance_to_walls,
)
from .scene_graph_schema import (
    SceneGraphDependency,
    SceneGraphEdge,
    SceneGraphGroup,
    SceneGraphNode,
    SceneGraphSnapshot,
)


_ROOM_TYPE_ANCHOR_KEYWORDS = {
    "bedroom": ("bed",),
    "livingroom": ("sofa",),
    "diningroom": ("table",),
    "studyroom": ("desk", "bookshelf"),
    "office": ("desk", "conference table"),
    "gym": ("bench",),
    "entertainmentroom": ("tv stand",),
}
_ROOM_TYPE_MAX_ANCHORS = {
    "bedroom": 2,
    "livingroom": 2,
    "diningroom": 1,
    "studyroom": 2,
    "office": 2,
    "gym": 2,
    "entertainmentroom": 2,
}
_COMMON_ANCHOR_KEYWORDS = (
    "bed",
    "sofa",
    "table",
    "desk",
    "conference table",
    "bench",
    "tv stand",
)
_READING_CORNER_TABLE_TOKENS = {"table", "side", "stand"}
_READING_CORNER_LAMP_TOKENS = {"lamp"}
_READING_CORNER_CHAIR_TOKENS = {"chair", "armchair", "accent"}


@dataclass(slots=True)
class SceneGraphBuilderConfig:
    near_ratio: float = 0.35
    far_ratio: float = 0.45
    against_wall_distance_max: float = 0.18
    direction_tolerance: float = 0.10
    on_top_vertical_tolerance: float = 0.12
    on_top_overlap_ratio_min: float = 0.20
    under_support_vertical_clearance_min: float = 0.05
    under_support_overlap_ratio_min: float = 0.20
    under_support_center_below_tolerance: float = 0.02
    parallel_tolerance_degrees: float = 15.0
    max_near_neighbors_per_object: int = 1
    include_far_edges: bool = False
    anchor_relation_max_distance: float = 2.4
    local_pair_max_distance: float = 1.35
    reading_corner_max_distance: float = 1.6
    desk_cluster_max_distance: float = 1.8


class SceneGraphBuilder:
    def __init__(self, config: SceneGraphBuilderConfig | None = None) -> None:
        self.config = config or SceneGraphBuilderConfig()

    def build(
        self,
        scene: dict[str, Any],
        *,
        room_type: str = "",
        scene_id: str = "",
        version: int = 0,
        last_updated_turn: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> SceneGraphSnapshot:
        scene = ensure_scene_object_uids(scene)
        object_views = collect_scene_object_views(scene)
        room = build_room_context(scene)
        view_by_id = {item.uid: item for item in object_views}
        object_lookup = {
            get_object_instance_id(obj): obj
            for obj in iter_scene_objects(scene)
            if get_object_instance_id(obj)
        }
        anchors = _extract_anchor_ids(scene, room_type=room_type)

        nodes = self._build_nodes(scene, view_by_id=view_by_id, anchors=anchors, room_type=room_type)
        edges = self._build_edges(
            scene,
            object_views=object_views,
            object_lookup=object_lookup,
            anchors=anchors,
            room=room,
        )
        groups = self._build_groups(object_views=object_views, anchors=anchors)
        dependencies = self._build_dependencies(
            edges=edges,
            anchors=anchors,
            object_views=object_views,
            groups=groups,
        )
        diagnostics = self._build_diagnostics(
            object_views=object_views,
            edges=edges,
            dependencies=dependencies,
        )

        return SceneGraphSnapshot(
            scene_id=scene_id or str(scene.get("scene_id") or "scene_graph"),
            version=version,
            last_updated_turn=last_updated_turn,
            room_type=room_type,
            nodes=nodes,
            edges=edges,
            dependencies=dependencies,
            anchors=anchors,
            groups=groups,
            diagnostics=diagnostics,
            metadata=dict(metadata or {}),
        )

    def _build_nodes(
        self,
        scene: dict[str, Any],
        *,
        view_by_id: dict[str, Any],
        anchors: list[str],
        room_type: str,
    ) -> list[SceneGraphNode]:
        nodes: list[SceneGraphNode] = []
        for obj in iter_scene_objects(scene):
            object_id = get_object_instance_id(obj)
            if not object_id:
                continue
            desc = _get_object_description(obj)
            canonical_type = _infer_canonical_type(desc)
            node_type = _infer_node_type(canonical_type)
            role_tags: list[str] = []
            if object_id in anchors:
                role_tags.append("scene_anchor")
            if canonical_type == "bed" and object_id in anchors:
                role_tags.append("bed_anchor")
            view = view_by_id.get(object_id)
            nodes.append(
                SceneGraphNode(
                    id=object_id,
                    node_type=node_type,
                    label=desc,
                    canonical_type=canonical_type,
                    role_tags=role_tags,
                    pos=[],
                    rot=_normalize_vector(obj.get("rot")),
                    size=_normalize_vector(obj.get("size")),
                    metadata={},
                )
            )
            if view is not None:
                nodes[-1].pos = [round(view.center_x, 4), round(view.bottom_y, 4), round(view.center_z, 4)]

        room = build_room_context(scene)
        if room is not None:
            for wall in room.walls:
                nodes.append(
                    SceneGraphNode(
                        id=wall.id,
                        node_type="wall",
                        label=f"{wall.direction} wall",
                        canonical_type="wall",
                        role_tags=[f"wall_{wall.direction}"],
                        pos=[],
                        rot=[],
                        size=[],
                        metadata={
                            "direction": wall.direction,
                            "segment": [
                                [round(wall.start[0], 4), round(wall.start[1], 4)],
                                [round(wall.end[0], 4), round(wall.end[1], 4)],
                            ],
                        },
                    )
                )
        return nodes

    def _build_edges(
        self,
        scene: dict[str, Any],
        *,
        object_views: list[Any],
        object_lookup: dict[str, dict[str, Any]],
        anchors: list[str],
        room: Any,
    ) -> list[SceneGraphEdge]:
        edges: list[SceneGraphEdge] = []
        seen_keys: set[tuple[str, str, str]] = set()
        anchor_set = set(anchors)
        view_by_id = {item.uid: item for item in object_views}

        def add_edge(edge: SceneGraphEdge) -> None:
            key = (edge.source, edge.target, edge.relation)
            if edge.source == edge.target or key in seen_keys:
                return
            seen_keys.add(key)
            edges.append(edge)

        near_threshold = _relation_threshold(room, self.config.near_ratio, fallback=1.25)
        far_threshold = _relation_threshold(room, self.config.far_ratio, fallback=2.0)
        anchor_distance_limit = max(self.config.anchor_relation_max_distance, near_threshold)

        for obj in object_lookup.values():
            object_id = get_object_instance_id(obj)
            if not object_id:
                continue
            placement = obj.get("placement")
            if not isinstance(placement, dict):
                continue
            mode = str(placement.get("mode") or "").strip().lower()
            support_uid = str(placement.get("support_uid") or "").strip()
            if mode == "on_top_surface" and support_uid:
                add_edge(
                    SceneGraphEdge(
                        source=object_id,
                        target=support_uid,
                        relation="on_top_of",
                        source_type="placement",
                        confidence=0.99,
                    )
                )
            wall_id = str(placement.get("wall_id") or "").strip()
            if mode == "mount_on_wall" and wall_id:
                add_edge(
                    SceneGraphEdge(
                        source=object_id,
                        target=wall_id,
                        relation="against_wall",
                        source_type="placement",
                        confidence=0.99,
                    )
                )

        for subject in object_views:
            if subject.uid not in anchor_set:
                anchor_candidates = [
                    (center_distance(subject, target), target)
                    for target in object_views
                    if target.uid in anchor_set and target.uid != subject.uid
                ]
                anchor_candidates.sort(key=lambda item: (item[0], item[1].uid))
                for distance, target in anchor_candidates[:1]:
                    if distance > anchor_distance_limit:
                        continue
                    if distance <= near_threshold:
                        add_edge(
                            SceneGraphEdge(
                                source=subject.uid,
                                target=target.uid,
                                relation="near",
                                source_type="rule",
                                confidence=_distance_confidence(distance, near_threshold),
                                qualifiers={"distance_m": round(distance, 3)},
                            )
                        )
                    for relation in ("left_of", "right_of", "front_of", "behind"):
                        if direction_relation_holds(relation, subject, target, self.config.direction_tolerance):
                            add_edge(
                                SceneGraphEdge(
                                    source=subject.uid,
                                    target=target.uid,
                                    relation=relation,
                                    source_type="rule",
                                    confidence=0.8,
                                    qualifiers={"distance_m": round(distance, 3)},
                                )
                            )
                    yaw_diff = minimal_angle_difference_degrees(subject.yaw, target.yaw)
                    if yaw_diff <= self.config.parallel_tolerance_degrees:
                        add_edge(
                            SceneGraphEdge(
                                source=subject.uid,
                                target=target.uid,
                                relation="parallel_to",
                                source_type="rule",
                                confidence=0.85,
                                qualifiers={"yaw_diff_deg": round(yaw_diff, 3)},
                            )
                        )

            local_neighbors = [
                (center_distance(subject, target), target)
                for target in object_views
                if target.uid != subject.uid
                and target.uid not in anchor_set
                and _is_likely_local_pair(subject, target)
            ]
            local_neighbors.sort(key=lambda item: (item[0], item[1].uid))
            for distance, target in local_neighbors[: self.config.max_near_neighbors_per_object]:
                if distance > self.config.local_pair_max_distance:
                    continue
                if distance <= near_threshold:
                    add_edge(
                        SceneGraphEdge(
                            source=subject.uid,
                            target=target.uid,
                            relation="near",
                            source_type="rule",
                            confidence=_distance_confidence(distance, near_threshold),
                            qualifiers={"distance_m": round(distance, 3)},
                        )
                    )

            on_top_target = _best_on_top_target(subject, object_views, self.config, existing_edges=edges)
            if on_top_target is not None:
                add_edge(
                    SceneGraphEdge(
                        source=subject.uid,
                        target=on_top_target.uid,
                        relation="on_top_of",
                        source_type="rule",
                        confidence=0.9,
                    )
                )

            under_support_target = _best_under_support_target(subject, object_views, self.config)
            if under_support_target is not None:
                add_edge(
                    SceneGraphEdge(
                        source=subject.uid,
                        target=under_support_target.uid,
                        relation="under_support",
                        source_type="rule",
                        confidence=0.85,
                    )
                )

            if room is not None and room.walls:
                wall_distance = min_distance_to_walls(subject, room.walls)
                if wall_distance <= self.config.against_wall_distance_max:
                    nearest_wall = min(
                        room.walls,
                        key=lambda wall: _distance_to_wall(subject, wall),
                    )
                    add_edge(
                        SceneGraphEdge(
                            source=subject.uid,
                            target=nearest_wall.id,
                            relation="against_wall",
                            source_type="rule",
                            confidence=_distance_confidence(
                                wall_distance,
                                self.config.against_wall_distance_max,
                            ),
                            qualifiers={"wall_distance_m": round(wall_distance, 3)},
                        )
                    )

        if self.config.include_far_edges:
            for anchor_id in anchors:
                anchor_view = view_by_id.get(anchor_id)
                if anchor_view is None:
                    continue
                far_candidates = [
                    (center_distance(anchor_view, target), target)
                    for target in object_views
                    if target.uid != anchor_id and target.uid not in anchor_set
                ]
                far_candidates.sort(key=lambda item: (-item[0], item[1].uid))
                if far_candidates and far_candidates[0][0] >= far_threshold:
                    far_distance, far_target = far_candidates[0]
                    add_edge(
                        SceneGraphEdge(
                            source=anchor_id,
                            target=far_target.uid,
                            relation="far",
                            source_type="rule",
                            confidence=0.75,
                            qualifiers={"distance_m": round(far_distance, 3)},
                        )
                    )

        return edges

    def _build_dependencies(
        self,
        *,
        edges: list[SceneGraphEdge],
        anchors: list[str],
        object_views: list[Any],
        groups: list[SceneGraphGroup],
    ) -> list[SceneGraphDependency]:
        dependencies: list[SceneGraphDependency] = []
        seen_keys: set[tuple[str, str, str]] = set()
        view_by_id = {item.uid: item for item in object_views}

        def add_dependency(item: SceneGraphDependency) -> None:
            key = (item.source, item.target, item.dependency_type)
            if item.source == item.target or key in seen_keys:
                return
            seen_keys.add(key)
            dependencies.append(item)

        for edge in edges:
            if edge.relation == "on_top_of":
                add_dependency(
                    SceneGraphDependency(
                        source=edge.source,
                        target=edge.target,
                        dependency_type="support_dependency",
                        strength="strong",
                        source_type=edge.source_type,
                    )
                )
            elif edge.relation == "under_support":
                add_dependency(
                    SceneGraphDependency(
                        source=edge.source,
                        target=edge.target,
                        dependency_type="support_dependency",
                        strength="medium",
                        source_type=edge.source_type,
                    )
                )
            elif edge.relation == "against_wall" and edge.target.startswith("wall_"):
                add_dependency(
                    SceneGraphDependency(
                        source=edge.source,
                        target=edge.target,
                        dependency_type="wall_dependency",
                        strength="strong" if edge.source_type == "placement" else "medium",
                        source_type=edge.source_type,
                    )
                )
            elif (
                edge.source not in anchors
                and edge.target in anchors
                and edge.relation in {"left_of", "right_of", "front_of", "behind", "near"}
            ):
                strength = "strong" if edge.relation in {"left_of", "right_of"} else "medium"
                add_dependency(
                    SceneGraphDependency(
                        source=edge.source,
                        target=edge.target,
                        dependency_type="anchor_dependency",
                        strength=strength,
                        source_type=edge.source_type,
                        qualifiers={"relation": edge.relation},
                    )
                )

        bed_anchor_ids = [anchor_id for anchor_id in anchors if _view_matches_type(view_by_id.get(anchor_id), "bed")]
        for bed_id in bed_anchor_ids:
            left = _pick_directional_neighbor(
                bed_id,
                edges,
                relation="left_of",
                preferred_type="nightstand",
                view_by_id=view_by_id,
            )
            right = _pick_directional_neighbor(
                bed_id,
                edges,
                relation="right_of",
                preferred_type="nightstand",
                view_by_id=view_by_id,
            )
            for member_id in (left, right):
                if member_id:
                    add_dependency(
                        SceneGraphDependency(
                            source=member_id,
                            target=bed_id,
                            dependency_type="motif_dependency",
                            strength="strong",
                            source_type="inferred",
                            qualifiers={"pattern": "bed_setup"},
                        )
                    )
        for group in groups:
            if not group.anchor_ids:
                continue
            primary_anchor = group.anchor_ids[0]
            for member_id in group.members:
                if member_id == primary_anchor:
                    continue
                add_dependency(
                    SceneGraphDependency(
                        source=member_id,
                        target=primary_anchor,
                        dependency_type="motif_dependency",
                        strength="strong" if group.pattern == "bed_setup" else "medium",
                        source_type="inferred",
                        qualifiers={"pattern": group.pattern or group.group_type},
                    )
                )
        return dependencies

    def _build_groups(
        self,
        *,
        object_views: list[Any],
        anchors: list[str],
    ) -> list[SceneGraphGroup]:
        groups: list[SceneGraphGroup] = []
        view_by_id = {item.uid: item for item in object_views}

        for anchor_id in anchors:
            anchor_view = view_by_id.get(anchor_id)
            if anchor_view is None:
                continue
            if "bed" in anchor_view.tokens:
                candidate_ids = [
                    item.uid
                    for item in object_views
                    if item.uid != anchor_id
                    and "nightstand" in item.tokens
                    and center_distance(item, anchor_view) <= self.config.anchor_relation_max_distance
                ]
                if candidate_ids:
                    groups.append(
                        SceneGraphGroup(
                            group_id=f"group_{anchor_id}_bed_setup",
                            group_type="motif_candidate",
                            members=_dedupe_preserve_order([anchor_id, *sorted(candidate_ids)]),
                            pattern="bed_setup",
                            anchor_ids=[anchor_id],
                        )
                    )
            elif "desk" in anchor_view.tokens:
                candidate_ids = [
                    item.uid
                    for item in object_views
                    if item.uid != anchor_id
                    and (
                        "chair" in item.tokens
                        or "lamp" in item.tokens
                        or "monitor" in item.tokens
                        or "mirror" in item.tokens
                    )
                    and center_distance(item, anchor_view) <= self.config.desk_cluster_max_distance
                ]
                if candidate_ids:
                    groups.append(
                        SceneGraphGroup(
                            group_id=f"group_{anchor_id}_desk_area",
                            group_type="anchor_neighborhood",
                            members=_dedupe_preserve_order([anchor_id, *sorted(candidate_ids)]),
                            pattern="desk_area",
                            anchor_ids=[anchor_id],
                        )
                    )

        for item in object_views:
            if not _is_reading_corner_chair(item):
                continue
            nearby_table_ids = [
                other.uid
                for other in object_views
                if other.uid != item.uid
                and _is_reading_corner_table(other)
                and center_distance(item, other) <= self.config.reading_corner_max_distance
            ]
            nearby_lamp_ids = [
                other.uid
                for other in object_views
                if other.uid != item.uid
                and _is_reading_corner_lamp(other)
                and center_distance(item, other) <= self.config.reading_corner_max_distance
            ]
            members = _dedupe_preserve_order([item.uid, *sorted(nearby_table_ids), *sorted(nearby_lamp_ids)])
            if len(members) >= 3:
                groups.append(
                    SceneGraphGroup(
                        group_id=f"group_{item.uid}_reading_corner",
                        group_type="motif_candidate",
                        members=members,
                        pattern="reading_corner",
                        anchor_ids=[item.uid],
                    )
                )
        return groups

    def _build_diagnostics(
        self,
        *,
        object_views: list[Any],
        edges: list[SceneGraphEdge],
        dependencies: list[SceneGraphDependency],
    ) -> list[str]:
        edge_counts = defaultdict(int)
        for edge in edges:
            edge_counts[edge.relation] += 1
        diagnostics = [
            f"scene graph contains {len(object_views)} object nodes",
            f"scene graph extracted {len(edges)} relation edges",
            f"scene graph extracted {len(dependencies)} dependency edges",
        ]
        for relation in sorted(edge_counts):
            diagnostics.append(f"{relation}: {edge_counts[relation]}")
        return diagnostics[:10]


def _extract_anchor_ids(scene: dict[str, Any], *, room_type: str = "") -> list[str]:
    normalized_room_type = str(room_type or scene.get("room_type") or "").strip().lower()
    room_keywords = _ROOM_TYPE_ANCHOR_KEYWORDS.get(normalized_room_type)
    scene_objects = list(iter_scene_objects(scene))
    anchors: list[str] = []
    seen_ids: set[str] = set()

    if room_keywords:
        max_anchors = _ROOM_TYPE_MAX_ANCHORS.get(normalized_room_type, 2)
        for keyword in room_keywords:
            for obj in scene_objects:
                object_id = get_object_instance_id(obj)
                description = _get_object_description(obj).lower()
                if not object_id or object_id in seen_ids:
                    continue
                if keyword in description:
                    anchors.append(object_id)
                    seen_ids.add(object_id)
                    break
            if len(anchors) >= max_anchors:
                break
        return anchors

    for obj in scene_objects:
        object_id = get_object_instance_id(obj)
        description = _get_object_description(obj).lower()
        if not object_id:
            continue
        if any(keyword in description for keyword in _COMMON_ANCHOR_KEYWORDS):
            anchors.append(object_id)
    return _dedupe_preserve_order(anchors)[:2]


def _get_object_description(obj: dict[str, Any]) -> str:
    for key in ("desc", "object_description", "name", "category"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _infer_canonical_type(description: str) -> str:
    token = last_non_stopword_token(description)
    return token or description.strip().lower()


def _infer_node_type(canonical_type: str) -> str:
    if canonical_type == "window":
        return "window"
    if canonical_type == "door":
        return "door"
    return "object"


def _normalize_vector(value: Any) -> list[float]:
    if not isinstance(value, list):
        return []
    output: list[float] = []
    for item in value:
        try:
            output.append(float(item))
        except Exception:
            output.append(0.0)
    return output


def _relation_threshold(room: Any, ratio: float, *, fallback: float) -> float:
    if room is None:
        return fallback
    return max(float(getattr(room, "scale", fallback)) * ratio, 0.01)


def _distance_confidence(distance: float, threshold: float) -> float:
    if threshold <= 1e-6:
        return 0.5
    ratio = max(0.0, min(1.0, 1.0 - distance / threshold))
    return round(0.5 + ratio * 0.49, 3)


def _is_likely_local_pair(subject: Any, target: Any) -> bool:
    subject_tokens = getattr(subject, "tokens", set())
    target_tokens = getattr(target, "tokens", set())
    if not subject_tokens or not target_tokens:
        return False
    chair_tokens = {"chair", "armchair", "accent"}
    table_tokens = {"table", "side", "desk", "nightstand", "stand"}
    lamp_tokens = {"lamp"}
    monitor_tokens = {"monitor"}
    mirror_tokens = {"mirror"}

    return bool(
        (subject_tokens & chair_tokens and target_tokens & table_tokens)
        or (target_tokens & chair_tokens and subject_tokens & table_tokens)
        or (subject_tokens & chair_tokens and target_tokens & lamp_tokens)
        or (target_tokens & chair_tokens and subject_tokens & lamp_tokens)
        or (subject_tokens & table_tokens and target_tokens & lamp_tokens)
        or (target_tokens & table_tokens and subject_tokens & lamp_tokens)
        or (subject_tokens & monitor_tokens and "desk" in target_tokens)
        or (target_tokens & monitor_tokens and "desk" in subject_tokens)
        or (subject_tokens & mirror_tokens and "desk" in target_tokens)
        or (target_tokens & mirror_tokens and "desk" in subject_tokens)
    )


def _best_on_top_target(subject: Any, object_views: list[Any], config: SceneGraphBuilderConfig, *, existing_edges: list[SceneGraphEdge]) -> Any | None:
    if any(edge.source == subject.uid and edge.relation == "on_top_of" for edge in existing_edges):
        return None
    candidates: list[tuple[float, Any]] = []
    for target in object_views:
        if subject.uid == target.uid:
            continue
        vertical_gap = abs(subject.bottom_y - target.top_y)
        overlap_ratio = aabb_overlap_ratio_xz(subject, target)
        if (
            vertical_gap <= config.on_top_vertical_tolerance
            and overlap_ratio >= config.on_top_overlap_ratio_min
            and subject.center_y >= target.center_y
        ):
            candidates.append((overlap_ratio - vertical_gap, target))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1].uid))
    return candidates[0][1]


def _best_under_support_target(subject: Any, object_views: list[Any], config: SceneGraphBuilderConfig) -> Any | None:
    candidates: list[tuple[float, Any]] = []
    for target in object_views:
        if subject.uid == target.uid:
            continue
        overlap_ratio = aabb_overlap_ratio_xz(subject, target)
        top_clearance = target.top_y - subject.top_y
        center_offset = target.center_y - subject.center_y
        if (
            overlap_ratio >= config.under_support_overlap_ratio_min
            and top_clearance >= config.under_support_vertical_clearance_min
            and center_offset >= config.under_support_center_below_tolerance
            and subject.center_y < target.center_y
        ):
            candidates.append((overlap_ratio + center_offset, target))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1].uid))
    return candidates[0][1]


def _distance_to_wall(subject: Any, wall: Any) -> float:
    from ..spatial_constraints import point_to_segment_distance

    return point_to_segment_distance(subject.center_x, subject.center_z, wall.start, wall.end)


def _pick_directional_neighbor(
    anchor_id: str,
    edges: list[SceneGraphEdge],
    *,
    relation: str,
    preferred_type: str,
    view_by_id: dict[str, Any],
) -> str:
    candidates: list[str] = []
    for edge in edges:
        if edge.target != anchor_id or edge.relation != relation:
            continue
        view = view_by_id.get(edge.source)
        if view is None:
            continue
        if preferred_type in view.tokens:
            candidates.append(edge.source)
    return sorted(candidates)[0] if candidates else ""


def _view_matches_type(view: Any, canonical_type: str) -> bool:
    if view is None:
        return False
    return canonical_type in getattr(view, "tokens", set())


def _is_reading_corner_chair(view: Any) -> bool:
    return bool(getattr(view, "tokens", set()) & _READING_CORNER_CHAIR_TOKENS)


def _is_reading_corner_table(view: Any) -> bool:
    tokens = getattr(view, "tokens", set())
    return bool(tokens & _READING_CORNER_TABLE_TOKENS)


def _is_reading_corner_lamp(view: Any) -> bool:
    return bool(getattr(view, "tokens", set()) & _READING_CORNER_LAMP_TOKENS)


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output
