from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, MultiPoint, Polygon
import trimesh
from scipy.spatial.transform import Rotation as R
from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id

from eval.myeval import (
    check_object_out_of_bounds,
    create_floor_polygon,
    create_room_mesh,
    find_objaverse_glb,
    get_object_field,
    parse_scene_data,
)

from .spatial_constraints import extract_wall_segments
from .schemas import (
    DesignBrief,
    PhysicsCollision,
    PhysicsEvaluation,
    PhysicsOptimizationResult,
    PhysicsOutOfBounds,
    WorkingMemory,
)


# Ignore sub-millimeter mesh-bound jitter so we do not turn floating-point
# roundoff (for example, -1e-17m below the floor) into a blocking height issue.
_HEIGHT_BOUNDS_EPSILON = 1e-4


@dataclass(slots=True)
class PhysicsEvaluatorConfig:
    models_base_path: str = ""
    collision_tolerance: float = 0.0
    max_issue_count: int = 3
    prefer_real_mesh: bool = True
    support_contact_depth_cm_max: float = 2.0
    support_contact_vertical_tol: float = 0.03
    support_contact_overlap_ratio_min: float = 0.15
    minor_collision_depth_cm_max: float = 3.0
    severe_collision_overlap_ratio_xy_min: float = 0.3


@dataclass(slots=True)
class PhysicsOptimizerConfig:
    models_base_path: str = ""
    collision_tolerance: float = 0.01
    max_steps: int = 5
    shift_step: float = 0.2
    shift_attempt_scales: tuple[float, ...] = (0.5, 1.0)
    rotation_attempt_degrees: tuple[float, ...] = (-10.0, -5.0, 5.0, 10.0)
    prefer_real_mesh: bool = True
    max_issue_count: int = 3
    allow_deletion: bool = False
    deletion_requires_recent_addition: bool = True
    support_contact_depth_cm_max: float = 2.0
    support_contact_vertical_tol: float = 0.03
    support_contact_overlap_ratio_min: float = 0.15
    minor_collision_depth_cm_max: float = 3.0
    severe_collision_overlap_ratio_xy_min: float = 0.3


@dataclass(slots=True)
class PhysicsMeshCache:
    resolved_model_paths: dict[tuple[Any, ...], str] = field(default_factory=dict)
    base_meshes: dict[tuple[Any, ...], trimesh.Trimesh] = field(default_factory=dict)
    template_meshes: dict[tuple[Any, ...], trimesh.Trimesh] = field(default_factory=dict)


class APIPhysicsEvaluator:
    """Code-level physics evaluator for collisions and out-of-bounds placement."""

    def __init__(
        self,
        config: PhysicsEvaluatorConfig | None = None,
        mesh_cache: PhysicsMeshCache | None = None,
    ):
        self.config = config or PhysicsEvaluatorConfig()
        self.mesh_cache = mesh_cache or PhysicsMeshCache()

    def evaluate_scene(self, scene: dict[str, Any]) -> PhysicsEvaluation:
        flat_scene = ensure_scene_object_uids(_flatten_scene(scene))
        format_type = _detect_format_type(flat_scene)
        bounds_bottom, bounds_top, objects = _safe_parse_scene(flat_scene, format_type)
        if not bounds_bottom or not bounds_top or not objects:
            return PhysicsEvaluation()

        context = _build_room_context(flat_scene, bounds_bottom, bounds_top)
        object_entries = _build_object_entries(
            objects=objects,
            format_type=format_type,
            models_base_path=self.config.models_base_path,
            prefer_real_mesh=self.config.prefer_real_mesh,
            mesh_cache=self.mesh_cache,
        )
        if not object_entries:
            return PhysicsEvaluation()

        collision_pairs, collision_rate = _detect_collision_pairs(
            object_entries=object_entries,
            collision_tolerance=self.config.collision_tolerance,
            support_contact_depth_cm_max=self.config.support_contact_depth_cm_max,
            support_contact_vertical_tol=self.config.support_contact_vertical_tol,
            support_contact_overlap_ratio_min=self.config.support_contact_overlap_ratio_min,
            minor_collision_depth_cm_max=self.config.minor_collision_depth_cm_max,
            severe_collision_overlap_ratio_xy_min=self.config.severe_collision_overlap_ratio_xy_min,
        )
        oob_objects, out_of_bounds_rate = _detect_oob_objects(
            object_entries=object_entries,
            room_context=context,
        )
        issues = _build_physics_issues(
            collision_pairs=collision_pairs,
            oob_objects=oob_objects,
            max_issue_count=self.config.max_issue_count,
        )
        return PhysicsEvaluation(
            collision_pairs=collision_pairs,
            oob_objects=oob_objects,
            issues=issues,
            collision_rate=collision_rate,
            out_of_bounds_rate=out_of_bounds_rate,
            num_colliding_pairs=len(collision_pairs),
            num_oob_objects=len(oob_objects),
        )


class RuleBasedPhysicsOptimizer:
    """Resolve collisions and OOB issues with deterministic conservative move/rotate rules."""

    def __init__(self, config: PhysicsOptimizerConfig | None = None):
        self.config = config or PhysicsOptimizerConfig()
        self.mesh_cache = PhysicsMeshCache()
        self.evaluator = APIPhysicsEvaluator(
            PhysicsEvaluatorConfig(
                models_base_path=self.config.models_base_path,
                collision_tolerance=self.config.collision_tolerance,
                max_issue_count=self.config.max_issue_count,
                prefer_real_mesh=self.config.prefer_real_mesh,
                support_contact_depth_cm_max=self.config.support_contact_depth_cm_max,
                support_contact_vertical_tol=self.config.support_contact_vertical_tol,
                support_contact_overlap_ratio_min=self.config.support_contact_overlap_ratio_min,
                minor_collision_depth_cm_max=self.config.minor_collision_depth_cm_max,
                severe_collision_overlap_ratio_xy_min=self.config.severe_collision_overlap_ratio_xy_min,
            ),
            mesh_cache=self.mesh_cache,
        )

    def optimize_scene(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        scene: dict[str, Any],
        evaluation: PhysicsEvaluation | None = None,
    ) -> PhysicsOptimizationResult:
        working_scene = ensure_scene_object_uids(_flatten_scene(scene))
        initial_evaluation = evaluation or self.evaluator.evaluate_scene(working_scene)
        if not initial_evaluation.has_issues():
            return PhysicsOptimizationResult(
                optimized_scene=deepcopy(working_scene),
                issues_before=[],
                issues_after=[],
                notes=[],
            )

        protected_ids = set(working_memory.protected_ids)
        transform_protected_ids = set(working_memory.transform_protected_ids) | set(
            working_memory.position_protected_ids
        )
        anchor_ids = set(working_memory.scene_summary.anchor_objects)
        recent_changed_ids = _collect_recent_changed_ids(working_memory)
        moved_ids: list[str] = []
        removed_ids: list[str] = []
        notes: list[str] = []

        for _ in range(self.config.max_steps):
            analysis = _analyze_scene(
                scene=working_scene,
                models_base_path=self.config.models_base_path,
                prefer_real_mesh=self.config.prefer_real_mesh,
                collision_tolerance=self.config.collision_tolerance,
                support_contact_depth_cm_max=self.config.support_contact_depth_cm_max,
                support_contact_vertical_tol=self.config.support_contact_vertical_tol,
                support_contact_overlap_ratio_min=self.config.support_contact_overlap_ratio_min,
                minor_collision_depth_cm_max=self.config.minor_collision_depth_cm_max,
                severe_collision_overlap_ratio_xy_min=self.config.severe_collision_overlap_ratio_xy_min,
                mesh_cache=self.mesh_cache,
            )
            if not analysis["collision_pairs"] and not analysis["oob_indices"]:
                break

            objects = working_scene.get("objects", [])
            scene_changed = False

            for index in sorted(analysis["oob_indices"]):
                if index >= len(objects):
                    continue
                object_id = _get_object_id(objects[index], index)
                if object_id in transform_protected_ids:
                    notes.append(
                        f"kept transform-protected object {object_id} despite out-of-bounds placement"
                    )
                    continue
                object_entry = analysis["object_entries_by_index"].get(index)
                object_mesh = object_entry["mesh"] if object_entry is not None else None
                original_pos = np.array(_normalize_vector(objects[index].get("pos"), length=3), dtype=float)
                if _move_object_inside_room(
                    obj=objects[index],
                    object_mesh=object_mesh,
                    room_context=analysis["room_context"],
                    room_center=analysis["room_center"],
                    shift_step=self.config.shift_step,
                    oob_analysis=analysis["oob_analysis_by_index"].get(index),
                ):
                    new_pos = np.array(_normalize_vector(objects[index].get("pos"), length=3), dtype=float)
                    moved_ids.append(object_id)
                    moved_ids.extend(
                        _translate_objects_by_indices(
                            objects=objects,
                            indices=[
                                child_index
                                for child_index in _collect_supported_descendant_indices(objects, index)
                                if child_index != index
                            ],
                            delta=new_pos - original_pos,
                        )
                    )
                    scene_changed = True

            if scene_changed:
                analysis = _analyze_scene(
                    scene=working_scene,
                    models_base_path=self.config.models_base_path,
                    prefer_real_mesh=self.config.prefer_real_mesh,
                    collision_tolerance=self.config.collision_tolerance,
                    support_contact_depth_cm_max=self.config.support_contact_depth_cm_max,
                    support_contact_vertical_tol=self.config.support_contact_vertical_tol,
                    support_contact_overlap_ratio_min=self.config.support_contact_overlap_ratio_min,
                    minor_collision_depth_cm_max=self.config.minor_collision_depth_cm_max,
                    severe_collision_overlap_ratio_xy_min=self.config.severe_collision_overlap_ratio_xy_min,
                    mesh_cache=self.mesh_cache,
                )
                objects = working_scene.get("objects", [])
                if not analysis["collision_pairs"] and not analysis["oob_indices"]:
                    break

            collision_resolved = False
            for collision in analysis["collision_pairs"]:
                idx_a = collision["index_a"]
                idx_b = collision["index_b"]
                if idx_a >= len(objects) or idx_b >= len(objects):
                    continue
                candidate_indices = _select_collision_candidates(
                    objects=objects,
                    index_a=idx_a,
                    index_b=idx_b,
                    design_brief=design_brief,
                    working_memory=working_memory,
                    transform_protected_ids=transform_protected_ids,
                    recent_changed_ids=recent_changed_ids,
                )
                if not candidate_indices:
                    object_id_a = _get_object_id(objects[idx_a], idx_a)
                    object_id_b = _get_object_id(objects[idx_b], idx_b)
                    notes.append(
                        "left collision unresolved because both objects are transform-protected: "
                        f"{object_id_a}, {object_id_b}"
                    )
                    continue

                for candidate_index in candidate_indices:
                    other_index = idx_b if candidate_index == idx_a else idx_a
                    avoid_position = np.array(
                        _normalize_vector(objects[other_index].get("pos"), length=3),
                        dtype=float,
                    )
                    if _try_reposition_or_rotate_object(
                        objects=objects,
                        object_index=candidate_index,
                        obj=objects[candidate_index],
                        object_name=analysis["object_names"][candidate_index],
                        manager=analysis["manager"],
                        room_context=analysis["room_context"],
                        format_type=analysis["format_type"],
                        models_base_path=self.config.models_base_path,
                        prefer_real_mesh=self.config.prefer_real_mesh,
                        shift_step=self.config.shift_step,
                        shift_attempt_scales=self.config.shift_attempt_scales,
                        rotation_attempt_degrees=self.config.rotation_attempt_degrees,
                        avoid_position=avoid_position,
                        support_contact_vertical_tol=self.config.support_contact_vertical_tol,
                        support_contact_overlap_ratio_min=self.config.support_contact_overlap_ratio_min,
                        mesh_cache=self.mesh_cache,
                    ):
                        moved_ids.extend(
                            _collect_group_object_ids(
                                objects=objects,
                                root_index=candidate_index,
                            )
                        )
                        collision_resolved = True
                        scene_changed = True
                        break
                if collision_resolved:
                    break

                removable_index = _select_removable_collision_candidate(
                    objects=objects,
                    candidate_indices=candidate_indices,
                    design_brief=design_brief,
                    working_memory=working_memory,
                    protected_ids=protected_ids,
                    anchor_ids=anchor_ids,
                    recent_changed_ids=recent_changed_ids,
                    allow_deletion=self.config.allow_deletion,
                    deletion_requires_recent_addition=self.config.deletion_requires_recent_addition,
                )
                if removable_index is None:
                    unresolved_ids = [
                        _get_object_id(objects[index], index)
                        for index in candidate_indices
                    ]
                    notes.append(
                        "left collision unresolved after conservative repair attempts: "
                        + ", ".join(unresolved_ids)
                    )
                    continue
                removed_object = objects.pop(removable_index)
                removed_id = _get_object_id(removed_object, removable_index)
                removed_ids.append(removed_id)
                notes.append(f"removed {removed_id} after unresolved collision")
                scene_changed = True
                break

            if not scene_changed:
                break

        changed_ids = _dedupe_preserve_order([*moved_ids, *removed_ids])
        final_evaluation = self.evaluator.evaluate_scene(working_scene)
        return PhysicsOptimizationResult(
            optimized_scene=deepcopy(working_scene),
            changed_ids=changed_ids,
            removed_ids=_dedupe_preserve_order(removed_ids),
            moved_ids=_dedupe_preserve_order(moved_ids),
            issues_before=list(initial_evaluation.issues),
            issues_after=list(final_evaluation.issues),
            notes=_dedupe_preserve_order(notes),
        )


def _flatten_scene(scene: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(scene)
    if "groups" not in result:
        result.setdefault("objects", list(result.get("objects", [])))
        return result
    objects: list[dict[str, Any]] = []
    for group in result.get("groups", []):
        objects.extend(deepcopy(group.get("objects", [])))
    result.pop("groups", None)
    result["objects"] = objects
    return result


def _detect_format_type(scene: dict[str, Any]) -> str:
    if "room_envelope" in scene:
        return "ours"
    return "respace"


def _safe_parse_scene(
    scene: dict[str, Any],
    format_type: str,
) -> tuple[list[Any], list[Any], list[dict[str, Any]]]:
    try:
        bounds_bottom, bounds_top, objects = parse_scene_data(scene, format_type)
    except Exception:
        return [], [], []
    # physics.py flattens grouped scenes into root-level objects first so the
    # downstream optimizer can mutate a single list. eval.myeval.parse_scene_data
    # still expects "ours" scenes to keep objects under groups, so recover the
    # flattened objects here when needed.
    if not objects and format_type == "ours":
        root_objects = scene.get("objects", [])
        if isinstance(root_objects, list):
            objects = root_objects
    return bounds_bottom or [], bounds_top or [], list(objects or [])


def _build_room_context(
    scene: dict[str, Any],
    bounds_bottom: list[Any],
    bounds_top: list[Any],
) -> dict[str, Any]:
    bounds_bottom_arr = np.array(bounds_bottom, dtype=float)
    bounds_top_arr = np.array(bounds_top, dtype=float)
    return {
        "room_mesh": create_room_mesh(bounds_bottom, bounds_top),
        "floor_polygon": create_floor_polygon(bounds_bottom),
        "wall_entries": _extract_wall_entries(scene, bounds_bottom),
        "room_height_min": float(bounds_bottom_arr[:, 1].min()),
        "room_height_max": float(bounds_top_arr[:, 1].max()),
        "room_min": np.array(
            [
                float(bounds_bottom_arr[:, 0].min()),
                float(bounds_bottom_arr[:, 1].min()),
                float(bounds_bottom_arr[:, 2].min()),
            ],
            dtype=float,
        ),
        "room_max": np.array(
            [
                float(bounds_bottom_arr[:, 0].max()),
                float(bounds_top_arr[:, 1].max()),
                float(bounds_bottom_arr[:, 2].max()),
            ],
            dtype=float,
        ),
        "room_center": np.mean(bounds_bottom_arr, axis=0),
    }


def _extract_wall_entries(scene: dict[str, Any], bounds_bottom: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": wall.id,
            "direction": wall.direction,
            "start": np.array([wall.start[0], wall.start[1]], dtype=float),
            "end": np.array([wall.end[0], wall.end[1]], dtype=float),
            "line": LineString([wall.start, wall.end]),
            "outward_normal": np.array([wall.outward_normal[0], wall.outward_normal[1]], dtype=float),
        }
        for wall in extract_wall_segments(scene, bounds_bottom)
    ]


def _build_object_entries(
    objects: list[dict[str, Any]],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    mesh_cache: PhysicsMeshCache | None = None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for index, obj in enumerate(objects):
        mesh = _build_transformed_mesh(
            obj=obj,
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=prefer_real_mesh,
            mesh_cache=mesh_cache,
        )
        object_id = _get_object_id(obj, index)
        entries.append(
            {
                "index": index,
                "name": f"obj_{index}",
                "id": object_id,
                "desc": _get_object_description(obj),
                "mesh": mesh,
            }
        )
    return entries


def _detect_collision_pairs(
    object_entries: list[dict[str, Any]],
    collision_tolerance: float,
    support_contact_depth_cm_max: float,
    support_contact_vertical_tol: float,
    support_contact_overlap_ratio_min: float,
    minor_collision_depth_cm_max: float,
    severe_collision_overlap_ratio_xy_min: float,
) -> tuple[list[PhysicsCollision], float]:
    manager = trimesh.collision.CollisionManager()
    for entry in object_entries:
        manager.add_object(entry["name"], entry["mesh"])

    _is_collision, contact_data = manager.in_collision_internal(return_data=True)
    max_depth_by_pair: dict[frozenset[str], float] = {}
    entry_by_name = {entry["name"]: entry for entry in object_entries}

    for contact in contact_data:
        depth = float(getattr(contact, "depth", 0.0))
        if depth <= collision_tolerance:
            continue
        names = list(getattr(contact, "names", []))
        if len(names) < 2:
            continue
        pair_key = frozenset(names[:2])
        max_depth_by_pair[pair_key] = max(depth, max_depth_by_pair.get(pair_key, 0.0))

    collisions: list[PhysicsCollision] = []
    colliding_names: set[str] = set()
    for pair_key, depth in sorted(max_depth_by_pair.items(), key=lambda item: item[1], reverse=True):
        name_a, name_b = sorted(pair_key)
        entry_a = entry_by_name[name_a]
        entry_b = entry_by_name[name_b]
        classification = _classify_collision_pair(
            entry_a=entry_a,
            entry_b=entry_b,
            depth=depth,
            support_contact_depth_cm_max=support_contact_depth_cm_max,
            support_contact_vertical_tol=support_contact_vertical_tol,
            support_contact_overlap_ratio_min=support_contact_overlap_ratio_min,
            minor_collision_depth_cm_max=minor_collision_depth_cm_max,
            severe_collision_overlap_ratio_xy_min=severe_collision_overlap_ratio_xy_min,
        )
        if not classification["should_repair"]:
            continue
        colliding_names.update((name_a, name_b))
        collisions.append(
            PhysicsCollision(
                obj_a_id=entry_a["id"],
                obj_a_desc=entry_a["desc"],
                obj_b_id=entry_b["id"],
                obj_b_desc=entry_b["desc"],
                depth=depth,
                depth_cm=round(depth * 100.0, 1),
                category=classification["category"],
                severity=classification["severity"],
                should_repair=classification["should_repair"],
                overlap_ratio_xy=round(classification["overlap_ratio_xy"], 3),
                vertical_gap_cm=round(classification["vertical_gap_cm"], 1),
            )
        )

    collision_rate = 0.0
    if object_entries:
        collision_rate = len(colliding_names) / len(object_entries) * 100.0
    return collisions, collision_rate


def _analyze_object_oob(
    object_mesh: trimesh.Trimesh,
    room_context: dict[str, Any],
) -> dict[str, Any]:
    is_oob_legacy, oob_volume_legacy = check_object_out_of_bounds(
        object_mesh,
        room_context["room_mesh"],
        room_context["floor_polygon"],
        room_context["room_height_min"],
        room_context["room_height_max"],
    )

    footprint = _build_mesh_floor_footprint(object_mesh)
    room_polygon = room_context["floor_polygon"]
    buffered_room_polygon = room_polygon.buffer(0.001)
    outside_area_ratio = 0.0
    wall_hits: list[dict[str, Any]] = []
    correction = np.zeros(3, dtype=float)

    if footprint is not None and not footprint.is_empty:
        outside_geom = footprint.difference(buffered_room_polygon)
        outside_area = float(getattr(outside_geom, "area", 0.0) or 0.0)
        footprint_area = float(getattr(footprint, "area", 0.0) or 0.0)
        if outside_area > 1e-5 and footprint_area > 1e-6:
            outside_area_ratio = min(outside_area / footprint_area, 1.0)
            wall_hits = _detect_wall_hits(
                footprint=footprint,
                outside_geom=outside_geom,
                wall_entries=room_context.get("wall_entries", []),
            )
            if wall_hits:
                for hit in wall_hits:
                    correction[0] -= hit["outward_normal"][0] * (hit["penetration"] + 0.02)
                    correction[2] -= hit["outward_normal"][1] * (hit["penetration"] + 0.02)
            else:
                footprint_center = np.array(footprint.centroid.coords[0], dtype=float)
                room_center_xz = np.array(
                    [
                        float(room_context["room_center"][0]),
                        float(room_context["room_center"][2]),
                    ],
                    dtype=float,
                )
                toward_center = room_center_xz - footprint_center
                if np.linalg.norm(toward_center) > 1e-6:
                    toward_center = toward_center / np.linalg.norm(toward_center)
                    correction[0] += toward_center[0] * 0.05
                    correction[2] += toward_center[1] * 0.05

    bounds = np.array(object_mesh.bounds, dtype=float)
    room_height_min = float(room_context["room_height_min"])
    room_height_max = float(room_context["room_height_max"])
    height_violation = False
    height_ratio = 0.0
    object_height = max(float(bounds[1, 1] - bounds[0, 1]), 1e-6)
    if bounds[0, 1] < room_height_min - _HEIGHT_BOUNDS_EPSILON:
        height_violation = True
        overflow = room_height_min - float(bounds[0, 1])
        correction[1] += overflow
        height_ratio = max(height_ratio, min(overflow / object_height, 1.0))
    if bounds[1, 1] > room_height_max + _HEIGHT_BOUNDS_EPSILON:
        height_violation = True
        overflow = float(bounds[1, 1]) - room_height_max
        correction[1] -= overflow
        height_ratio = max(height_ratio, min(overflow / object_height, 1.0))

    obj_volume = _mesh_volume(object_mesh)
    ratio_candidates = [outside_area_ratio, height_ratio]
    if obj_volume > 0.0 and oob_volume_legacy > 0.0:
        ratio_candidates.append(min(oob_volume_legacy / obj_volume, 1.0))
    oob_ratio = max(ratio_candidates, default=0.0)
    is_oob = bool(is_oob_legacy or oob_ratio > 0.01 or height_violation)
    oob_volume = max(oob_volume_legacy, obj_volume * oob_ratio)

    return {
        "is_oob": is_oob,
        "oob_ratio": min(max(oob_ratio, 0.0), 1.0),
        "oob_volume": max(float(oob_volume), 0.0),
        "wall_hits": wall_hits,
        "wall_directions": [hit["direction"] for hit in wall_hits if hit.get("direction")],
        "max_penetration": max((hit["penetration"] for hit in wall_hits), default=0.0),
        "height_violation": height_violation,
        "correction_vector": correction,
    }


def _build_mesh_floor_footprint(object_mesh: trimesh.Trimesh) -> Polygon | None:
    vertices = np.array(getattr(object_mesh, "vertices", []), dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] < 3 or len(vertices) < 3:
        bounds = np.array(object_mesh.bounds, dtype=float)
        points = [
            (float(bounds[0, 0]), float(bounds[0, 2])),
            (float(bounds[0, 0]), float(bounds[1, 2])),
            (float(bounds[1, 0]), float(bounds[1, 2])),
            (float(bounds[1, 0]), float(bounds[0, 2])),
        ]
        polygon = Polygon(points)
    else:
        polygon = MultiPoint([(float(point[0]), float(point[2])) for point in vertices]).convex_hull
        if polygon.geom_type != "Polygon":
            bounds = np.array(object_mesh.bounds, dtype=float)
            polygon = Polygon(
                [
                    (float(bounds[0, 0]), float(bounds[0, 2])),
                    (float(bounds[0, 0]), float(bounds[1, 2])),
                    (float(bounds[1, 0]), float(bounds[1, 2])),
                    (float(bounds[1, 0]), float(bounds[0, 2])),
                ]
            )
    if polygon.is_empty:
        return None
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    return polygon if not polygon.is_empty else None


def _detect_wall_hits(
    footprint: Polygon,
    outside_geom: Any,
    wall_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for wall in wall_entries:
        line = wall.get("line")
        outward_normal = wall.get("outward_normal")
        start = wall.get("start")
        if line is None or outward_normal is None or start is None:
            continue
        if not (outside_geom.intersects(line.buffer(0.03)) or outside_geom.distance(line) <= 0.03):
            continue
        penetration = _max_wall_penetration(footprint, start, outward_normal)
        if penetration <= 1e-3:
            continue
        hits.append(
            {
                "id": str(wall.get("id") or ""),
                "direction": str(wall.get("direction") or ""),
                "penetration": float(penetration),
                "outward_normal": np.array(outward_normal, dtype=float),
            }
        )
    hits.sort(key=lambda item: item["penetration"], reverse=True)
    return hits


def _max_wall_penetration(
    footprint: Polygon,
    wall_start: np.ndarray,
    outward_normal: np.ndarray,
) -> float:
    max_penetration = 0.0
    for x_coord, z_coord in footprint.exterior.coords:
        point = np.array([float(x_coord), float(z_coord)], dtype=float)
        signed_distance = float(np.dot(point - wall_start, outward_normal))
        max_penetration = max(max_penetration, signed_distance)
    return max_penetration


def _detect_oob_objects(
    object_entries: list[dict[str, Any]],
    room_context: dict[str, Any],
) -> tuple[list[PhysicsOutOfBounds], float]:
    oob_objects: list[PhysicsOutOfBounds] = []
    for entry in object_entries:
        oob_analysis = _analyze_object_oob(entry["mesh"], room_context)
        if not oob_analysis["is_oob"]:
            continue
        oob_objects.append(
            PhysicsOutOfBounds(
                obj_id=entry["id"],
                desc=entry["desc"],
                oob_ratio=oob_analysis["oob_ratio"],
                oob_percent=round(oob_analysis["oob_ratio"] * 100.0, 1),
                wall_directions=_dedupe_preserve_order(list(oob_analysis["wall_directions"])),
                max_penetration_cm=round(float(oob_analysis["max_penetration"]) * 100.0, 1),
                height_violation=bool(oob_analysis["height_violation"]),
            )
        )
    oob_objects.sort(key=lambda item: item.oob_ratio, reverse=True)
    out_of_bounds_rate = 0.0
    if object_entries:
        out_of_bounds_rate = len(oob_objects) / len(object_entries) * 100.0
    return oob_objects, out_of_bounds_rate


def _build_physics_issues(
    collision_pairs: list[PhysicsCollision],
    oob_objects: list[PhysicsOutOfBounds],
    max_issue_count: int,
) -> list[str]:
    issues: list[str] = []
    for pair in collision_pairs:
        if pair.severity == "minor":
            issues.append(
                f"[Physics][Minor] '{pair.obj_a_desc}' slightly overlaps '{pair.obj_b_desc}' ({pair.depth_cm:.1f}cm)."
            )
        else:
            issues.append(
                f"[Physics][Severe] '{pair.obj_a_desc}' overlaps '{pair.obj_b_desc}' ({pair.depth_cm:.1f}cm)."
            )
    for item in oob_objects:
        if item.wall_directions:
            wall_text = "/".join(item.wall_directions)
            issues.append(
                f"[Physics] '{item.desc}' intersects the {wall_text} wall boundary ({item.oob_percent:.0f}% outside)."
            )
        elif item.height_violation:
            issues.append(
                f"[Physics] '{item.desc}' exceeds the room height bounds ({item.oob_percent:.0f}% outside)."
            )
        else:
            issues.append(
                f"[Physics] '{item.desc}' is outside the room bounds ({item.oob_percent:.0f}% outside)."
            )
    return issues[:max_issue_count]


def _analyze_scene(
    scene: dict[str, Any],
    models_base_path: str,
    prefer_real_mesh: bool,
    collision_tolerance: float,
    support_contact_depth_cm_max: float,
    support_contact_vertical_tol: float,
    support_contact_overlap_ratio_min: float,
    minor_collision_depth_cm_max: float,
    severe_collision_overlap_ratio_xy_min: float,
    mesh_cache: PhysicsMeshCache | None = None,
) -> dict[str, Any]:
    flat_scene = _flatten_scene(scene)
    format_type = _detect_format_type(flat_scene)
    bounds_bottom, bounds_top, objects = _safe_parse_scene(flat_scene, format_type)
    room_context = _build_room_context(flat_scene, bounds_bottom, bounds_top)
    object_entries = _build_object_entries(
        objects=objects,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=prefer_real_mesh,
        mesh_cache=mesh_cache,
    )
    manager = trimesh.collision.CollisionManager()
    entry_by_name: dict[str, dict[str, Any]] = {}
    entry_by_index: dict[int, dict[str, Any]] = {}
    for entry in object_entries:
        manager.add_object(entry["name"], entry["mesh"])
        entry_by_name[entry["name"]] = entry
        entry_by_index[entry["index"]] = entry

    _is_collision, contact_data = manager.in_collision_internal(return_data=True)
    collision_pairs_map: dict[tuple[int, int], float] = {}
    for contact in contact_data:
        depth = float(getattr(contact, "depth", 0.0))
        if depth <= collision_tolerance:
            continue
        names = list(getattr(contact, "names", []))
        if len(names) < 2:
            continue
        index_a = entry_by_name[names[0]]["index"]
        index_b = entry_by_name[names[1]]["index"]
        pair_key = tuple(sorted((index_a, index_b)))
        collision_pairs_map[pair_key] = max(depth, collision_pairs_map.get(pair_key, 0.0))

    oob_indices: set[int] = set()
    oob_analysis_by_index: dict[int, dict[str, Any]] = {}
    for entry in object_entries:
        oob_analysis = _analyze_object_oob(entry["mesh"], room_context)
        oob_analysis_by_index[entry["index"]] = oob_analysis
        if oob_analysis["is_oob"]:
            oob_indices.add(entry["index"])

    collision_pairs: list[dict[str, Any]] = []
    for (index_a, index_b), depth in collision_pairs_map.items():
        entry_a = entry_by_index[index_a]
        entry_b = entry_by_index[index_b]
        classification = _classify_collision_pair(
            entry_a=entry_a,
            entry_b=entry_b,
            depth=depth,
            support_contact_depth_cm_max=support_contact_depth_cm_max,
            support_contact_vertical_tol=support_contact_vertical_tol,
            support_contact_overlap_ratio_min=support_contact_overlap_ratio_min,
            minor_collision_depth_cm_max=minor_collision_depth_cm_max,
            severe_collision_overlap_ratio_xy_min=severe_collision_overlap_ratio_xy_min,
        )
        if not classification["should_repair"]:
            continue
        collision_pairs.append(
            {
                "index_a": index_a,
                "index_b": index_b,
                "depth": depth,
                "severity": classification["severity"],
                "category": classification["category"],
            }
        )

    severity_rank = {"severe": 0, "minor": 1}
    return {
        "format_type": format_type,
        "room_context": room_context,
        "room_center": room_context["room_center"],
        "manager": manager,
        "object_entries_by_index": entry_by_index,
        "collision_pairs": sorted(
            collision_pairs,
            key=lambda item: (severity_rank.get(item["severity"], 99), -item["depth"]),
        ),
        "oob_indices": oob_indices,
        "oob_analysis_by_index": oob_analysis_by_index,
        "object_names": {entry["index"]: entry["name"] for entry in object_entries},
    }


def _classify_collision_pair(
    entry_a: dict[str, Any],
    entry_b: dict[str, Any],
    depth: float,
    support_contact_depth_cm_max: float,
    support_contact_vertical_tol: float,
    support_contact_overlap_ratio_min: float,
    minor_collision_depth_cm_max: float,
    severe_collision_overlap_ratio_xy_min: float,
) -> dict[str, Any]:
    bounds_a = np.array(entry_a["mesh"].bounds, dtype=float)
    bounds_b = np.array(entry_b["mesh"].bounds, dtype=float)
    overlap_x = _interval_overlap(bounds_a[0, 0], bounds_a[1, 0], bounds_b[0, 0], bounds_b[1, 0])
    overlap_z = _interval_overlap(bounds_a[0, 2], bounds_a[1, 2], bounds_b[0, 2], bounds_b[1, 2])
    overlap_ratio_xy = _compute_overlap_ratio_xy(bounds_a, bounds_b, overlap_x, overlap_z)
    vertical_gap = _support_vertical_gap(bounds_a, bounds_b)
    depth_cm = depth * 100.0

    is_support_contact = (
        depth_cm <= support_contact_depth_cm_max
        and abs(vertical_gap) <= support_contact_vertical_tol
        and overlap_ratio_xy >= support_contact_overlap_ratio_min
    )
    if is_support_contact:
        return {
            "category": "support_contact",
            "severity": "legal",
            "should_repair": False,
            "overlap_ratio_xy": overlap_ratio_xy,
            "vertical_gap_cm": vertical_gap * 100.0,
        }

    severity = "minor"
    if depth_cm > minor_collision_depth_cm_max or overlap_ratio_xy >= severe_collision_overlap_ratio_xy_min:
        severity = "severe"
    return {
        "category": "object_overlap",
        "severity": severity,
        "should_repair": True,
        "overlap_ratio_xy": overlap_ratio_xy,
        "vertical_gap_cm": vertical_gap * 100.0,
    }


def _interval_overlap(min_a: float, max_a: float, min_b: float, max_b: float) -> float:
    return max(0.0, min(max_a, max_b) - max(min_a, min_b))


def _compute_overlap_ratio_xy(
    bounds_a: np.ndarray,
    bounds_b: np.ndarray,
    overlap_x: float,
    overlap_z: float,
) -> float:
    overlap_area = overlap_x * overlap_z
    footprint_a = max((bounds_a[1, 0] - bounds_a[0, 0]) * (bounds_a[1, 2] - bounds_a[0, 2]), 1e-6)
    footprint_b = max((bounds_b[1, 0] - bounds_b[0, 0]) * (bounds_b[1, 2] - bounds_b[0, 2]), 1e-6)
    return float(overlap_area / max(min(footprint_a, footprint_b), 1e-6))


def _support_vertical_gap(bounds_a: np.ndarray, bounds_b: np.ndarray) -> float:
    center_a_y = float((bounds_a[0, 1] + bounds_a[1, 1]) / 2.0)
    center_b_y = float((bounds_b[0, 1] + bounds_b[1, 1]) / 2.0)
    upper_bounds, lower_bounds = (bounds_a, bounds_b) if center_a_y >= center_b_y else (bounds_b, bounds_a)
    return float(upper_bounds[0, 1] - lower_bounds[1, 1])


def _move_object_inside_room(
    obj: dict[str, Any],
    object_mesh: trimesh.Trimesh | None,
    room_context: dict[str, Any],
    room_center: np.ndarray,
    shift_step: float,
    oob_analysis: dict[str, Any] | None = None,
) -> bool:
    pos = np.array(_normalize_vector(obj.get("pos"), length=3), dtype=float)
    if pos.shape[0] != 3:
        return False
    correction = np.zeros(3, dtype=float)
    if isinstance(oob_analysis, dict):
        raw_correction = np.array(oob_analysis.get("correction_vector", [0.0, 0.0, 0.0]), dtype=float)
        if raw_correction.shape == (3,):
            correction += raw_correction
    if object_mesh is not None:
        bounds = np.array(object_mesh.bounds, dtype=float)
        room_min = np.array(room_context.get("room_min", [0.0, 0.0, 0.0]), dtype=float)
        room_max = np.array(room_context.get("room_max", [0.0, 0.0, 0.0]), dtype=float)
        for axis in (0, 1, 2):
            if bounds[0, axis] < room_min[axis]:
                correction[axis] += room_min[axis] - bounds[0, axis]
            elif bounds[1, axis] > room_max[axis]:
                correction[axis] += room_max[axis] - bounds[1, axis]
    if np.linalg.norm(correction) > 1e-6:
        obj["pos"] = (pos + correction).tolist()
        return True
    direction = room_center - pos
    direction[1] = 0.0
    norm = np.linalg.norm(direction)
    if norm <= 1e-6:
        return False
    direction /= norm
    obj["pos"] = (pos + direction * shift_step).tolist()
    return True


def _get_support_uid(obj: dict[str, Any]) -> str:
    placement = obj.get("placement")
    if not isinstance(placement, dict):
        return ""
    if str(placement.get("mode") or "").strip().lower() != "on_top_surface":
        return ""
    return str(placement.get("support_uid") or "").strip()


def _build_object_index_by_id(objects: list[dict[str, Any]]) -> dict[str, int]:
    return {
        _get_object_id(obj, index): index
        for index, obj in enumerate(objects)
    }


def _collect_supported_descendant_indices(
    objects: list[dict[str, Any]],
    root_index: int,
) -> list[int]:
    object_index_by_id = _build_object_index_by_id(objects)
    root_id = _get_object_id(objects[root_index], root_index)
    collected: list[int] = [root_index]
    queue: list[str] = [root_id]
    seen_ids: set[str] = {root_id}

    while queue:
        support_id = queue.pop(0)
        for index, obj in enumerate(objects):
            child_id = _get_object_id(obj, index)
            if child_id in seen_ids:
                continue
            if _get_support_uid(obj) != support_id:
                continue
            seen_ids.add(child_id)
            collected.append(index)
            queue.append(child_id)

    return collected


def _collect_group_object_ids(objects: list[dict[str, Any]], root_index: int) -> list[str]:
    return _dedupe_preserve_order(
        [
            _get_object_id(objects[index], index)
            for index in _collect_supported_descendant_indices(objects, root_index)
            if index < len(objects)
        ]
    )


def _translate_objects_by_indices(
    objects: list[dict[str, Any]],
    indices: list[int],
    delta: np.ndarray,
) -> list[str]:
    moved_ids: list[str] = []
    if delta.shape != (3,) or np.linalg.norm(delta) <= 1e-6:
        return moved_ids
    for index in indices:
        if index >= len(objects):
            continue
        obj = objects[index]
        pos = np.array(_normalize_vector(obj.get("pos"), length=3), dtype=float)
        obj["pos"] = (pos + delta).tolist()
        moved_ids.append(_get_object_id(obj, index))
    return _dedupe_preserve_order(moved_ids)


def _snapshot_object_pose(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        "pos": list(_normalize_vector(obj.get("pos"), length=3)),
        "rot": deepcopy(obj.get("rot")),
    }


def _restore_object_pose(obj: dict[str, Any], snapshot: dict[str, Any]) -> None:
    obj["pos"] = list(snapshot.get("pos", [0.0, 0.0, 0.0]))
    obj["rot"] = deepcopy(snapshot.get("rot"))


def _is_supported_by_surface(
    obj_mesh: trimesh.Trimesh,
    support_mesh: trimesh.Trimesh,
    *,
    vertical_tol: float,
    min_overlap_ratio: float,
    min_containment_ratio: float,
) -> bool:
    obj_bounds = np.array(obj_mesh.bounds, dtype=float)
    support_bounds = np.array(support_mesh.bounds, dtype=float)
    vertical_gap = float(obj_bounds[0, 1] - support_bounds[1, 1])
    if abs(vertical_gap) > vertical_tol:
        return False

    obj_footprint = _build_mesh_floor_footprint(obj_mesh)
    support_footprint = _build_mesh_floor_footprint(support_mesh)
    if obj_footprint is None or support_footprint is None:
        return False
    if obj_footprint.is_empty or support_footprint.is_empty:
        return False

    overlap_area = float(obj_footprint.intersection(support_footprint).area)
    obj_area = max(float(obj_footprint.area), 1e-6)
    support_area = max(float(support_footprint.area), 1e-6)
    overlap_ratio = overlap_area / min(obj_area, support_area)
    containment_ratio = overlap_area / obj_area
    return overlap_ratio >= min_overlap_ratio and containment_ratio >= min_containment_ratio


def _placement_constraints_satisfied(
    *,
    objects: list[dict[str, Any]],
    target_indices: list[int],
    object_meshes: dict[int, trimesh.Trimesh],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    mesh_cache: PhysicsMeshCache | None,
    vertical_tol: float,
    min_overlap_ratio: float,
    min_containment_ratio: float,
) -> bool:
    object_index_by_id = _build_object_index_by_id(objects)
    for index in target_indices:
        if index >= len(objects):
            return False
        obj = objects[index]
        support_uid = _get_support_uid(obj)
        if not support_uid:
            continue
        support_index = object_index_by_id.get(support_uid)
        if support_index is None or support_index >= len(objects):
            return False
        obj_mesh = object_meshes.get(index)
        if obj_mesh is None:
            obj_mesh = _build_transformed_mesh(
                obj=obj,
                format_type=format_type,
                models_base_path=models_base_path,
                prefer_real_mesh=prefer_real_mesh,
                mesh_cache=mesh_cache,
            )
            object_meshes[index] = obj_mesh
        support_mesh = object_meshes.get(support_index)
        if support_mesh is None:
            support_mesh = _build_transformed_mesh(
                obj=objects[support_index],
                format_type=format_type,
                models_base_path=models_base_path,
                prefer_real_mesh=prefer_real_mesh,
                mesh_cache=mesh_cache,
            )
            object_meshes[support_index] = support_mesh
        if not _is_supported_by_surface(
            obj_mesh=obj_mesh,
            support_mesh=support_mesh,
            vertical_tol=vertical_tol,
            min_overlap_ratio=min_overlap_ratio,
            min_containment_ratio=min_containment_ratio,
        ):
            return False
    return True


def _select_collision_candidates(
    objects: list[dict[str, Any]],
    index_a: int,
    index_b: int,
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    transform_protected_ids: set[str],
    recent_changed_ids: set[str],
) -> list[int]:
    candidates: list[tuple[tuple[int, int, int, float, int], int]] = []
    for index in (index_a, index_b):
        object_id = _get_object_id(objects[index], index)
        if object_id in transform_protected_ids:
            continue
        score = _score_collision_candidate(
            obj=objects[index],
            index=index,
            design_brief=design_brief,
            working_memory=working_memory,
            recent_changed_ids=recent_changed_ids,
        )
        candidates.append((score, index))
    candidates.sort(key=lambda item: item[0])
    return [index for _score, index in candidates]


def _try_reposition_or_rotate_object(
    objects: list[dict[str, Any]],
    object_index: int,
    obj: dict[str, Any],
    object_name: str,
    manager: trimesh.collision.CollisionManager,
    room_context: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    shift_step: float,
    shift_attempt_scales: tuple[float, ...],
    rotation_attempt_degrees: tuple[float, ...],
    avoid_position: np.ndarray | None = None,
    support_contact_vertical_tol: float = 0.03,
    support_contact_overlap_ratio_min: float = 0.15,
    mesh_cache: PhysicsMeshCache | None = None,
) -> bool:
    group_indices = _collect_supported_descendant_indices(objects, object_index)
    original_states = {
        index: _snapshot_object_pose(objects[index])
        for index in group_indices
        if index < len(objects)
    }
    root_original_pos = np.array(
        _normalize_vector(obj.get("pos"), length=3),
        dtype=float,
    )
    original_mesh = _build_transformed_mesh(
        obj=obj,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=prefer_real_mesh,
        mesh_cache=mesh_cache,
    )
    group_names = [f"obj_{index}" for index in group_indices if index < len(objects)]

    for group_name in group_names:
        try:
            manager.remove_object(group_name)
        except Exception:
            continue

    candidate_directions = _build_candidate_directions(
        original_pos=root_original_pos,
        avoid_position=avoid_position,
        room_center=np.array(room_context["room_center"], dtype=float),
    )
    candidate_shift_distances = _build_candidate_shift_distances(
        mesh=original_mesh,
        shift_step=shift_step,
        shift_attempt_scales=shift_attempt_scales,
    )

    for distance in candidate_shift_distances:
        for direction in candidate_directions:
            offset = direction.astype(float)
            offset /= max(np.linalg.norm(offset), 1.0)
            offset *= distance
            for index, snapshot in original_states.items():
                _restore_object_pose(objects[index], snapshot)
            _translate_objects_by_indices(objects, group_indices, offset)
            if _group_candidate_is_valid(
                objects=objects,
                group_indices=group_indices,
                manager=manager,
                room_context=room_context,
                format_type=format_type,
                models_base_path=models_base_path,
                prefer_real_mesh=prefer_real_mesh,
                support_contact_vertical_tol=support_contact_vertical_tol,
                support_contact_overlap_ratio_min=support_contact_overlap_ratio_min,
                mesh_cache=mesh_cache,
            ):
                return True

    if len(group_indices) == 1:
        current_rot = _build_rotation(original_states[object_index]["rot"])
        for angle in rotation_attempt_degrees:
            for index, snapshot in original_states.items():
                _restore_object_pose(objects[index], snapshot)
            new_rot = (current_rot * R.from_euler("y", angle, degrees=True)).as_quat().tolist()
            obj["pos"] = list(root_original_pos)
            obj["rot"] = new_rot
            if _group_candidate_is_valid(
                objects=objects,
                group_indices=group_indices,
                manager=manager,
                room_context=room_context,
                format_type=format_type,
                models_base_path=models_base_path,
                prefer_real_mesh=prefer_real_mesh,
                support_contact_vertical_tol=support_contact_vertical_tol,
                support_contact_overlap_ratio_min=support_contact_overlap_ratio_min,
                mesh_cache=mesh_cache,
            ):
                return True

    for index, snapshot in original_states.items():
        _restore_object_pose(objects[index], snapshot)
    original_meshes: dict[int, trimesh.Trimesh] = {}
    for index in group_indices:
        if index >= len(objects):
            continue
        original_meshes[index] = _build_transformed_mesh(
            obj=objects[index],
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=prefer_real_mesh,
            mesh_cache=mesh_cache,
        )
    for index in group_indices:
        if index >= len(objects):
            continue
        manager.add_object(f"obj_{index}", original_meshes[index])
    return False


def _build_candidate_directions(
    original_pos: np.ndarray,
    avoid_position: np.ndarray | None,
    room_center: np.ndarray,
) -> tuple[np.ndarray, ...]:
    fallback_directions = (
        np.array([1.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([1.0, 0.0, -1.0]),
        np.array([-1.0, 0.0, 1.0]),
        np.array([-1.0, 0.0, -1.0]),
    )
    ordered_directions: list[np.ndarray] = []
    if avoid_position is not None:
        away_direction = np.array(original_pos - avoid_position, dtype=float)
        away_direction[1] = 0.0
        if np.linalg.norm(away_direction) > 1e-6:
            ordered_directions.append(away_direction)
            ordered_directions.append(_rotate_direction_y(away_direction, 25.0))
            ordered_directions.append(_rotate_direction_y(away_direction, -25.0))
            ordered_directions.append(_rotate_direction_y(away_direction, 45.0))
            ordered_directions.append(_rotate_direction_y(away_direction, -45.0))
    toward_center = np.array(room_center - original_pos, dtype=float)
    toward_center[1] = 0.0
    if np.linalg.norm(toward_center) > 1e-6:
        ordered_directions.append(toward_center)
        ordered_directions.append(_rotate_direction_y(toward_center, 30.0))
        ordered_directions.append(_rotate_direction_y(toward_center, -30.0))
    ordered_directions.extend(fallback_directions)

    deduped: list[np.ndarray] = []
    seen: set[tuple[float, float, float]] = set()
    for direction in ordered_directions:
        vector = np.array(direction, dtype=float)
        vector[1] = 0.0
        norm = np.linalg.norm(vector)
        if norm <= 1e-6:
            continue
        normalized = vector / norm
        key = tuple(np.round(normalized, 4).tolist())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
    return tuple(deduped)


def _rotate_direction_y(direction: np.ndarray, angle_degrees: float) -> np.ndarray:
    vector = np.array(direction, dtype=float)
    vector[1] = 0.0
    if np.linalg.norm(vector) <= 1e-6:
        return vector
    return R.from_euler("y", angle_degrees, degrees=True).apply(vector)


def _build_candidate_shift_distances(
    mesh: trimesh.Trimesh,
    shift_step: float,
    shift_attempt_scales: tuple[float, ...],
) -> tuple[float, ...]:
    footprint_extent = float(max(mesh.extents[0], mesh.extents[2], shift_step))
    candidate_distances = [
        shift_step * scale
        for scale in shift_attempt_scales
    ]
    candidate_distances.extend(
        [
            footprint_extent * 0.75,
            footprint_extent,
            footprint_extent * 1.25,
            footprint_extent * 1.5,
            footprint_extent * 2.0,
        ]
    )
    ordered: list[float] = []
    seen: set[float] = set()
    for distance in candidate_distances:
        if distance <= 1e-6:
            continue
        key = round(float(distance), 4)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(float(distance))
    return tuple(ordered)


def _group_candidate_is_valid(
    objects: list[dict[str, Any]],
    group_indices: list[int],
    manager: trimesh.collision.CollisionManager,
    room_context: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    support_contact_vertical_tol: float,
    support_contact_overlap_ratio_min: float,
    mesh_cache: PhysicsMeshCache | None = None,
) -> bool:
    group_index_set = set(group_indices)
    object_index_by_id = _build_object_index_by_id(objects)
    exempt_support_indices: list[int] = []
    exempt_support_meshes: dict[int, trimesh.Trimesh] = {}
    for index in group_indices:
        if index >= len(objects):
            return False
        support_uid = _get_support_uid(objects[index])
        if not support_uid:
            continue
        support_index = object_index_by_id.get(support_uid)
        if support_index is None or support_index in group_index_set:
            continue
        if support_index in exempt_support_meshes:
            continue
        exempt_support_indices.append(support_index)
        exempt_support_meshes[support_index] = _build_transformed_mesh(
            obj=objects[support_index],
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=prefer_real_mesh,
            mesh_cache=mesh_cache,
        )
    for support_index in exempt_support_indices:
        try:
            manager.remove_object(f"obj_{support_index}")
        except Exception:
            continue

    candidate_meshes: dict[int, trimesh.Trimesh] = {}
    try:
        for index in group_indices:
            if index >= len(objects):
                return False
            obj = objects[index]
            candidate_mesh = _build_transformed_mesh(
                obj=obj,
                format_type=format_type,
                models_base_path=models_base_path,
                prefer_real_mesh=prefer_real_mesh,
                mesh_cache=mesh_cache,
            )
            if manager.in_collision_single(candidate_mesh):
                return False
            oob_analysis = _analyze_object_oob(candidate_mesh, room_context)
            if oob_analysis["is_oob"]:
                return False
            candidate_meshes[index] = candidate_mesh
        if not _placement_constraints_satisfied(
            objects=objects,
            target_indices=group_indices,
            object_meshes=candidate_meshes,
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=prefer_real_mesh,
            mesh_cache=mesh_cache,
            vertical_tol=support_contact_vertical_tol,
            min_overlap_ratio=support_contact_overlap_ratio_min,
            min_containment_ratio=0.8,
        ):
            return False
        for index, candidate_mesh in candidate_meshes.items():
            manager.add_object(f"obj_{index}", candidate_mesh)
        return True
    finally:
        for support_index in exempt_support_indices:
            manager.add_object(f"obj_{support_index}", exempt_support_meshes[support_index])


def _build_transformed_mesh(
    obj: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    mesh_cache: PhysicsMeshCache | None = None,
) -> trimesh.Trimesh:
    template_mesh = _load_template_mesh(
        obj=obj,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=prefer_real_mesh,
        mesh_cache=mesh_cache,
    )
    mesh = template_mesh.copy()

    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = _build_rotation(obj.get("rot")).as_matrix()
    transform_matrix[:3, 3] = np.array(_normalize_vector(obj.get("pos"), length=3), dtype=float)
    mesh.apply_transform(transform_matrix)
    return mesh


def _load_template_mesh(
    obj: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    mesh_cache: PhysicsMeshCache | None = None,
) -> trimesh.Trimesh:
    base_key, base_mesh = _load_base_mesh(
        obj=obj,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=prefer_real_mesh,
        mesh_cache=mesh_cache,
    )
    target_size = np.array(_normalize_vector(get_object_field(obj, "size", format_type), length=3), dtype=float)
    target_size[target_size <= 0] = 0.1
    template_key = (base_key, _round_float_tuple(target_size))
    if mesh_cache is not None and template_key in mesh_cache.template_meshes:
        return mesh_cache.template_meshes[template_key]

    template_mesh = _build_template_mesh_uncached(base_mesh, target_size)
    if mesh_cache is not None:
        mesh_cache.template_meshes[template_key] = template_mesh
    return template_mesh


def _load_base_mesh(
    obj: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
    mesh_cache: PhysicsMeshCache | None = None,
) -> tuple[tuple[Any, ...], trimesh.Trimesh]:
    source_key = _build_asset_source_cache_key(
        obj=obj,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=prefer_real_mesh,
    )
    resolved_path_str = ""
    if mesh_cache is not None and source_key in mesh_cache.resolved_model_paths:
        resolved_path_str = mesh_cache.resolved_model_paths[source_key]
    else:
        resolved_path = _resolve_model_path_uncached(
            obj=obj,
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=prefer_real_mesh,
        )
        resolved_path_str = str(resolved_path) if resolved_path is not None else ""
        if mesh_cache is not None:
            mesh_cache.resolved_model_paths[source_key] = resolved_path_str

    base_key: tuple[Any, ...]
    if resolved_path_str:
        base_key = ("model_path", resolved_path_str)
    else:
        base_key = ("box_proxy",)
    if mesh_cache is not None and base_key in mesh_cache.base_meshes:
        return base_key, mesh_cache.base_meshes[base_key]

    base_mesh = _load_raw_base_mesh_uncached(Path(resolved_path_str) if resolved_path_str else None)
    if mesh_cache is not None:
        mesh_cache.base_meshes[base_key] = base_mesh
    return base_key, base_mesh


def _build_asset_source_cache_key(
    obj: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
) -> tuple[Any, ...]:
    if not prefer_real_mesh:
        return ("box_proxy_forced",)
    asset_source = str(obj.get("asset_source", "3d-future")).strip().lower()
    if asset_source in {"objaverse", "holodeck-longtail"}:
        return ("objaverse", str(obj.get("jid") or obj.get("uid") or "").strip())
    return (
        "3d_future",
        str(Path(models_base_path)) if models_base_path else "",
        str(get_object_field(obj, "jid", format_type)).strip(),
    )


def _resolve_model_path_uncached(
    obj: dict[str, Any],
    format_type: str,
    models_base_path: str,
    prefer_real_mesh: bool,
) -> Path | None:
    if not prefer_real_mesh:
        return None

    model_path: Path | None = None
    asset_source = str(obj.get("asset_source", "3d-future")).strip().lower()
    if asset_source in {"objaverse", "holodeck-longtail"}:
        asset_id = str(obj.get("jid") or obj.get("uid") or "").strip()
        if asset_id:
            found = find_objaverse_glb(asset_id)
            if found:
                model_path = Path(found)
    else:
        jid = str(get_object_field(obj, "jid", format_type)).strip()
        if models_base_path and jid and jid != "N/A":
            asset_dir = Path(models_base_path) / jid
            for filename in ("raw_model.glb", "raw_model.obj", "normalized_model.obj"):
                candidate = asset_dir / filename
                if candidate.exists():
                    model_path = candidate
                    break
    if model_path is None or not model_path.exists():
        return None
    return model_path


def _load_raw_base_mesh_uncached(model_path: Path | None) -> trimesh.Trimesh:
    if model_path is None or not model_path.exists():
        return trimesh.creation.box(extents=[1.0, 1.0, 1.0])

    loaded = trimesh.load(str(model_path))
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            return trimesh.creation.box(extents=[1.0, 1.0, 1.0])
        return trimesh.util.concatenate(list(loaded.geometry.values()))
    return loaded


def _build_template_mesh_uncached(base_mesh: trimesh.Trimesh, target_size: np.ndarray) -> trimesh.Trimesh:
    mesh = base_mesh.copy()
    original_size = np.array(mesh.extents, dtype=float)
    original_size[original_size <= 1e-6] = 1.0
    mesh.apply_scale(target_size / original_size)

    bounds = mesh.bounds
    bottom_center_pivot = np.array(
        [
            (bounds[0, 0] + bounds[1, 0]) / 2.0,
            bounds[0, 1],
            (bounds[0, 2] + bounds[1, 2]) / 2.0,
        ]
    )
    center_transform = np.eye(4)
    center_transform[:3, 3] = -bottom_center_pivot
    mesh.apply_transform(center_transform)
    return mesh


def _build_rotation(raw_rot: Any) -> R:
    if isinstance(raw_rot, list):
        if len(raw_rot) == 4:
            try:
                return R.from_quat([float(value) for value in raw_rot])
            except Exception:
                return R.from_quat([0.0, 0.0, 0.0, 1.0])
        if len(raw_rot) == 3:
            try:
                return R.from_euler("xyz", [float(value) for value in raw_rot], degrees=False)
            except Exception:
                return R.from_quat([0.0, 0.0, 0.0, 1.0])
    if isinstance(raw_rot, (int, float)):
        return R.from_euler("y", float(raw_rot), degrees=False)
    return R.from_quat([0.0, 0.0, 0.0, 1.0])


def _normalize_vector(value: Any, length: int = 3) -> list[float]:
    if not isinstance(value, list):
        return [0.0] * length
    normalized: list[float] = []
    for item in value[:length]:
        try:
            normalized.append(float(item))
        except Exception:
            normalized.append(0.0)
    if len(normalized) < length:
        normalized.extend([0.0] * (length - len(normalized)))
    return normalized


def _round_float_tuple(values: np.ndarray | list[float], digits: int = 4) -> tuple[float, ...]:
    return tuple(round(float(value), digits) for value in values)


def _object_volume(obj: dict[str, Any]) -> float:
    size = _normalize_vector(obj.get("size"), length=3)
    return max(size[0], 0.0) * max(size[1], 0.0) * max(size[2], 0.0)


def _collect_recent_changed_ids(working_memory: WorkingMemory, history_limit: int = 2) -> set[str]:
    recent_ids: set[str] = set()
    for action in working_memory.recent_actions[-history_limit:]:
        recent_ids.update(action.changed_ids)
    recent_ids.update(working_memory.target_ids)
    return recent_ids


def _score_collision_candidate(
    obj: dict[str, Any],
    index: int,
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    recent_changed_ids: set[str],
) -> tuple[int, int, int, float, int]:
    object_id = _get_object_id(obj, index)
    is_recent = object_id in recent_changed_ids
    matches_focus_requirement = _object_matches_requirement_id(
        obj=obj,
        requirement_id=working_memory.current_focus_requirement_id,
        design_brief=design_brief,
    )
    matches_hard_requirement = _object_matches_hard_requirement(obj, design_brief)
    return (
        0 if is_recent else 1,
        1 if matches_focus_requirement else 0,
        1 if matches_hard_requirement else 0,
        _object_volume(obj),
        index,
    )


def _select_removable_collision_candidate(
    objects: list[dict[str, Any]],
    candidate_indices: list[int],
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    protected_ids: set[str],
    anchor_ids: set[str],
    recent_changed_ids: set[str],
    allow_deletion: bool,
    deletion_requires_recent_addition: bool,
) -> int | None:
    if not allow_deletion:
        return None
    for index in candidate_indices:
        if _is_safe_to_delete_candidate(
            obj=objects[index],
            index=index,
            design_brief=design_brief,
            working_memory=working_memory,
            protected_ids=protected_ids,
            anchor_ids=anchor_ids,
            recent_changed_ids=recent_changed_ids,
            deletion_requires_recent_addition=deletion_requires_recent_addition,
        ):
            return index
    return None


def _is_safe_to_delete_candidate(
    obj: dict[str, Any],
    index: int,
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    protected_ids: set[str],
    anchor_ids: set[str],
    recent_changed_ids: set[str],
    deletion_requires_recent_addition: bool,
) -> bool:
    object_id = _get_object_id(obj, index)
    if object_id in protected_ids or object_id in anchor_ids:
        return False
    if _object_matches_hard_requirement(obj, design_brief):
        return False
    if _object_matches_requirement_id(obj, working_memory.current_focus_requirement_id, design_brief):
        return False
    if deletion_requires_recent_addition and object_id not in recent_changed_ids:
        return False
    return True


def _object_matches_hard_requirement(obj: dict[str, Any], design_brief: DesignBrief) -> bool:
    return any(
        _object_matches_requirement_text(obj, requirement.text)
        for requirement in design_brief.requirements
        if requirement.type == "hard"
    )


def _object_matches_requirement_id(
    obj: dict[str, Any],
    requirement_id: str,
    design_brief: DesignBrief,
) -> bool:
    if not requirement_id:
        return False
    for requirement in design_brief.requirements:
        if requirement.id == requirement_id:
            return _object_matches_requirement_text(obj, requirement.text)
    return False


def _object_matches_requirement_text(obj: dict[str, Any], requirement_text: str) -> bool:
    description = _get_object_description(obj).lower()
    description_tokens = _extract_requirement_tokens(description)
    requirement_tokens = _extract_requirement_tokens(requirement_text)
    if not description_tokens or not requirement_tokens:
        return False
    return bool(description_tokens & requirement_tokens)


def _extract_requirement_tokens(text: str) -> set[str]:
    normalized = "".join(char.lower() if char.isalnum() else " " for char in text)
    stopwords = {
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "with",
        "one",
        "two",
        "three",
        "four",
        "five",
        "include",
        "create",
        "add",
        "place",
        "keep",
        "avoid",
        "do",
        "not",
        "near",
        "window",
        "room",
        "area",
    }
    return {
        token
        for token in normalized.split()
        if len(token) >= 3 and token not in stopwords
    }


def _mesh_volume(mesh: trimesh.Trimesh) -> float:
    volume = float(getattr(mesh, "volume", 0.0) or 0.0)
    if volume > 0:
        return volume
    extents = np.array(mesh.extents, dtype=float)
    return float(np.prod(np.maximum(extents, 0.0)))


def _get_object_id(obj: dict[str, Any], index: int) -> str:
    object_id = get_object_instance_id(obj)
    if object_id:
        return object_id
    return f"object-{index}"


def _get_object_description(obj: dict[str, Any]) -> str:
    for key in ("desc", "object_description", "name", "category"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return "object"


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
