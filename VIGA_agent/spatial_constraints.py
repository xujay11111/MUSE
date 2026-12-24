from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from utils.scene_ids import ensure_scene_object_uids, iter_scene_objects
from .object_types import infer_canonical_type, infer_semantic_type


_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "on",
    "room",
    "to",
    "in",
    "left",
    "right",
}

_TOKEN_ALIASES = {
    "bookshelves": "bookshelf",
    "shelves": "shelf",
    "chairs": "chair",
    "tables": "table",
    "desks": "desk",
    "lamps": "lamp",
    "sofas": "sofa",
    "couches": "couch",
    "benches": "bench",
    "nightstands": "nightstand",
    "cabinets": "cabinet",
}

_REFERENCE_CLAUSE_PATTERNS = (
    r"\s+on\s+(?:the\s+)?left\s+side\s+of\s+.+$",
    r"\s+on\s+(?:the\s+)?right\s+side\s+of\s+.+$",
    r"\s+to\s+the\s+left\s+of\s+.+$",
    r"\s+to\s+the\s+right\s+of\s+.+$",
    r"\s+left\s+of\s+.+$",
    r"\s+right\s+of\s+.+$",
    r"\s+in\s+front\s+of\s+.+$",
    r"\s+behind\s+.+$",
    r"\s+near\s+.+$",
    r"\s+next\s+to\s+.+$",
    r"\s+beside\s+.+$",
    r"\s+against\s+(?:the\s+)?wall.*$",
)


@dataclass(slots=True)
class SpatialObjectView:
    uid: str
    desc: str
    semantic_type: str
    canonical_type: str
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    yaw: float
    footprint: list[tuple[float, float]]
    aabb_min_x: float
    aabb_max_x: float
    aabb_min_z: float
    aabb_max_z: float
    bottom_y: float
    top_y: float
    tokens: set[str]


@dataclass(slots=True)
class SpatialWallSegment:
    id: str
    direction: str
    start: tuple[float, float]
    end: tuple[float, float]
    outward_normal: tuple[float, float]


@dataclass(slots=True)
class SpatialRoomContext:
    width: float
    depth: float
    scale: float
    center_x: float
    center_z: float
    walls: list[SpatialWallSegment]


def collect_scene_object_views(scene: dict[str, Any]) -> list[SpatialObjectView]:
    scene = ensure_scene_object_uids(scene)
    objects: list[SpatialObjectView] = []
    for obj in iter_scene_objects(scene):
        uid = str(obj.get("uid") or obj.get("id") or "").strip()
        desc = str(obj.get("desc") or obj.get("object_description") or obj.get("name") or "").strip()
        if not uid or not desc:
            continue
        pos = normalize_vector(obj.get("pos"), length=3)
        size = normalize_vector(obj.get("size"), length=3)
        yaw = extract_yaw(obj.get("rot"))
        footprint = build_footprint(pos[0], pos[2], size[0], size[2], yaw)
        xs = [point[0] for point in footprint]
        zs = [point[1] for point in footprint]
        semantic_type = infer_semantic_type(desc)
        canonical_type = infer_canonical_type(desc)
        objects.append(
            SpatialObjectView(
                uid=uid,
                desc=desc,
                semantic_type=semantic_type,
                canonical_type=canonical_type,
                center_x=float(pos[0]),
                center_y=float(pos[1] + size[1] / 2.0),
                center_z=float(pos[2]),
                size_x=float(size[0]),
                size_y=float(size[1]),
                size_z=float(size[2]),
                yaw=yaw,
                footprint=footprint,
                aabb_min_x=min(xs),
                aabb_max_x=max(xs),
                aabb_min_z=min(zs),
                aabb_max_z=max(zs),
                bottom_y=float(pos[1]),
                top_y=float(pos[1] + size[1]),
                tokens=normalize_tokens(desc),
            )
        )
    return objects


def build_room_context(scene: dict[str, Any]) -> SpatialRoomContext | None:
    room_envelope = scene.get("room_envelope", {})
    raw_points = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    points = normalize_room_points(raw_points)
    if len(points) < 3:
        return None

    xs = [point[0] for point in points]
    zs = [point[1] for point in points]
    width = max(xs) - min(xs)
    depth = max(zs) - min(zs)
    scale = max(min(width, depth), 1e-6)
    return SpatialRoomContext(
        width=width,
        depth=depth,
        scale=scale,
        center_x=(max(xs) + min(xs)) / 2.0,
        center_z=(max(zs) + min(zs)) / 2.0,
        walls=extract_wall_segments(scene, raw_points),
    )


def normalize_room_points(raw_points: Any) -> list[tuple[float, float]]:
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        return []
    points: list[tuple[float, float]] = []
    for item in raw_points:
        if not isinstance(item, list) or len(item) < 3:
            continue
        try:
            points.append((float(item[0]), float(item[2])))
        except Exception:
            continue
    return points


def extract_wall_segments(scene: dict[str, Any], raw_bounds_bottom: Any) -> list[SpatialWallSegment]:
    bounds_points = normalize_room_points(raw_bounds_bottom)
    if len(bounds_points) < 3:
        return []

    walls = scene.get("walls", [])
    segments: list[SpatialWallSegment] = []
    if isinstance(walls, list):
        for index, wall in enumerate(walls):
            if not isinstance(wall, dict):
                continue
            segment = wall.get("segment")
            if not isinstance(segment, list) or len(segment) < 2:
                continue
            start = normalize_segment_point(segment[0])
            end = normalize_segment_point(segment[1])
            if start is None or end is None:
                continue
            outward_normal = normalize_wall_normal(wall.get("outward_normal"))
            if outward_normal is None and index < len(bounds_points):
                outward_normal = edge_outward_normal(raw_bounds_bottom, index)
            if outward_normal is None:
                continue
            segments.append(
                SpatialWallSegment(
                    id=str(wall.get("id") or f"wall_{index}"),
                    direction=str(wall.get("direction") or normal_to_cardinal(outward_normal)),
                    start=start,
                    end=end,
                    outward_normal=outward_normal,
                )
            )
    if segments:
        return segments

    derived: list[SpatialWallSegment] = []
    for index in range(len(bounds_points)):
        start = bounds_points[index]
        end = bounds_points[(index + 1) % len(bounds_points)]
        outward_normal = edge_outward_normal(raw_bounds_bottom, index)
        if outward_normal is None:
            continue
        derived.append(
            SpatialWallSegment(
                id=f"wall_{index}",
                direction=normal_to_cardinal(outward_normal),
                start=start,
                end=end,
                outward_normal=outward_normal,
            )
        )
    return derived


def normalize_segment_point(raw_point: Any) -> tuple[float, float] | None:
    if not isinstance(raw_point, list) or len(raw_point) < 2:
        return None
    try:
        return (float(raw_point[0]), float(raw_point[1]))
    except Exception:
        return None


def normalize_wall_normal(raw_normal: Any) -> tuple[float, float] | None:
    if not isinstance(raw_normal, list) or len(raw_normal) < 2:
        return None
    try:
        normal_x = float(raw_normal[0])
        normal_z = float(raw_normal[1])
    except Exception:
        return None
    length = math.hypot(normal_x, normal_z)
    if length <= 1e-6:
        return None
    return (normal_x / length, normal_z / length)


def polygon_signed_area(points: list[Any]) -> float:
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += float(point[0]) * float(next_point[2]) - float(next_point[0]) * float(point[2])
    return area / 2.0


def edge_outward_normal(points: Any, index: int) -> tuple[float, float] | None:
    if not isinstance(points, list) or index >= len(points):
        return None
    start = points[index]
    end = points[(index + 1) % len(points)]
    edge_x = float(end[0]) - float(start[0])
    edge_z = float(end[2]) - float(start[2])
    length = float(math.hypot(edge_x, edge_z))
    if length <= 1e-6:
        return None
    if polygon_signed_area(points) >= 0.0:
        return (edge_z / length, -edge_x / length)
    return (-edge_z / length, edge_x / length)


def normal_to_cardinal(normal: tuple[float, float]) -> str:
    normal_x, normal_z = normal
    if abs(normal_x) >= abs(normal_z):
        return "east" if normal_x >= 0.0 else "west"
    return "north" if normal_z >= 0.0 else "south"


def match_objects(label: str, objects: list[SpatialObjectView]) -> list[SpatialObjectView]:
    label_tokens = normalize_tokens(label)
    if not label_tokens:
        return []
    head_token = last_non_stopword_token(label)
    scored: list[tuple[float, SpatialObjectView]] = []
    for item in objects:
        if head_token and head_token not in item.tokens:
            continue
        overlap = label_tokens & item.tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(label_tokens), 1)
        if score > 0.5:
            scored.append((score, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1].uid))
    return [item for _score, item in scored]


def normalize_tokens(text: str) -> set[str]:
    text = strip_reference_clauses(text)
    tokens: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        normalized = _TOKEN_ALIASES.get(token, token)
        if normalized.endswith("s") and len(normalized) > 3 and normalized not in {"glass"}:
            normalized = _TOKEN_ALIASES.get(normalized, normalized[:-1])
        if normalized in _STOPWORDS:
            continue
        tokens.add(normalized)
    return tokens


def last_non_stopword_token(text: str) -> str:
    text = strip_reference_clauses(text)
    candidates = [
        _TOKEN_ALIASES.get(token, token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS
    ]
    if not candidates:
        return ""
    token = candidates[-1]
    if token.endswith("s") and len(token) > 3 and token not in {"glass"}:
        token = _TOKEN_ALIASES.get(token, token[:-1])
    return token


def strip_reference_clauses(text: str) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
    for pattern in _REFERENCE_CLAUSE_PATTERNS:
        normalized = re.sub(pattern, "", normalized)
    return normalized.strip()


def normalize_vector(value: Any, length: int) -> list[float]:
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


def extract_yaw(raw_rot: Any) -> float:
    if isinstance(raw_rot, list) and len(raw_rot) == 4:
        try:
            x_coord, y_coord, z_coord, w_coord = [float(item) for item in raw_rot]
            siny_cosp = 2.0 * (w_coord * y_coord + x_coord * z_coord)
            cosy_cosp = 1.0 - 2.0 * (y_coord * y_coord + z_coord * z_coord)
            return math.atan2(siny_cosp, cosy_cosp)
        except Exception:
            return 0.0
    if isinstance(raw_rot, list) and len(raw_rot) >= 2:
        try:
            return float(raw_rot[1])
        except Exception:
            return 0.0
    return 0.0


def build_footprint(
    center_x: float,
    center_z: float,
    size_x: float,
    size_z: float,
    yaw: float,
) -> list[tuple[float, float]]:
    half_x = size_x / 2.0
    half_z = size_z / 2.0
    local_corners = [
        (-half_x, -half_z),
        (-half_x, half_z),
        (half_x, half_z),
        (half_x, -half_z),
    ]
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    return [
        (
            center_x + local_x * cos_yaw - local_z * sin_yaw,
            center_z + local_x * sin_yaw + local_z * cos_yaw,
        )
        for local_x, local_z in local_corners
    ]


def center_distance(subject: SpatialObjectView, target: SpatialObjectView) -> float:
    return math.dist((subject.center_x, subject.center_z), (target.center_x, target.center_z))


def aabb_overlap_ratio_xz(subject: SpatialObjectView, target: SpatialObjectView) -> float:
    overlap_x = max(0.0, min(subject.aabb_max_x, target.aabb_max_x) - max(subject.aabb_min_x, target.aabb_min_x))
    overlap_z = max(0.0, min(subject.aabb_max_z, target.aabb_max_z) - max(subject.aabb_min_z, target.aabb_min_z))
    overlap_area = overlap_x * overlap_z
    subject_area = max((subject.aabb_max_x - subject.aabb_min_x) * (subject.aabb_max_z - subject.aabb_min_z), 1e-6)
    target_area = max((target.aabb_max_x - target.aabb_min_x) * (target.aabb_max_z - target.aabb_min_z), 1e-6)
    return overlap_area / max(min(subject_area, target_area), 1e-6)


def min_distance_to_walls(subject: SpatialObjectView, walls: list[SpatialWallSegment]) -> float:
    sample_points = [*subject.footprint, (subject.center_x, subject.center_z)]
    return min(
        point_to_segment_distance(point_x, point_z, wall.start, wall.end)
        for point_x, point_z in sample_points
        for wall in walls
    )


def point_to_segment_distance(
    point_x: float,
    point_z: float,
    wall_start: tuple[float, float],
    wall_end: tuple[float, float],
) -> float:
    start_x, start_z = wall_start
    end_x, end_z = wall_end
    delta_x = end_x - start_x
    delta_z = end_z - start_z
    segment_length_sq = delta_x * delta_x + delta_z * delta_z
    if segment_length_sq <= 1e-8:
        return math.dist((point_x, point_z), wall_start)
    projection = ((point_x - start_x) * delta_x + (point_z - start_z) * delta_z) / segment_length_sq
    projection = min(max(projection, 0.0), 1.0)
    closest_x = start_x + projection * delta_x
    closest_z = start_z + projection * delta_z
    return math.dist((point_x, point_z), (closest_x, closest_z))


def direction_relation_holds(
    predicate: str,
    subject: SpatialObjectView,
    target: SpatialObjectView,
    tolerance: float,
) -> bool:
    offset_x = subject.center_x - target.center_x
    offset_z = subject.center_z - target.center_z
    target_forward = (math.sin(target.yaw), math.cos(target.yaw))
    target_right = (target_forward[1], -target_forward[0])
    forward_projection = offset_x * target_forward[0] + offset_z * target_forward[1]
    right_projection = offset_x * target_right[0] + offset_z * target_right[1]
    if predicate == "left_of":
        return right_projection <= -tolerance
    if predicate == "right_of":
        return right_projection >= tolerance
    if predicate == "front_of":
        return forward_projection >= tolerance
    if predicate == "behind":
        return forward_projection <= -tolerance
    return False


def minimal_angle_difference_degrees(angle_a: float, angle_b: float) -> float:
    delta = abs(math.degrees(angle_a - angle_b)) % 360.0
    delta = min(delta, 360.0 - delta)
    return min(delta, abs(delta - 180.0))
