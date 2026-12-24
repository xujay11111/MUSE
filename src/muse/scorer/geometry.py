"""Self-contained 2D/3D geometry primitives for the standalone AuthorBench scorer.

Coordinate conventions (right-handed Y-up):
- Floor plane is XZ; vertical up is +Y.
- Internal normalized object positions store ``bottom_y = pos[1]``,
  ``center_y = bottom_y + size_y / 2``, ``top_y = bottom_y + size_y``.
- Local +Z ``(0, 0, 1)`` is the object forward axis; yaw ``theta`` rotates about +Y
  by ``+theta`` (right-hand rule), so:
    * ``forward = (sin(yaw), cos(yaw))``
    * ``right   = (cos(yaw), -sin(yaw))``
    * local XZ point ``(lx, lz)`` maps to
      ``(cx + lx * cos(yaw) + lz * sin(yaw), cz - lx * sin(yaw) + lz * cos(yaw))``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .schema import WallSegment

GEOMETRY_TOLERANCE = {
    "position_delta": 0.25,
    "size_relative_delta": 0.20,
    "rotation_l1_delta": 0.35,
}


@dataclass(slots=True)
class SceneObjectView:
    """Normalized geometric and semantic view of a single scene object."""

    uid: str
    desc: str
    category: str
    semantic_type: str
    canonical_type: str
    center_x: float
    center_y: float
    center_z: float
    size_x: float
    size_y: float
    size_z: float
    bottom_y: float
    top_y: float
    yaw: float
    rot_matrix: np.ndarray
    raw_rot: list[float]
    footprint: tuple[tuple[float, float], ...]
    aabb_min_x: float
    aabb_max_x: float
    aabb_min_z: float
    aabb_max_z: float
    tokens: frozenset[str]
    has_geometry: bool = True


def normalize_vector(value: Any, length: int) -> list[float]:
    if not isinstance(value, (list, tuple)):
        return [0.0] * length
    normalized: list[float] = []
    for item in value[:length]:
        try:
            val = float(item)
            normalized.append(val if math.isfinite(val) else 0.0)
        except (TypeError, ValueError):
            normalized.append(0.0)
    if len(normalized) < length:
        normalized.extend([0.0] * (length - len(normalized)))
    return normalized


def float_list(value: Any) -> list[float]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[float] = []
    for item in value:
        try:
            val = float(item)
            if not math.isfinite(val):
                return []
            out.append(val)
        except (TypeError, ValueError):
            return []
    return out


def object_has_geometry(obj: dict[str, Any]) -> bool:
    if not isinstance(obj, dict):
        return False
    pos = float_list(obj.get("pos"))
    size = float_list(obj.get("size"))
    if len(pos) < 3 or len(size) < 3:
        return False
    return all(s >= 0.0 for s in size[:3]) and (size[0] > 0.0 or size[1] > 0.0 or size[2] > 0.0)


def normalize_quaternion(raw_rot: Any) -> tuple[float, float, float, float] | None:
    """Parse ``[qx, qy, qz, qw]`` or ``{x,y,z,w}`` into a unit quaternion."""
    if isinstance(raw_rot, dict) and {"x", "y", "z", "w"} <= set(raw_rot.keys()):
        raw = [raw_rot["x"], raw_rot["y"], raw_rot["z"], raw_rot["w"]]
    elif isinstance(raw_rot, (list, tuple)) and len(raw_rot) == 4:
        raw = list(raw_rot)
    else:
        return None
    vals = float_list(raw)
    if len(vals) != 4:
        return None
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (vals[0] / norm, vals[1] / norm, vals[2] / norm, vals[3] / norm)


def euler_to_quaternion(rx: float, ry: float, rz: float) -> tuple[float, float, float, float]:
    """Convert Euler angles ``[rx, ry, rz]`` (intrinsic Y-X-Z order) to ``(qx, qy, qz, qw)``."""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    # q = q_y * q_x * q_z
    qw = cy * cx * cz + sy * sx * sz
    qx = cy * sx * cz + sy * cx * sz
    qy = sy * cx * cz - cy * sx * sz
    qz = cy * cx * sz - sy * sx * cz
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1e-8:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def extract_yaw(raw_rot: Any) -> float:
    """Extract yaw angle (radians, rotation about +Y) from quaternion, Euler, or scalar."""
    quat = normalize_quaternion(raw_rot)
    if quat is not None:
        qx, qy, qz, qw = quat
        siny_cosp = 2.0 * (qw * qy + qx * qz)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        return math.atan2(siny_cosp, cosy_cosp)
    if isinstance(raw_rot, (list, tuple)) and len(raw_rot) >= 2:
        vals = float_list(raw_rot)
        if len(vals) >= 2:
            return float(vals[1])
    if isinstance(raw_rot, dict) and "yaw" in raw_rot:
        try:
            return float(raw_rot["yaw"])
        except (TypeError, ValueError):
            return 0.0
    if isinstance(raw_rot, (int, float)) and math.isfinite(float(raw_rot)):
        return float(raw_rot)
    return 0.0


def rotation_matrix_from_rot(raw_rot: Any) -> np.ndarray:
    """Build a 3x3 right-handed rotation matrix from quaternion, Euler, or yaw."""
    quat = normalize_quaternion(raw_rot)
    if quat is None:
        if isinstance(raw_rot, (list, tuple)) and len(raw_rot) == 3:
            vals = float_list(raw_rot)
            if len(vals) == 3:
                quat = euler_to_quaternion(vals[0], vals[1], vals[2])
        elif isinstance(raw_rot, (int, float)) and math.isfinite(float(raw_rot)):
            quat = euler_to_quaternion(0.0, float(raw_rot), 0.0)
        elif isinstance(raw_rot, dict) and "yaw" in raw_rot:
            try:
                quat = euler_to_quaternion(0.0, float(raw_rot["yaw"]), 0.0)
            except (TypeError, ValueError):
                quat = (0.0, 0.0, 0.0, 1.0)
    if quat is None:
        return np.eye(3, dtype=np.float64)

    qx, qy, qz, qw = quat
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def build_footprint(
    center_x: float,
    center_z: float,
    size_x: float,
    size_z: float,
    yaw: float,
) -> tuple[tuple[float, float], ...]:
    """Build the 4 XZ footprint corners rotated by ``+yaw`` (agreeing with ``R_y(+yaw)``).

    For local ``(lx, lz)``:
    - ``world_x = center_x + lx * cos(yaw) + lz * sin(yaw)``
    - ``world_z = center_z - lx * sin(yaw) + lz * cos(yaw)``
    Thus local front ``(0, +half_z)`` maps along ``target_forward = (sin(yaw), cos(yaw))``
    and local right ``(+half_x, 0)`` maps along ``target_right = (cos(yaw), -sin(yaw))``.
    """
    half_x = abs(float(size_x)) * 0.5
    half_z = abs(float(size_z)) * 0.5
    local_corners = (
        (-half_x, -half_z),
        (-half_x, half_z),
        (half_x, half_z),
        (half_x, -half_z),
    )
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    return tuple(
        (
            center_x + local_x * cos_yaw + local_z * sin_yaw,
            center_z - local_x * sin_yaw + local_z * cos_yaw,
        )
        for local_x, local_z in local_corners
    )


def obb_corners_3d(obj: SceneObjectView) -> np.ndarray:
    """Return the ``(8, 3)`` world-space corners of ``obj``'s oriented 3D bounding box."""
    hx = abs(obj.size_x) * 0.5
    hy = abs(obj.size_y) * 0.5
    hz = abs(obj.size_z) * 0.5
    local = np.array(
        [
            [-hx, -hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, -hy, -hz],
            [-hx, hy, -hz],
            [-hx, hy, hz],
            [hx, hy, hz],
            [hx, hy, -hz],
        ],
        dtype=np.float64,
    )
    center = np.array([obj.center_x, obj.center_y, obj.center_z], dtype=np.float64)
    return local @ obj.rot_matrix.T + center


def center_distance(subject: SceneObjectView, target: SceneObjectView) -> float:
    """Horizontal (XZ) center-to-center distance."""
    return math.dist((subject.center_x, subject.center_z), (target.center_x, target.center_z))


def center_distance_3d(subject: SceneObjectView, target: SceneObjectView) -> float:
    """3D Euclidean center-to-center distance."""
    return math.dist(
        (subject.center_x, subject.center_y, subject.center_z),
        (target.center_x, target.center_y, target.center_z),
    )


def _polygon_area_2d(poly: Sequence[tuple[float, float]]) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _ensure_ccw(poly: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    n = len(poly)
    if n < 3:
        return list(poly)
    signed = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        signed += x1 * y2 - x2 * y1
    return list(poly) if signed >= 0.0 else list(reversed(poly))


def _clip_convex_polygon(
    subject_poly: Sequence[tuple[float, float]],
    clip_poly: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clipping of two convex 2D polygons."""
    output = _ensure_ccw(subject_poly)
    clip = _ensure_ccw(clip_poly)
    if len(output) < 3 or len(clip) < 3:
        return []

    def is_inside(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> bool:
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-12

    def intersect(
        s: tuple[float, float],
        e: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> tuple[float, float]:
        dc_x, dc_y = a[0] - b[0], a[1] - b[1]
        dp_x, dp_y = s[0] - e[0], s[1] - e[1]
        denom = dc_x * dp_y - dc_y * dp_x
        if abs(denom) <= 1e-12:
            return e
        n1 = a[0] * b[1] - a[1] * b[0]
        n2 = s[0] * e[1] - s[1] * e[0]
        return ((n1 * dp_x - n2 * dc_x) / denom, (n1 * dp_y - n2 * dc_y) / denom)

    for i in range(len(clip)):
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        input_list = output
        output = []
        if not input_list:
            break
        s = input_list[-1]
        for e in input_list:
            if is_inside(e, a, b):
                if not is_inside(s, a, b):
                    output.append(intersect(s, e, a, b))
                output.append(e)
            elif is_inside(s, a, b):
                output.append(intersect(s, e, a, b))
            s = e
    return output


def footprint_overlap_ratio_xz(subject: SceneObjectView, target: SceneObjectView) -> float:
    """Exact rotated 2D footprint intersection area divided by ``min(area_s, area_t)``."""
    area_s = _polygon_area_2d(subject.footprint)
    area_t = _polygon_area_2d(target.footprint)
    denom = min(area_s, area_t)
    if denom <= 1e-8:
        return 0.0
    clipped = _clip_convex_polygon(subject.footprint, target.footprint)
    overlap_area = _polygon_area_2d(clipped)
    return min(1.0, overlap_area / denom)


def aabb_overlap_ratio_xz(subject: SceneObjectView, target: SceneObjectView) -> float:
    """Axis-aligned XZ overlap ratio (retained as helper)."""
    overlap_x = max(0.0, min(subject.aabb_max_x, target.aabb_max_x) - max(subject.aabb_min_x, target.aabb_min_x))
    overlap_z = max(0.0, min(subject.aabb_max_z, target.aabb_max_z) - max(subject.aabb_min_z, target.aabb_min_z))
    overlap_area = overlap_x * overlap_z
    subject_area = max((subject.aabb_max_x - subject.aabb_min_x) * (subject.aabb_max_z - subject.aabb_min_z), 1e-6)
    target_area = max((target.aabb_max_x - target.aabb_min_x) * (target.aabb_max_z - target.aabb_min_z), 1e-6)
    return overlap_area / max(min(subject_area, target_area), 1e-6)


def point_to_segment_distance(
    point_x: float,
    point_z: float,
    seg_start: tuple[float, float],
    seg_end: tuple[float, float],
) -> float:
    sx, sz = seg_start
    ex, ez = seg_end
    dx = ex - sx
    dz = ez - sz
    seg_len_sq = dx * dx + dz * dz
    if seg_len_sq <= 1e-10:
        return math.dist((point_x, point_z), seg_start)
    t = ((point_x - sx) * dx + (point_z - sz) * dz) / seg_len_sq
    t = min(max(t, 0.0), 1.0)
    return math.dist((point_x, point_z), (sx + t * dx, sz + t * dz))


def point_in_polygon_xz(
    x: float,
    z: float,
    polygon: Sequence[tuple[float, float]],
    *,
    boundary_tolerance: float = 0.02,
) -> bool:
    """Test whether 2D point ``(x, z)`` lies inside or within ``boundary_tolerance`` of ``polygon``."""
    n = len(polygon)
    if n < 3:
        return False

    for i in range(n):
        if point_to_segment_distance(x, z, polygon[i], polygon[(i + 1) % n]) <= boundary_tolerance:
            return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, zi = polygon[i]
        xj, zj = polygon[j]
        if ((zi > z) != (zj > z)) and (x < (xj - xi) * (z - zi) / (zj - zi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def min_distance_to_walls(subject: SceneObjectView, walls: Sequence[WallSegment]) -> float:
    """Minimum horizontal distance from ``subject``'s footprint to any wall segment."""
    if not walls:
        return math.inf
    corners = subject.footprint
    midpoints = [
        (
            0.5 * (corners[i][0] + corners[(i + 1) % len(corners)][0]),
            0.5 * (corners[i][1] + corners[(i + 1) % len(corners)][1]),
        )
        for i in range(len(corners))
    ]
    sample_points = (*corners, *midpoints, (subject.center_x, subject.center_z))
    return min(
        point_to_segment_distance(px, pz, wall.start, wall.end)
        for px, pz in sample_points
        for wall in walls
    )


def direction_projections(subject: SceneObjectView, target: SceneObjectView) -> dict[str, float]:
    """Project ``subject - target`` onto ``target``'s local forward/right frame."""
    offset_x = subject.center_x - target.center_x
    offset_z = subject.center_z - target.center_z
    target_forward = (math.sin(target.yaw), math.cos(target.yaw))
    target_right = (target_forward[1], -target_forward[0])
    return {
        "forward_projection": round(offset_x * target_forward[0] + offset_z * target_forward[1], 4),
        "right_projection": round(offset_x * target_right[0] + offset_z * target_right[1], 4),
        "center_distance": round(math.hypot(offset_x, offset_z), 4),
    }


def direction_relation_holds(
    predicate: str,
    subject: SceneObjectView,
    target: SceneObjectView,
    tolerance: float,
    *,
    max_distance: float | None = None,
    require_45_cone: bool = True,
) -> bool:
    """Check directional relation with 45-degree angular cone and optional distance bound.

    Enforces ``|off_axis| <= |on_axis|`` when ``require_45_cone=True`` so objects
    placed far off-axis in the same half-plane do not falsely pass.
    """
    offset_x = subject.center_x - target.center_x
    offset_z = subject.center_z - target.center_z
    dist = math.hypot(offset_x, offset_z)
    if max_distance is not None and dist > max_distance:
        return False

    target_forward = (math.sin(target.yaw), math.cos(target.yaw))
    target_right = (target_forward[1], -target_forward[0])
    forward_proj = offset_x * target_forward[0] + offset_z * target_forward[1]
    right_proj = offset_x * target_right[0] + offset_z * target_right[1]

    if predicate == "left_of":
        if right_proj > -tolerance:
            return False
        return (not require_45_cone) or (abs(forward_proj) <= abs(right_proj))
    if predicate == "right_of":
        if right_proj < tolerance:
            return False
        return (not require_45_cone) or (abs(forward_proj) <= abs(right_proj))
    if predicate == "front_of":
        if forward_proj < tolerance:
            return False
        return (not require_45_cone) or (abs(right_proj) <= abs(forward_proj))
    if predicate == "behind":
        if forward_proj > -tolerance:
            return False
        return (not require_45_cone) or (abs(right_proj) <= abs(forward_proj))
    return False


def angle_difference_degrees(angle_a: float, angle_b: float) -> float:
    """Unsigned smallest angular difference in ``[0, 180]`` degrees."""
    raw = abs(math.degrees(angle_a - angle_b)) % 360.0
    return min(raw, 360.0 - raw)


def parallel_axis_difference_degrees(angle_a: float, angle_b: float) -> float:
    """Unsigned parallel-axis difference (mod 180) in ``[0, 90]`` degrees."""
    raw = angle_difference_degrees(angle_a, angle_b)
    return min(raw, abs(180.0 - raw))


def l1_delta(a: Any, b: Any) -> float:
    av = float_list(a)
    bv = float_list(b)
    if not av or not bv or len(av) != len(bv):
        return math.inf
    return sum(abs(x - y) for x, y in zip(av, bv))


def relative_l1_delta(a: Any, b: Any) -> float:
    av = float_list(a)
    bv = float_list(b)
    if not av or not bv or len(av) != len(bv):
        return math.inf
    denom = sum(abs(x) for x in av) or 1.0
    return sum(abs(x - y) for x, y in zip(av, bv)) / denom


def rotation_l1_delta(rot_a: Any, rot_b: Any) -> float:
    """Rotation L1 delta handling quaternion antipodal equivalence (``q`` == ``-q``).

    - For 4D quaternions: ``min(l1(q1, q2), l1(q1, -q2))`` on unit quaternions.
    - For 3D Euler vectors: wrapped angular L1 sum ``sum(|wrap_pi(a_i - b_i)|)``.
    - For mixed representations (e.g. Euler vs quaternion): converts both to unit
      quaternions and evaluates antipodal-invariant L1 distance.
    """
    qa = normalize_quaternion(rot_a)
    qb = normalize_quaternion(rot_b)
    if qa is not None and qb is not None:
        direct = sum(abs(x - y) for x, y in zip(qa, qb))
        antipodal = sum(abs(x + y) for x, y in zip(qa, qb))
        return min(direct, antipodal)

    va = float_list(rot_a)
    vb = float_list(rot_b)
    if len(va) == 3 and len(vb) == 3:
        total = 0.0
        for a, b in zip(va, vb):
            diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
            total += abs(diff)
        return total

    # Mixed format fallback: convert both to quaternions.
    if qa is None and len(va) == 3:
        qa = euler_to_quaternion(va[0], va[1], va[2])
    if qb is None and len(vb) == 3:
        qb = euler_to_quaternion(vb[0], vb[1], vb[2])
    if qa is not None and qb is not None:
        direct = sum(abs(x - y) for x, y in zip(qa, qb))
        antipodal = sum(abs(x + y) for x, y in zip(qa, qb))
        return min(direct, antipodal)

    return l1_delta(rot_a, rot_b)


def geometry_unchanged(
    before: dict[str, Any],
    after: dict[str, Any],
    tolerance: dict[str, Any] | None = None,
) -> bool:
    """Check whether position, size, and rotation (with ``q == -q``) are preserved."""
    tol = tolerance or {}
    position_limit = float(tol.get("position_delta", GEOMETRY_TOLERANCE["position_delta"]))
    size_limit = float(tol.get("size_relative_delta", GEOMETRY_TOLERANCE["size_relative_delta"]))
    rotation_limit = float(tol.get("rotation_l1_delta", GEOMETRY_TOLERANCE["rotation_l1_delta"]))
    return (
        l1_delta(before.get("pos"), after.get("pos")) <= position_limit
        and relative_l1_delta(before.get("size"), after.get("size")) <= size_limit
        and rotation_l1_delta(before.get("rot"), after.get("rot")) <= rotation_limit
    )


def cluster_radius(objects: Sequence[SceneObjectView]) -> float:
    if not objects:
        return 0.0
    cx = sum(obj.center_x for obj in objects) / len(objects)
    cz = sum(obj.center_z for obj in objects) / len(objects)
    return max(math.dist((obj.center_x, obj.center_z), (cx, cz)) for obj in objects)


def max_pairwise_distance(objects: Sequence[SceneObjectView]) -> float:
    if len(objects) < 2:
        return 0.0
    return max(
        center_distance(objects[i], objects[j])
        for i in range(len(objects))
        for j in range(i + 1, len(objects))
    )
