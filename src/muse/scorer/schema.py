"""Schema normalization, I/O helpers, and unified room-context extraction.

Supports all major scene export formats:
- MUSE / 3D-FRONT style: ``room_envelope.bounds_bottom`` + ``room_envelope.bounds_top``
  (or top-level ``bounds_bottom`` + ``bounds_top``)
- Holodeck style: ``bounds_bottom`` alone (synthesizes default ceiling height 2.8 m)
  and explicit ``y_convention="center"`` conversion to bottom-Y
- LayoutVLM style: ``floor.polygon`` + ``walls`` (infers ceiling height from wall
  heights or falls back to default ceiling height 2.8 m)
"""

from __future__ import annotations

import copy
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

YConvention = Literal["bottom", "center"]

DEFAULT_CEILING_HEIGHT = 2.8
_UID_PREFIX = "object-"
_ROOM_SHELL_TAGS = {"room_shell", "room shell", "roomshell"}


@dataclass(frozen=True, slots=True)
class WallSegment:
    """One 2D wall segment on the XZ floor plane with outward unit normal."""

    id: str
    direction: str
    start: tuple[float, float]
    end: tuple[float, float]
    outward_normal: tuple[float, float]
    height: float | None = None


@dataclass(frozen=True, slots=True)
class RoomContext:
    """Normalized 3D room envelope and wall geometry."""

    polygon_xz: tuple[tuple[float, float], ...]
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    min_z: float
    max_z: float
    width: float
    depth: float
    height: float
    scale: float
    center_x: float
    center_z: float
    walls: tuple[WallSegment, ...]
    source_format: str
    ceiling_synthesized: bool = False


def load_json(path: str | Path) -> dict[str, Any] | None:
    """Load a JSON object from disk, returning ``None`` if missing or invalid."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_json(path: str | Path, payload: Any) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return file_path


def write_tsv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return file_path


def load_benchmark_cases(
    benchmark_path: str | Path,
    *,
    subset: str = "all",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load AuthorBench benchmark JSON or a single-case JSON."""
    payload = load_json(benchmark_path)
    if payload is None:
        raise FileNotFoundError(f"Benchmark JSON not found or unreadable: {benchmark_path}")

    cases: list[dict[str, Any]] = []
    if "construction_cases" in payload or "editing_cases" in payload:
        if subset in ("all", "construction"):
            for case in payload.get("construction_cases", []):
                if isinstance(case, dict):
                    item = copy.deepcopy(case)
                    item.setdefault("task_type", "construction")
                    cases.append(item)
        if subset in ("all", "editing"):
            for case in payload.get("editing_cases", []):
                if isinstance(case, dict):
                    item = copy.deepcopy(case)
                    item.setdefault("task_type", "editing")
                    cases.append(item)
    elif "cases" in payload and isinstance(payload["cases"], list):
        for case in payload["cases"]:
            if not isinstance(case, dict):
                continue
            task_type = str(case.get("task_type") or case.get("subset") or "construction").strip().lower()
            if subset != "all" and task_type != subset:
                continue
            item = copy.deepcopy(case)
            item.setdefault("task_type", task_type)
            cases.append(item)
    elif "goal_checks" in payload:
        item = copy.deepcopy(payload)
        item.setdefault("case_id", Path(benchmark_path).stem)
        item.setdefault("task_type", "editing" if item.get("initial_scene_path") or item.get("initial_scene") else "construction")
        cases.append(item)
    else:
        raise ValueError(f"Unrecognized AuthorBench payload schema in {benchmark_path}")

    return payload, cases


def is_room_shell_object(obj: dict[str, Any]) -> bool:
    """Identify synthetic room-shell meshes mistakenly placed inside ``objects[]``."""
    for key in ("uid", "id", "category", "desc", "name", "label"):
        val = str(obj.get(key) or "").strip().lower()
        if val in _ROOM_SHELL_TAGS:
            return True
    return False


def iter_scene_objects(scene: dict[str, Any], *, include_room_shell: bool = False) -> Iterator[dict[str, Any]]:
    """Iterate over object dicts in either flat (``objects``) or grouped (``groups``) scenes."""
    if not isinstance(scene, dict):
        return
    if "groups" in scene and isinstance(scene.get("groups"), list):
        for group in scene.get("groups", []):
            if not isinstance(group, dict):
                continue
            for obj in group.get("objects", []):
                if isinstance(obj, dict) and (include_room_shell or not is_room_shell_object(obj)):
                    yield obj
        return

    for obj in scene.get("objects", []):
        if isinstance(obj, dict) and (include_room_shell or not is_room_shell_object(obj)):
            yield obj


def ensure_scene_object_uids(scene: dict[str, Any]) -> dict[str, Any]:
    """Ensure every object in ``scene`` has a unique non-empty string ``uid``."""
    seen_uids: set[str] = set()
    next_index = 1

    def allocate_unused_uid() -> str:
        nonlocal next_index
        while f"{_UID_PREFIX}{next_index}" in seen_uids:
            next_index += 1
        uid = f"{_UID_PREFIX}{next_index}"
        seen_uids.add(uid)
        next_index += 1
        return uid

    for obj in iter_scene_objects(scene, include_room_shell=True):
        raw_uid = obj.get("uid")
        uid = str(raw_uid).strip() if isinstance(raw_uid, str) and raw_uid.strip() else ""
        if not uid:
            legacy_id = obj.get("id")
            if isinstance(legacy_id, str) and legacy_id.strip() and legacy_id.strip() not in seen_uids:
                uid = legacy_id.strip()
                seen_uids.add(uid)
            else:
                uid = allocate_unused_uid()
            obj["uid"] = uid
        elif uid in seen_uids:
            obj["uid"] = allocate_unused_uid()
        else:
            seen_uids.add(uid)

    return scene


def normalize_scene(
    scene: dict[str, Any],
    *,
    y_convention: YConvention = "bottom",
) -> dict[str, Any]:
    """Return a deep-copied, normalized scene dict in bottom-Y convention.

    - Assigns stable unique ``uid`` fields when missing.
    - Normalizes alias keys (``position`` -> ``pos``, ``dimensions``/``bbox`` -> ``size``,
      ``rotation`` -> ``rot``, ``object_description``/``category``/``name``/``label`` -> ``desc``).
    - Converts ``pos[1]`` from center-Y to bottom-Y when ``y_convention == "center"``.
    """
    if y_convention not in ("bottom", "center"):
        raise ValueError(f"Unsupported y_convention: {y_convention!r}; expected 'bottom' or 'center'.")

    prepared = copy.deepcopy(scene) if isinstance(scene, dict) else {}
    ensure_scene_object_uids(prepared)

    for obj in iter_scene_objects(prepared, include_room_shell=False):
        desc = (
            obj.get("desc")
            or obj.get("object_description")
            or obj.get("category")
            or obj.get("name")
            or obj.get("label")
        )
        if desc is not None and not str(obj.get("desc") or "").strip():
            obj["desc"] = str(desc).strip()

        if "pos" not in obj and "position" in obj:
            obj["pos"] = copy.deepcopy(obj["position"])
        if "size" not in obj:
            if "dimensions" in obj:
                obj["size"] = copy.deepcopy(obj["dimensions"])
            elif "bbox" in obj:
                obj["size"] = copy.deepcopy(obj["bbox"])
        if "rot" not in obj and "rotation" in obj:
            obj["rot"] = copy.deepcopy(obj["rotation"])

        if (
            y_convention == "center"
            and isinstance(obj.get("pos"), list)
            and len(obj["pos"]) >= 3
            and isinstance(obj.get("size"), list)
            and len(obj["size"]) >= 3
        ):
            try:
                pos = [float(v) for v in obj["pos"][:3]]
                size = [float(v) for v in obj["size"][:3]]
                pos[1] = pos[1] - abs(size[1]) / 2.0
                obj["pos"] = pos
            except (TypeError, ValueError):
                pass

    return prepared


def _parse_3d_points(raw_points: Any) -> list[tuple[float, float, float]]:
    """Parse list of 3D ``[x, y, z]`` or 2D ``[x, z]`` points into ``(x, y, z)`` tuples."""
    if not isinstance(raw_points, list):
        return []
    parsed: list[tuple[float, float, float]] = []
    for item in raw_points:
        if isinstance(item, dict):
            try:
                x = float(item["x"])
                z = float(item["z"])
                y = float(item.get("y", 0.0))
                parsed.append((x, y, z))
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)):
            if len(item) >= 3:
                try:
                    parsed.append((float(item[0]), float(item[1]), float(item[2])))
                except (TypeError, ValueError):
                    continue
            elif len(item) == 2:
                try:
                    parsed.append((float(item[0]), 0.0, float(item[1])))
                except (TypeError, ValueError):
                    continue
    return _dedupe_consecutive_polygon_points_3d(parsed)


def _dedupe_consecutive_polygon_points_3d(
    points: list[tuple[float, float, float]],
    eps: float = 1e-6,
) -> list[tuple[float, float, float]]:
    if not points:
        return []
    out: list[tuple[float, float, float]] = []
    for pt in points:
        if not out or math.hypot(pt[0] - out[-1][0], pt[2] - out[-1][2]) > eps:
            out.append(pt)
    if len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][2] - out[-1][2]) <= eps:
        out.pop()
    return out


def _polygon_signed_area_xz(points_xz: list[tuple[float, float]]) -> float:
    area = 0.0
    n = len(points_xz)
    for i in range(n):
        x1, z1 = points_xz[i]
        x2, z2 = points_xz[(i + 1) % n]
        area += x1 * z2 - x2 * z1
    return 0.5 * area


def _edge_outward_normal_xz(
    start: tuple[float, float],
    end: tuple[float, float],
    signed_area: float,
) -> tuple[float, float] | None:
    edge_x = end[0] - start[0]
    edge_z = end[1] - start[1]
    length = math.hypot(edge_x, edge_z)
    if length <= 1e-6:
        return None
    if signed_area >= 0.0:
        return (edge_z / length, -edge_x / length)
    return (-edge_z / length, edge_x / length)


def _normalize_2d_point(raw_point: Any) -> tuple[float, float] | None:
    if isinstance(raw_point, dict):
        try:
            if "z" in raw_point:
                return (float(raw_point["x"]), float(raw_point["z"]))
            return (float(raw_point["x"]), float(raw_point["y"]))
        except (KeyError, TypeError, ValueError):
            return None
    if not isinstance(raw_point, (list, tuple)):
        return None
    if len(raw_point) == 2:
        try:
            return (float(raw_point[0]), float(raw_point[1]))
        except (TypeError, ValueError):
            return None
    if len(raw_point) >= 3:
        try:
            return (float(raw_point[0]), float(raw_point[2]))
        except (TypeError, ValueError):
            return None
    return None


def _normalize_wall_normal(raw_normal: Any) -> tuple[float, float] | None:
    if not isinstance(raw_normal, (list, tuple)) or len(raw_normal) < 2:
        return None
    try:
        nx = float(raw_normal[0])
        nz = float(raw_normal[2] if len(raw_normal) >= 3 else raw_normal[1])
    except (TypeError, ValueError):
        return None
    length = math.hypot(nx, nz)
    if length <= 1e-6:
        return None
    return (nx / length, nz / length)


def normal_to_cardinal(normal: tuple[float, float]) -> str:
    """Convert an XZ outward normal into a cardinal direction."""
    nx, nz = normal
    if abs(nx) >= abs(nz):
        return "east" if nx >= 0.0 else "west"
    return "north" if nz >= 0.0 else "south"


def _outward_normal_for_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    room_center: tuple[float, float],
    signed_area: float | None = None,
) -> tuple[float, float] | None:
    edge_x = end[0] - start[0]
    edge_z = end[1] - start[1]
    length = math.hypot(edge_x, edge_z)
    if length <= 1e-6:
        return None
    cand_a = (edge_z / length, -edge_x / length)
    cand_b = (-edge_z / length, edge_x / length)
    if signed_area is not None and abs(signed_area) > 1e-6:
        return cand_a if signed_area > 0.0 else cand_b
    mid_x = 0.5 * (start[0] + end[0])
    mid_z = 0.5 * (start[1] + end[1])
    vec_x = mid_x - room_center[0]
    vec_z = mid_z - room_center[1]
    if vec_x * cand_a[0] + vec_z * cand_a[1] >= 0.0:
        return cand_a
    return cand_b


def _extract_wall_segments(
    scene: dict[str, Any],
    polygon_xz: list[tuple[float, float]],
    room_center: tuple[float, float],
) -> tuple[list[WallSegment], list[float]]:
    """Extract wall segments from explicit ``scene['walls']`` or derive from floor polygon."""
    signed_area = _polygon_signed_area_xz(polygon_xz) if len(polygon_xz) >= 3 else 0.0
    raw_walls = scene.get("walls")
    wall_heights: list[float] = []
    segments: list[WallSegment] = []

    if isinstance(raw_walls, list):
        for index, wall in enumerate(raw_walls):
            if not isinstance(wall, dict):
                continue
            raw_height = wall.get("height")
            height_val: float | None = None
            if raw_height is not None:
                try:
                    hv = float(raw_height)
                    if hv > 0.0:
                        height_val = hv
                        wall_heights.append(hv)
                except (TypeError, ValueError):
                    pass

            raw_segment = wall.get("segment")
            if not isinstance(raw_segment, list) or len(raw_segment) < 2:
                if "start" in wall and "end" in wall:
                    raw_segment = [wall["start"], wall["end"]]
                else:
                    continue
            start = _normalize_2d_point(raw_segment[0])
            end = _normalize_2d_point(raw_segment[1])
            if start is None or end is None:
                continue
            if math.hypot(end[0] - start[0], end[1] - start[1]) <= 1e-6:
                continue

            outward_normal = _normalize_wall_normal(wall.get("outward_normal"))
            if outward_normal is None:
                # Orient normal outward from the room center so LayoutVLM walls
                # without explicit outward_normal still get accurate normals.
                mid_x = 0.5 * (start[0] + end[0])
                mid_z = 0.5 * (start[1] + end[1])
                edge_x = end[0] - start[0]
                edge_z = end[1] - start[1]
                length = math.hypot(edge_x, edge_z)
                cand_a = (edge_z / length, -edge_x / length)
                cand_b = (-edge_z / length, edge_x / length)
                dot_a = (mid_x - room_center[0]) * cand_a[0] + (mid_z - room_center[1]) * cand_a[1]
                outward_normal = cand_a if dot_a >= 0.0 else cand_b

            raw_dir = str(wall.get("direction") or "").strip().lower()
            direction = raw_dir if raw_dir in {"north", "south", "east", "west"} else normal_to_cardinal(outward_normal)

            segments.append(
                WallSegment(
                    id=str(wall.get("id") or f"wall_{index}"),
                    direction=direction,
                    start=start,
                    end=end,
                    outward_normal=outward_normal,
                    height=height_val,
                )
            )

    if segments:
        return segments, wall_heights

    if len(polygon_xz) < 3:
        return [], wall_heights

    derived: list[WallSegment] = []
    for index in range(len(polygon_xz)):
        start = polygon_xz[index]
        end = polygon_xz[(index + 1) % len(polygon_xz)]
        outward_normal = _edge_outward_normal_xz(start, end, signed_area)
        if outward_normal is None:
            continue
        derived.append(
            WallSegment(
                id=f"wall_{index}",
                direction=normal_to_cardinal(outward_normal),
                start=start,
                end=end,
                outward_normal=outward_normal,
                height=None,
            )
        )
    return derived, wall_heights


def _polygon_from_walls(raw_walls: Any) -> list[tuple[float, float, float]]:
    """Fallback floor polygon extraction from wall segment endpoints."""
    if not isinstance(raw_walls, list):
        return []
    pts: list[tuple[float, float, float]] = []
    for wall in raw_walls:
        if not isinstance(wall, dict):
            continue
        raw_segment = wall.get("segment")
        if isinstance(raw_segment, list) and len(raw_segment) >= 2:
            start = _normalize_2d_point(raw_segment[0])
            if start is not None:
                pts.append((start[0], 0.0, start[1]))
    return _dedupe_consecutive_polygon_points_3d(pts)


def extract_room_context(
    scene: dict[str, Any],
    *,
    default_ceiling_height: float = DEFAULT_CEILING_HEIGHT,
) -> RoomContext | None:
    """Extract a unified 3D ``RoomContext`` from any supported scene schema.

    Priority order:
    1. ``room_envelope.bounds_bottom`` + ``room_envelope.bounds_top``
       (or top-level ``bounds_bottom`` + ``bounds_top``)
    2. ``bounds_bottom`` alone (synthesizes ceiling height from wall heights or ``default_ceiling_height``)
    3. ``floor.polygon`` + ``walls`` (LayoutVLM format)
    4. ``walls`` segments alone (fallback if polygon omitted)

    Returns ``None`` if no valid room geometry with >= 3 non-collinear vertices exists.
    """
    if not isinstance(scene, dict) or not scene:
        return None

    envelope = scene.get("room_envelope") if isinstance(scene.get("room_envelope"), dict) else {}
    raw_bottom = envelope.get("bounds_bottom")
    if not isinstance(raw_bottom, list) or len(raw_bottom) < 3:
        raw_bottom = scene.get("bounds_bottom")
    raw_top = envelope.get("bounds_top")
    if not isinstance(raw_top, list) or len(raw_top) < 3:
        raw_top = scene.get("bounds_top")

    bottom_pts = _parse_3d_points(raw_bottom)
    top_pts = _parse_3d_points(raw_top)

    source_format = ""
    if len(bottom_pts) >= 3 and len(top_pts) >= 3:
        source_format = "bounds_bottom_top"
    elif len(bottom_pts) >= 3:
        source_format = "bounds_bottom_default_ceiling"
    else:
        floor_obj = scene.get("floor") if isinstance(scene.get("floor"), dict) else {}
        floor_polygon = floor_obj.get("polygon")
        floor_pts = _parse_3d_points(floor_polygon)
        if len(floor_pts) >= 3:
            bottom_pts = floor_pts
            source_format = "floor_polygon_walls"
        else:
            wall_pts = _polygon_from_walls(scene.get("walls"))
            if len(wall_pts) >= 3:
                bottom_pts = wall_pts
                source_format = "walls_only"

    if len(bottom_pts) < 3:
        return None

    polygon_xz = [(pt[0], pt[2]) for pt in bottom_pts]
    if abs(_polygon_signed_area_xz(polygon_xz)) <= 1e-6:
        return None

    xs = [pt[0] for pt in polygon_xz]
    zs = [pt[1] for pt in polygon_xz]
    min_x, max_x = min(xs), max(xs)
    min_z, max_z = min(zs), max(zs)
    width = max_x - min_x
    depth = max_z - min_z
    if width <= 1e-6 or depth <= 1e-6:
        return None

    center_x = 0.5 * (min_x + max_x)
    center_z = 0.5 * (min_z + max_z)
    min_y = min(pt[1] for pt in bottom_pts)

    walls, wall_heights = _extract_wall_segments(scene, polygon_xz, (center_x, center_z))

    ceiling_synthesized = False
    if source_format == "bounds_bottom_top":
        max_y = max(pt[1] for pt in top_pts)
        if max_y <= min_y + 1e-3:
            max_y = min_y + (max(wall_heights) if wall_heights else float(default_ceiling_height))
            ceiling_synthesized = True
    elif wall_heights:
        max_y = min_y + max(wall_heights)
        ceiling_synthesized = False
    else:
        max_y = min_y + float(default_ceiling_height)
        ceiling_synthesized = True

    height = max(max_y - min_y, 1e-6)
    scale = max(min(width, depth), 1e-6)

    return RoomContext(
        polygon_xz=tuple(polygon_xz),
        min_x=min_x,
        max_x=max_x,
        min_y=min_y,
        max_y=max_y,
        min_z=min_z,
        max_z=max_z,
        width=width,
        depth=depth,
        height=height,
        scale=scale,
        center_x=center_x,
        center_z=center_z,
        walls=tuple(walls),
        source_format=source_format,
        ceiling_synthesized=ceiling_synthesized,
    )
