"""Standalone, uniform 3D Oriented Bounding Box (OBB) physics evaluator.

Design guarantees:
- Zero imports from ``VIGA_agent/``.
- Uniform oriented 3D OBB collision (exact 15-axis Separating Axis Theorem) and
  polygonal room OOB checking by default across ALL evaluated methods — never
  unrotated AABB, and never silently mixing real meshes for one method with solid
  boxes for another.
- Optional mesh-mode collision ONLY when ``models_base_path`` is explicitly passed
  (and ``trimesh`` is installed), while always logging ``collision_mode`` and
  ``proxy_rate`` per case.
- NEVER silently returns ``OOB=0, Col=0`` on missing scenes or missing room
  geometry: returns ``available=False, valid=False`` with ``None`` metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .geometry import SceneObjectView, obb_corners_3d, point_in_polygon_xz
from .matcher import collect_scene_object_views
from .schema import (
    DEFAULT_CEILING_HEIGHT,
    RoomContext,
    YConvention,
    extract_room_context,
    iter_scene_objects,
    normalize_scene,
)


@dataclass(slots=True)
class PhysicsResult:
    """Per-scene physics evaluation output."""

    available: bool
    valid: bool
    collision_mode: str
    num_objects: int
    num_oob_objects: int | None
    num_colliding_pairs: int | None
    out_of_bounds_rate: float | None
    collision_rate: float | None
    proxy_count: int
    real_mesh_count: int
    proxy_rate: float | None
    room_source_format: str | None = None
    ceiling_synthesized: bool = False
    oob_uids: list[str] = field(default_factory=list)
    colliding_pairs: list[tuple[str, str]] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "valid": self.valid,
            "collision_mode": self.collision_mode,
            "num_objects": self.num_objects,
            "num_oob_objects": self.num_oob_objects,
            "num_colliding_pairs": self.num_colliding_pairs,
            "out_of_bounds_rate": self.out_of_bounds_rate,
            "collision_rate": self.collision_rate,
            "proxy_count": self.proxy_count,
            "real_mesh_count": self.real_mesh_count,
            "proxy_rate": self.proxy_rate,
            "room_source_format": self.room_source_format,
            "ceiling_synthesized": self.ceiling_synthesized,
            "oob_uids": list(self.oob_uids),
            "colliding_pairs": [list(pair) for pair in self.colliding_pairs],
            "error": self.error,
        }


def obb_is_oob(
    obj: SceneObjectView,
    room: RoomContext,
    *,
    oob_tolerance: float = 0.02,
) -> bool:
    """Check whether any of the 8 corners of ``obj``'s 3D OBB lies outside ``room``."""
    corners = obb_corners_3d(obj)
    min_y_limit = room.min_y - oob_tolerance
    max_y_limit = room.max_y + oob_tolerance
    for corner in corners:
        cx, cy, cz = float(corner[0]), float(corner[1]), float(corner[2])
        if cy < min_y_limit or cy > max_y_limit:
            return True
        if not point_in_polygon_xz(cx, cz, room.polygon_xz, boundary_tolerance=oob_tolerance):
            return True
    return False


def obb_boxes_collide(
    obj_a: SceneObjectView,
    obj_b: SceneObjectView,
    *,
    collision_tolerance: float = 0.02,
) -> bool:
    """Exact 15-axis Separating Axis Theorem (SAT) for two 3D OBBs.

    Returns ``True`` iff the minimum penetration depth across all valid separating
    axes strictly exceeds ``collision_tolerance`` (default ``0.02`` m = 2 cm).
    Touching surfaces (e.g., lamp resting on desk) have penetration ``<= 0.02`` m
    and are NOT flagged as collisions.
    """
    ea = np.array([abs(obj_a.size_x), abs(obj_a.size_y), abs(obj_a.size_z)], dtype=np.float64) * 0.5
    eb = np.array([abs(obj_b.size_x), abs(obj_b.size_y), abs(obj_b.size_z)], dtype=np.float64) * 0.5
    if np.any(ea <= 1e-6) or np.any(eb <= 1e-6):
        return False

    ca = np.array([obj_a.center_x, obj_a.center_y, obj_a.center_z], dtype=np.float64)
    cb = np.array([obj_b.center_x, obj_b.center_y, obj_b.center_z], dtype=np.float64)
    t = cb - ca

    # Broad-phase bounding sphere rejection.
    max_reach = float(np.linalg.norm(ea) + np.linalg.norm(eb))
    if float(np.dot(t, t)) >= (max_reach - collision_tolerance) ** 2 and max_reach > collision_tolerance:
        return False

    # Box local unit axes are columns of rotation matrices.
    ra = obj_a.rot_matrix
    rb = obj_b.rot_matrix
    axes_a = (ra[:, 0], ra[:, 1], ra[:, 2])
    axes_b = (rb[:, 0], rb[:, 1], rb[:, 2])

    candidate_axes: list[np.ndarray] = [*axes_a, *axes_b]
    for ax in axes_a:
        for bx in axes_b:
            cross = np.cross(ax, bx)
            norm = float(np.linalg.norm(cross))
            if norm > 1e-6:
                candidate_axes.append(cross / norm)

    for axis in candidate_axes:
        proj_a = float(
            ea[0] * abs(np.dot(axes_a[0], axis))
            + ea[1] * abs(np.dot(axes_a[1], axis))
            + ea[2] * abs(np.dot(axes_a[2], axis))
        )
        proj_b = float(
            eb[0] * abs(np.dot(axes_b[0], axis))
            + eb[1] * abs(np.dot(axes_b[1], axis))
            + eb[2] * abs(np.dot(axes_b[2], axis))
        )
        center_dist = abs(float(np.dot(t, axis)))
        overlap = (proj_a + proj_b) - center_dist
        if overlap <= collision_tolerance:
            return False

    return True


def _resolve_optional_mesh_path(raw_obj: dict[str, Any], models_base_path: Path) -> Path | None:
    """Resolve an object's mesh file strictly under ``models_base_path`` if it exists."""
    for key in ("mesh_path", "model_path", "glb_path", "obj_path"):
        val = str(raw_obj.get(key) or "").strip()
        if not val:
            continue
        p = Path(val)
        if p.is_file():
            return p
        rel = models_base_path / p
        if rel.is_file():
            return rel

    jid = str(raw_obj.get("jid") or raw_obj.get("model_id") or "").strip()
    if jid:
        for candidate in (
            models_base_path / jid / "raw_model.obj",
            models_base_path / jid / "normalized_model.obj",
            models_base_path / f"{jid}.glb",
            models_base_path / f"{jid}.obj",
        ):
            if candidate.is_file():
                return candidate
    return None


def _evaluate_mesh_collisions(
    objects: Sequence[SceneObjectView],
    raw_by_uid: dict[str, dict[str, Any]],
    models_base_path: Path,
    *,
    collision_tolerance: float,
) -> tuple[list[tuple[str, str]], int, int]:
    """Optional trimesh-backed collision check (used ONLY when ``models_base_path`` is set)."""
    try:
        import trimesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Mesh physics mode (--models-base-path) requires 'trimesh' to be installed."
        ) from exc

    meshes: dict[str, Any] = {}
    real_mesh_count = 0
    proxy_count = 0

    for obj in objects:
        raw = raw_by_uid.get(obj.uid, {})
        mesh_file = _resolve_optional_mesh_path(raw, models_base_path)
        mesh = None
        if mesh_file is not None:
            try:
                loaded = trimesh.load(str(mesh_file), force="mesh")
                if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0:
                    bounds = loaded.bounds
                    extents = bounds[1] - bounds[0]
                    if np.all(extents > 1e-6):
                        center = 0.5 * (bounds[0] + bounds[1])
                        loaded.apply_translation(-center)
                        target_extents = np.array([obj.size_x, obj.size_y, obj.size_z], dtype=np.float64)
                        scale = target_extents / extents
                        loaded.apply_scale(scale)
                        transform = np.eye(4, dtype=np.float64)
                        transform[:3, :3] = obj.rot_matrix
                        transform[:3, 3] = [obj.center_x, obj.center_y, obj.center_z]
                        loaded.apply_transform(transform)
                        mesh = loaded
                        real_mesh_count += 1
            except Exception:
                mesh = None

        if mesh is None:
            proxy_count += 1
            extents = np.maximum(
                np.array([obj.size_x, obj.size_y, obj.size_z], dtype=np.float64) - 2.0 * collision_tolerance,
                1e-4,
            )
            box = trimesh.creation.box(extents=extents)
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = obj.rot_matrix
            transform[:3, 3] = [obj.center_x, obj.center_y, obj.center_z]
            box.apply_transform(transform)
            mesh = box

        meshes[obj.uid] = mesh

    manager = trimesh.collision.CollisionManager()
    for uid, mesh in meshes.items():
        manager.add_object(uid, mesh)

    _is_colliding, pairs = manager.in_collision_internal(return_names=True)
    sorted_pairs = sorted(tuple(sorted((str(a), str(b)))) for a, b in pairs if str(a) != str(b))
    return sorted_pairs, real_mesh_count, proxy_count


def evaluate_physics(
    scene: dict[str, Any] | None,
    *,
    y_convention: YConvention = "bottom",
    default_ceiling_height: float = DEFAULT_CEILING_HEIGHT,
    oob_tolerance: float = 0.02,
    collision_tolerance: float = 0.02,
    models_base_path: str | Path | None = None,
    already_normalized: bool = False,
) -> PhysicsResult:
    """Evaluate OOB objects and colliding object pairs using uniform 3D OBBs.

    Returns ``available=False, valid=False`` with ``None`` counts when the scene
    is missing/empty or has no valid room geometry.
    """
    mode = "mesh" if models_base_path is not None else "obb"
    if not isinstance(scene, dict) or not scene:
        return PhysicsResult(
            available=False,
            valid=False,
            collision_mode=mode,
            num_objects=0,
            num_oob_objects=None,
            num_colliding_pairs=None,
            out_of_bounds_rate=None,
            collision_rate=None,
            proxy_count=0,
            real_mesh_count=0,
            proxy_rate=None,
            error="missing_or_empty_scene",
        )

    prepared = scene if already_normalized else normalize_scene(scene, y_convention=y_convention)
    room = extract_room_context(prepared, default_ceiling_height=default_ceiling_height)
    if room is None:
        return PhysicsResult(
            available=False,
            valid=False,
            collision_mode=mode,
            num_objects=0,
            num_oob_objects=None,
            num_colliding_pairs=None,
            out_of_bounds_rate=None,
            collision_rate=None,
            proxy_count=0,
            real_mesh_count=0,
            proxy_rate=None,
            error="missing_room_geometry",
        )

    objects = [
        obj
        for obj in collect_scene_object_views(prepared, already_normalized=True)
        if obj.has_geometry
    ]
    num_objects = len(objects)
    oob_uids = [obj.uid for obj in objects if obb_is_oob(obj, room, oob_tolerance=oob_tolerance)]

    if models_base_path is not None:
        raw_by_uid = {
            str(raw["uid"]): raw
            for raw in iter_scene_objects(prepared, include_room_shell=False)
            if isinstance(raw, dict) and raw.get("uid")
        }
        colliding_pairs, real_mesh_count, proxy_count = _evaluate_mesh_collisions(
            objects,
            raw_by_uid,
            Path(models_base_path),
            collision_tolerance=collision_tolerance,
        )
    else:
        colliding_pairs = []
        for i in range(num_objects):
            for j in range(i + 1, num_objects):
                if obb_boxes_collide(objects[i], objects[j], collision_tolerance=collision_tolerance):
                    colliding_pairs.append((objects[i].uid, objects[j].uid))
        real_mesh_count = 0
        proxy_count = num_objects

    num_oob = len(oob_uids)
    num_col = len(colliding_pairs)
    denom = max(num_objects, 1)
    oob_rate = round(num_oob / denom * 100.0, 4) if num_objects > 0 else 0.0
    col_rate = round(num_col / denom * 100.0, 4) if num_objects > 0 else 0.0
    proxy_rate = round(proxy_count / num_objects, 4) if num_objects > 0 else 0.0

    return PhysicsResult(
        available=True,
        valid=True,
        collision_mode=mode,
        num_objects=num_objects,
        num_oob_objects=num_oob,
        num_colliding_pairs=num_col,
        out_of_bounds_rate=oob_rate,
        collision_rate=col_rate,
        proxy_count=proxy_count,
        real_mesh_count=real_mesh_count,
        proxy_rate=proxy_rate,
        room_source_format=room.source_format,
        ceiling_synthesized=room.ceiling_synthesized,
        oob_uids=oob_uids,
        colliding_pairs=colliding_pairs,
        error="",
    )
