from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
from typing import Any

from .schemas import DesignBrief


_ROOM_TYPE_ALIASES = {
    "bedroom": "bedroom",
    "livingroom": "livingroom",
    "living room": "livingroom",
    "diningroom": "diningroom",
    "dining room": "diningroom",
    "studyroom": "studyroom",
    "study room": "studyroom",
    "office": "office",
    "kitchen": "kitchen",
    "bathroom": "bathroom",
}

def _default_holodeck_materials_dir() -> str:
    explicit = os.environ.get("MUSE_HOLODECK_MATERIALS_DIR", "").strip()
    if explicit:
        return explicit
    dataset_root = os.environ.get("HOLODECK_DATASET_ROOT", "").strip()
    if dataset_root:
        return str(Path(dataset_root) / "materials")
    return ""

_HOLODECK_SURFACE_PRESETS = {
    "default": [
        {
            "id": "holodeck_neutral_01",
            "floor": {"name": "GreyFloor", "texture_scale": 2.8},
            "wall": {"name": "EggshellDrywall", "texture_scale": 3.8},
        },
        {
            "id": "holodeck_warm_01",
            "floor": {"name": "MediumWoodSmooth", "texture_scale": 2.6},
            "wall": {"name": "DrywallBeige", "texture_scale": 3.6},
        },
    ],
    "bedroom": [
        {
            "id": "bedroom_soft_warm_01",
            "floor": {"name": "BedroomFloor1", "texture_scale": 2.2},
            "wall": {"name": "CreameDrywall", "texture_scale": 3.5},
        },
        {
            "id": "bedroom_light_modern_01",
            "floor": {"name": "GreyFloor 1", "texture_scale": 2.6},
            "wall": {"name": "DrywallEggshell", "texture_scale": 3.8},
        },
        {
            "id": "bedroom_dark_wood_01",
            "floor": {"name": "DarkWoodSmooth", "texture_scale": 2.1},
            "wall": {"name": "EggshellDrywall", "texture_scale": 3.8},
        },
    ],
    "livingroom": [
        {
            "id": "livingroom_warm_modern_01",
            "floor": {"name": "DarkWoodPlanks", "texture_scale": 2.0},
            "wall": {"name": "DrywallEggshell", "texture_scale": 3.8},
        },
        {
            "id": "livingroom_scandinavian_01",
            "floor": {"name": "GreyFloor", "texture_scale": 2.8},
            "wall": {"name": "EggshellDrywall", "texture_scale": 3.9},
        },
        {
            "id": "livingroom_earthy_01",
            "floor": {"name": "OrangeWood", "texture_scale": 2.2},
            "wall": {"name": "DrywallBeige", "texture_scale": 3.6},
        },
    ],
    "diningroom": [
        {
            "id": "diningroom_classic_01",
            "floor": {"name": "DarkWoodFloors", "texture_scale": 2.0},
            "wall": {"name": "DrywallEggshell", "texture_scale": 3.8},
        },
        {
            "id": "diningroom_light_01",
            "floor": {"name": "GreyFloor 2", "texture_scale": 2.7},
            "wall": {"name": "EggshellDrywall 1", "texture_scale": 3.9},
        },
    ],
    "studyroom": [
        {
            "id": "studyroom_warm_01",
            "floor": {"name": "DarkWoodPlanks", "texture_scale": 2.0},
            "wall": {"name": "DrywallEggshell", "texture_scale": 3.7},
        },
        {
            "id": "studyroom_gallery_01",
            "floor": {"name": "GreyFloor 3", "texture_scale": 2.8},
            "wall": {"name": "EggshellDrywall 2", "texture_scale": 3.9},
        },
        {
            "id": "studyroom_rich_wood_01",
            "floor": {"name": "DarkWoodFloors", "texture_scale": 2.1},
            "wall": {"name": "DrywallBeige", "texture_scale": 3.6},
        },
    ],
    "office": [
        {
            "id": "office_clean_01",
            "floor": {"name": "GreyFloor", "texture_scale": 2.8},
            "wall": {"name": "DrywallEggshell", "texture_scale": 3.9},
        },
        {
            "id": "office_warm_01",
            "floor": {"name": "MediumWoodSmooth", "texture_scale": 2.4},
            "wall": {"name": "EggshellDrywall 3", "texture_scale": 3.8},
        },
    ],
    "kitchen": [
        {
            "id": "kitchen_stone_01",
            "floor": {"name": "ConcreteFloorSmooth", "texture_scale": 3.2},
            "wall": {"name": "Drywall4Tiled", "texture_scale": 4.2},
        },
        {
            "id": "kitchen_tile_01",
            "floor": {"name": "HexTiles", "texture_scale": 3.0},
            "wall": {"name": "DrywallEggshellTiled", "texture_scale": 4.3},
        },
    ],
    "bathroom": [
        {
            "id": "bathroom_tile_01",
            "floor": {"name": "bathroomTilesGrey", "texture_scale": 3.0},
            "wall": {"name": "CeramicTiles1", "texture_scale": 4.0},
        },
        {
            "id": "bathroom_stone_01",
            "floor": {"name": "bathroomTilesTan", "texture_scale": 3.1},
            "wall": {"name": "CeramicTiles3", "texture_scale": 4.1},
        },
    ],
}


@dataclass(slots=True)
class SurfaceAgentConfig:
    floor_thickness: float = 0.12
    wall_thickness: float = 0.08
    default_wall_height: float = 2.6
    holodeck_materials_dir: str = field(default_factory=_default_holodeck_materials_dir)
    preset_id: str = ""


class APISurfaceAgent:
    """Generate explicit floor and wall surface metadata from the room envelope."""

    def __init__(self, config: SurfaceAgentConfig | None = None):
        self.config = config or SurfaceAgentConfig()

    def enrich_scene(
        self,
        scene: dict[str, Any],
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        return ensure_room_surfaces(scene, design_brief=design_brief, config=self.config)


def ensure_room_surfaces(
    scene: dict[str, Any],
    design_brief: DesignBrief | None = None,
    config: SurfaceAgentConfig | None = None,
) -> dict[str, Any]:
    cfg = config or SurfaceAgentConfig()
    enriched = deepcopy(scene)

    bounds_bottom, bounds_top = _extract_room_bounds(enriched, cfg.default_wall_height)
    if len(bounds_bottom) < 3 or len(bounds_top) < 3:
        return enriched

    room_type = _normalize_room_type(
        enriched.get("room_type"),
        design_brief.room_type if design_brief is not None else "",
    )
    preset = _select_surface_preset(enriched, room_type, cfg)
    materials_root = Path(cfg.holodeck_materials_dir) if cfg.holodeck_materials_dir else None

    existing_floor = enriched.get("floor", {})
    floor_material = _merge_material_spec(preset["floor"], existing_floor.get("material"))
    floor_material = _decorate_material_spec(floor_material, "floor", materials_root)
    enriched["floor"] = {
        "id": "floor",
        "polygon": deepcopy(bounds_bottom),
        "thickness": float(existing_floor.get("thickness", cfg.floor_thickness)),
        "material": floor_material,
    }

    floor_y = min(point[1] for point in bounds_bottom)
    wall_height = max(point[1] for point in bounds_top) - floor_y
    existing_walls = enriched.get("walls", [])
    walls: list[dict[str, Any]] = []
    for index in range(len(bounds_bottom)):
        start = bounds_bottom[index]
        end = bounds_bottom[(index + 1) % len(bounds_bottom)]
        existing_wall = (
            existing_walls[index]
            if index < len(existing_walls) and isinstance(existing_walls[index], dict)
            else {}
        )
        wall_material = _merge_material_spec(preset["wall"], existing_wall.get("material"))
        wall_material = _decorate_material_spec(wall_material, "wall", materials_root)
        outward_normal = _edge_outward_normal(bounds_bottom, index)
        walls.append(
            {
                "id": str(existing_wall.get("id") or f"wall_{index}"),
                "direction": _normal_to_cardinal(outward_normal),
                "segment": [
                    [float(start[0]), float(start[2])],
                    [float(end[0]), float(end[2])],
                ],
                "polygon": [
                    [float(start[0]), float(floor_y), float(start[2])],
                    [float(start[0]), float(floor_y + wall_height), float(start[2])],
                    [float(end[0]), float(floor_y + wall_height), float(end[2])],
                    [float(end[0]), float(floor_y), float(end[2])],
                ],
                "width": math.hypot(float(end[0]) - float(start[0]), float(end[2]) - float(start[2])),
                "height": float(wall_height),
                "thickness": float(existing_wall.get("thickness", cfg.wall_thickness)),
                "outward_normal": [float(outward_normal[0]), float(outward_normal[1])],
                "material": wall_material,
            }
        )
    enriched["walls"] = walls
    enriched["room_surfaces"] = {
        "generated_by": "api_surface_agent",
        "material_source": "holodeck_presets",
        "room_type": room_type or "unknown",
        "preset_id": preset["id"],
        "floor_material": floor_material.get("name", ""),
        "wall_material": preset["wall"].get("name", ""),
        "wall_count": len(walls),
    }
    return enriched


def _select_surface_preset(
    scene: dict[str, Any],
    room_type: str,
    config: SurfaceAgentConfig,
) -> dict[str, Any]:
    presets = _HOLODECK_SURFACE_PRESETS.get(room_type) or _HOLODECK_SURFACE_PRESETS["default"]
    requested_preset_id = (
        str(scene.get("surface_preset_id") or scene.get("room_surfaces", {}).get("preset_id") or config.preset_id).strip()
    )
    if requested_preset_id:
        for preset in presets + _HOLODECK_SURFACE_PRESETS["default"]:
            if preset["id"] == requested_preset_id:
                return deepcopy(preset)

    room_key = str(scene.get("room_id") or scene.get("room_type") or room_type or "default")
    digest = hashlib.md5(room_key.encode("utf-8")).hexdigest()
    preset_index = int(digest[:8], 16) % len(presets)
    return deepcopy(presets[preset_index])


def _decorate_material_spec(
    material_spec: dict[str, Any],
    surface_kind: str,
    materials_root: Path | None,
) -> dict[str, Any]:
    material = deepcopy(material_spec)
    material_name = str(material.get("name") or "").strip()
    image_path = _resolve_holodeck_material_image_path(material_name, materials_root)
    material["source"] = str(material.get("source") or "holodeck")
    material["surface_kind"] = surface_kind
    material["texture"] = str(material.get("texture") or "image")
    if image_path is not None:
        material["texture_path"] = str(image_path)
        material["preview_image_path"] = str(image_path)
    return material


def _resolve_holodeck_material_image_path(material_name: str, materials_root: Path | None) -> Path | None:
    if not material_name or materials_root is None:
        return None
    candidates = [
        materials_root / "images" / f"{material_name}.png",
        materials_root / "images" / f"{material_name}.jpg",
        materials_root / "images" / f"{material_name}.jpeg",
    ]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _extract_room_bounds(
    scene: dict[str, Any],
    default_wall_height: float,
) -> tuple[list[list[float]], list[list[float]]]:
    room_envelope = scene.get("room_envelope", {})
    raw_bottom = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    raw_top = room_envelope.get("bounds_top", scene.get("bounds_top", []))

    bounds_bottom = _normalize_points(raw_bottom)
    bounds_top = _normalize_points(raw_top)
    if bounds_bottom and not bounds_top:
        bounds_top = [
            [point[0], point[1] + default_wall_height, point[2]]
            for point in bounds_bottom
        ]
    if bounds_top and not bounds_bottom:
        ceiling_y = min(point[1] for point in bounds_top)
        bounds_bottom = [
            [point[0], point[1] - ceiling_y, point[2]]
            for point in bounds_top
        ]
    return bounds_bottom, bounds_top


def _normalize_points(raw_points: Any) -> list[list[float]]:
    if not isinstance(raw_points, list):
        return []
    points: list[list[float]] = []
    for point in raw_points:
        if not isinstance(point, list) or len(point) < 3:
            continue
        try:
            points.append([float(point[0]), float(point[1]), float(point[2])])
        except (TypeError, ValueError):
            continue
    return points


def _merge_material_spec(default_spec: dict[str, Any], override_spec: Any) -> dict[str, Any]:
    material = deepcopy(default_spec)
    if not isinstance(override_spec, dict):
        return material
    for key, value in override_spec.items():
        if value not in (None, ""):
            material[key] = deepcopy(value)
    return material


def _normalize_room_type(raw_room_type: Any, brief_room_type: str) -> str:
    for candidate in (raw_room_type, brief_room_type):
        normalized = str(candidate or "").strip().lower()
        if normalized in _ROOM_TYPE_ALIASES:
            return _ROOM_TYPE_ALIASES[normalized]
    return str(raw_room_type or brief_room_type or "unknown").strip().lower() or "unknown"


def _polygon_signed_area(points: list[list[float]]) -> float:
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += float(point[0]) * float(next_point[2]) - float(next_point[0]) * float(point[2])
    return area / 2.0


def _edge_outward_normal(points: list[list[float]], index: int) -> tuple[float, float]:
    start = points[index]
    end = points[(index + 1) % len(points)]
    edge_x = float(end[0]) - float(start[0])
    edge_z = float(end[2]) - float(start[2])
    length = math.hypot(edge_x, edge_z)
    if length <= 1e-6:
        return (0.0, -1.0)
    if _polygon_signed_area(points) >= 0.0:
        normal_x, normal_z = edge_z / length, -edge_x / length
    else:
        normal_x, normal_z = -edge_z / length, edge_x / length
    return (normal_x, normal_z)


def _normal_to_cardinal(normal: tuple[float, float]) -> str:
    normal_x, normal_z = normal
    if abs(normal_x) >= abs(normal_z):
        return "east" if normal_x >= 0.0 else "west"
    return "north" if normal_z >= 0.0 else "south"
