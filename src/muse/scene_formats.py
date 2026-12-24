from __future__ import annotations

from copy import deepcopy
from typing import Any


def convert_flat_to_grouped(scene: dict[str, Any]) -> dict[str, Any]:
    if "groups" in scene or "objects" not in scene:
        return deepcopy(scene)

    grouped_scene: dict[str, Any] = {
        "room_type": scene.get("room_type", "unknown"),
        "room_id": scene.get("room_id", "room_001"),
    }

    if "room_envelope" in scene:
        grouped_scene["room_envelope"] = deepcopy(scene["room_envelope"])
    elif "bounds_top" in scene and "bounds_bottom" in scene:
        grouped_scene["room_envelope"] = {
            "bounds_top": deepcopy(scene["bounds_top"]),
            "bounds_bottom": deepcopy(scene["bounds_bottom"]),
        }

    grouped_scene["groups"] = [
        {
            "group_name": "main_group",
            "group_type": "functional_area",
            "description": "Main functional area containing all objects",
            "objects": deepcopy(scene["objects"]),
        }
    ]
    return grouped_scene


def convert_grouped_to_flat(scene: dict[str, Any]) -> dict[str, Any]:
    if "groups" not in scene:
        return deepcopy(scene)

    flat_scene: dict[str, Any] = {
        "room_type": scene.get("room_type", "unknown"),
        "room_id": scene.get("room_id", "room_001"),
    }

    if "room_envelope" in scene:
        flat_scene["bounds_top"] = deepcopy(scene["room_envelope"].get("bounds_top", []))
        flat_scene["bounds_bottom"] = deepcopy(scene["room_envelope"].get("bounds_bottom", []))

    objects: list[dict[str, Any]] = []
    for group in scene.get("groups", []):
        objects.extend(deepcopy(group.get("objects", [])))
    flat_scene["objects"] = objects
    return flat_scene

