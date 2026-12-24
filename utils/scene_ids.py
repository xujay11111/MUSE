from __future__ import annotations

from typing import Any, Iterator


_UID_PREFIX = "object-"


def iter_scene_objects(scene: dict[str, Any]) -> Iterator[dict[str, Any]]:
    if "groups" in scene:
        for group in scene.get("groups", []):
            if not isinstance(group, dict):
                continue
            for obj in group.get("objects", []):
                if isinstance(obj, dict):
                    yield obj
        return

    for obj in scene.get("objects", []):
        if isinstance(obj, dict):
            yield obj


def get_object_uid(obj: dict[str, Any]) -> str:
    value = obj.get("uid")
    return value if isinstance(value, str) and value else ""


def get_object_instance_id(obj: dict[str, Any]) -> str:
    uid = get_object_uid(obj)
    if uid:
        return uid

    legacy_id = obj.get("id")
    if isinstance(legacy_id, str) and legacy_id:
        return legacy_id

    asset_id = obj.get("jid")
    return asset_id if isinstance(asset_id, str) and asset_id else ""


def allocate_scene_object_uid(scene: dict[str, Any]) -> str:
    used_uids = {
        uid
        for obj in iter_scene_objects(scene)
        for uid in [get_object_uid(obj)]
        if uid
    }
    next_index = 1
    while f"{_UID_PREFIX}{next_index}" in used_uids:
        next_index += 1
    return f"{_UID_PREFIX}{next_index}"


def ensure_scene_object_uids(scene: dict[str, Any]) -> dict[str, Any]:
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

    for obj in iter_scene_objects(scene):
        uid = get_object_uid(obj)
        if not uid:
            legacy_id = obj.get("id")
            if isinstance(legacy_id, str) and legacy_id and legacy_id not in seen_uids:
                uid = legacy_id
            else:
                uid = allocate_unused_uid()
            obj["uid"] = uid
        elif uid in seen_uids:
            obj["uid"] = allocate_unused_uid()
        else:
            seen_uids.add(uid)

    return scene
