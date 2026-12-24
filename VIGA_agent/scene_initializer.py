from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from utils.scene_ids import ensure_scene_object_uids

from .prompts import (
    EMPTY_SCENE_INITIALIZER_SYSTEM_PROMPT,
    SCENE_INITIALIZER_SYSTEM_PROMPT,
    build_scene_initializer_messages,
)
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
    "gym": "gym",
    "entertainmentroom": "entertainmentroom",
    "entertainment room": "entertainmentroom",
}


@dataclass(slots=True)
class SceneInitializerConfig:
    model: str = ""
    system_prompt: str = SCENE_INITIALIZER_SYSTEM_PROMPT
    completion_fn: Callable[[list[dict[str, str]], "SceneInitializerConfig"], str] | None = None
    temperature: float = 0.7
    max_completion_tokens: int = 4000
    scene_mode: str = "furnished"


class APISceneInitializer:
    """Generate an initial furnished scene from a user request with an API model."""

    def __init__(self, config: SceneInitializerConfig | None = None):
        self.config = config or SceneInitializerConfig()

    def build_messages(
        self,
        user_request: str,
        design_brief: DesignBrief | None = None,
    ) -> list[dict[str, str]]:
        return build_scene_initializer_messages(
            user_request=user_request,
            design_brief=design_brief.to_dict() if design_brief is not None else None,
            system_prompt=self.config.system_prompt,
            scene_mode=self.config.scene_mode,
        )

    def parse_response(
        self,
        response_text: str,
        user_request: str,
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        payload = _extract_scene_payload(response_text)
        return _normalize_scene_payload(
            payload=payload,
            user_request=user_request,
            design_brief=design_brief,
            scene_mode=self.config.scene_mode,
        )

    def generate_initial_scene(
        self,
        user_request: str,
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        if self.config.completion_fn is None:
            raise NotImplementedError(
                "No completion_fn configured. Use build_messages(...) with your API client "
                "or provide SceneInitializerConfig.completion_fn."
            )
        messages = self.build_messages(user_request=user_request, design_brief=design_brief)
        response_text = self.config.completion_fn(messages, self.config)
        return self.parse_response(
            response_text=response_text,
            user_request=user_request,
            design_brief=design_brief,
        )


def _extract_scene_payload(response_text: str) -> dict[str, Any]:
    text = response_text.strip()
    if not text:
        raise ValueError("Scene initializer response is empty.")

    tagged_match = re.search(
        r"<create_scene>\s*```json\s*(\{.*?\})\s*```\s*</create_scene>",
        text,
        re.DOTALL,
    )
    if tagged_match:
        return json.loads(tagged_match.group(1))

    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced_match:
        return json.loads(fenced_match.group(1))

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        if brace_match:
            return json.loads(brace_match.group(1))
        raise ValueError("Failed to extract JSON object from scene initializer response.") from None


def _normalize_scene_payload(
    payload: dict[str, Any],
    user_request: str,
    design_brief: DesignBrief | None,
    scene_mode: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Scene initializer payload must be a JSON object.")

    bounds_top, bounds_bottom = _extract_bounds(payload)
    if len(bounds_top) < 4 or len(bounds_bottom) < 4:
        raise ValueError("Scene initializer payload is missing valid bounds_top/bounds_bottom.")

    objects = _normalize_objects(payload.get("objects"), payload.get("groups"))
    if scene_mode != "empty" and not objects:
        raise ValueError("Scene initializer payload must contain at least one object.")
    if scene_mode == "empty":
        objects = []

    room_type = _normalize_room_type(
        payload.get("room_type"),
        design_brief.room_type if design_brief is not None else "",
        user_request,
    )
    room_id = str(payload.get("room_id") or f"{room_type or 'room'}-generated").strip()

    scene = {
        "room_type": room_type,
        "room_id": room_id,
        "room_envelope": {
            "bounds_top": bounds_top,
            "bounds_bottom": bounds_bottom,
        },
        "objects": objects,
    }
    return ensure_scene_object_uids(scene)


def _extract_bounds(payload: dict[str, Any]) -> tuple[list[list[float]], list[list[float]]]:
    room_envelope = payload.get("room_envelope", {})
    raw_top = room_envelope.get("bounds_top", payload.get("bounds_top"))
    raw_bottom = room_envelope.get("bounds_bottom", payload.get("bounds_bottom"))
    return _normalize_points(raw_top), _normalize_points(raw_bottom)


def _normalize_points(raw_points: Any) -> list[list[float]]:
    if not isinstance(raw_points, list):
        return []
    normalized: list[list[float]] = []
    for point in raw_points:
        if not isinstance(point, list) or len(point) < 3:
            continue
        try:
            normalized.append([float(point[0]), float(point[1]), float(point[2])])
        except (TypeError, ValueError):
            continue
    return normalized


def _normalize_objects(raw_objects: Any, raw_groups: Any) -> list[dict[str, Any]]:
    objects_source = raw_objects
    if not isinstance(objects_source, list) and isinstance(raw_groups, list):
        objects_source = [
            obj
            for group in raw_groups
            if isinstance(group, dict)
            for obj in group.get("objects", [])
        ]

    if not isinstance(objects_source, list):
        return []

    normalized: list[dict[str, Any]] = []
    for obj in objects_source:
        if not isinstance(obj, dict):
            continue
        desc = str(obj.get("desc") or obj.get("object_description") or "").strip()
        pos = _normalize_vector(obj.get("pos") or obj.get("position"), expected_len=3)
        size = _normalize_vector(obj.get("size"), expected_len=3)
        rot = _normalize_vector(obj.get("rot") or obj.get("rotation"), expected_len=4)
        if not desc or len(pos) != 3 or len(size) != 3 or len(rot) != 4:
            continue

        normalized_obj = {
            "desc": desc,
            "size": size,
            "pos": pos,
            "rot": rot,
        }
        for key in ("uid", "jid", "asset_source", "retrieved_size"):
            value = obj.get(key)
            if value not in (None, ""):
                normalized_obj[key] = value
        normalized.append(normalized_obj)
    return normalized


def _normalize_vector(raw_value: Any, expected_len: int) -> list[float]:
    if not isinstance(raw_value, list) or len(raw_value) < expected_len:
        return []
    output: list[float] = []
    for idx in range(expected_len):
        try:
            output.append(float(raw_value[idx]))
        except (TypeError, ValueError):
            return []
    return output


def _normalize_room_type(raw_room_type: Any, brief_room_type: str, user_request: str) -> str:
    for candidate in (raw_room_type, brief_room_type):
        normalized = str(candidate or "").strip().lower()
        if normalized in _ROOM_TYPE_ALIASES:
            return _ROOM_TYPE_ALIASES[normalized]

    lowered_request = user_request.lower()
    for alias, normalized in _ROOM_TYPE_ALIASES.items():
        if alias in lowered_request:
            return normalized
    return "unknown"


def build_scene_initializer_config(
    model: str,
    completion_fn: Callable[[list[dict[str, str]], SceneInitializerConfig], str],
    scene_mode: str,
) -> SceneInitializerConfig:
    normalized_mode = scene_mode.strip().lower()
    if normalized_mode not in {"furnished", "empty"}:
        raise ValueError(f"Unsupported scene initializer mode: {scene_mode}")
    if normalized_mode == "empty":
        return SceneInitializerConfig(
            model=model,
            system_prompt=EMPTY_SCENE_INITIALIZER_SYSTEM_PROMPT,
            completion_fn=completion_fn,
            temperature=0.7,
            max_completion_tokens=2000,
            scene_mode="empty",
        )
    return SceneInitializerConfig(
        model=model,
        system_prompt=SCENE_INITIALIZER_SYSTEM_PROMPT,
        completion_fn=completion_fn,
        temperature=0.7,
        max_completion_tokens=4000,
        scene_mode="furnished",
    )
