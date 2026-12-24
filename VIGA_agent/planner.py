from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id

from .prompts import (
    PLANNER_SYSTEM_PROMPT,
    build_planner_messages,
    get_default_planner_examples,
)
from .schemas import DesignBrief, Feedback, WorkingMemory
from .spatial_constraints import extract_wall_segments


@dataclass(slots=True)
class PlannerConfig:
    model: str = ""
    system_prompt: str = PLANNER_SYSTEM_PROMPT
    few_shot_examples: list[dict[str, Any]] = field(
        default_factory=get_default_planner_examples
    )
    parse_retry_limit: int = 1
    completion_fn: Callable[[list[dict[str, str]], "PlannerConfig"], str] | None = None


class PlannerGuardError(ValueError):
    """Raised when the planner output violates protected_ids or forbid constraints."""


_ALLOWED_TOOL_NAMES = {
    "add_object",
    "add_object_with_relation",
    "attach_to_wall",
    "place_on_support",
    "place_under_support",
    "remove_object",
    "move_object",
    "reposition_object_by_relation",
    "rotate_object",
    "scale_object",
    "replace_object",
    "terminate",
}
_REQUIRED_ARGUMENTS = {
    "add_object": ("object_description", "position", "rotation", "size"),
    "add_object_with_relation": ("object_description", "reference_uid", "relation"),
    "attach_to_wall": (),
    "place_on_support": ("support_uid",),
    "place_under_support": ("support_uid",),
    "remove_object": (),
    "move_object": ("new_position",),
    "reposition_object_by_relation": ("uid", "reference_uid", "relation"),
    "rotate_object": ("new_rotation",),
    "scale_object": ("new_size",),
    "replace_object": ("new_object_description",),
    "terminate": ("reason",),
}
_TOOLS_REQUIRING_OBJECT_ID = {
    "remove_object": ("uid", "jid"),
    "move_object": ("uid", "jid"),
    "reposition_object_by_relation": ("uid", "jid"),
    "rotate_object": ("uid", "jid"),
    "scale_object": ("uid", "jid"),
    "replace_object": ("uid_to_replace", "jid_to_replace"),
}
_DELETE_PROTECTED_TOOLS = {
    "remove_object",
    "replace_object",
}
_TRANSFORM_PROTECTED_TOOLS = {
    "attach_to_wall",
    "move_object",
    "place_on_support",
    "place_under_support",
    "reposition_object_by_relation",
    "rotate_object",
    "scale_object",
}
_POSITION_PROTECTED_TOOLS = _TRANSFORM_PROTECTED_TOOLS - {"scale_object"}
_FORBID_PREFIX_PATTERNS = (
    r"^do not add\s+",
    r"^don't add\s+",
    r"^do not place\s+",
    r"^don't place\s+",
    r"^avoid adding\s+",
    r"^without\s+",
)
_FORBID_STOPWORDS = {
    "a",
    "an",
    "the",
    "any",
    "extra",
    "more",
    "another",
    "new",
}
_PLACEMENT_MODES = {"floor", "on_top_surface", "mount_on_wall"}
_RELATION_PREDICATES = {
    "front_of",
    "behind",
    "left_of",
    "right_of",
    "near",
}
_RELATION_DISTANCE_HINTS = {"near", "far"}


class APIPlanner:
    """API planner that emits project-compatible tool_calls."""

    def __init__(self, config: PlannerConfig | None = None):
        self.config = config or PlannerConfig()

    def build_planner_input(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        feedback: Feedback,
        current_scene: dict[str, Any],
        long_term_memory_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del feedback
        requirements_by_id = {requirement.id: requirement for requirement in design_brief.requirements}
        focus_requirement = _serialize_requirement(
            requirements_by_id.get(working_memory.current_focus_requirement_id)
        )
        pending_ids = set(working_memory.pending_requirement_ids)
        completed_ids = set(working_memory.completed_requirement_ids)
        active_issues = [issue.to_dict() for issue in working_memory.active_issues]
        current_focus_issues = [
            issue.to_dict()
            for issue in working_memory.active_issues
            if issue.requirement_id == working_memory.current_focus_requirement_id
        ]

        other_pending_primary = [
            _serialize_requirement(requirement)
            for requirement in design_brief.requirements
            if requirement.id in pending_ids
            and requirement.type in {"hard", "edit"}
            and requirement.id != working_memory.current_focus_requirement_id
        ]
        already_satisfied_requirements = [
            _serialize_requirement(requirement)
            for requirement in design_brief.requirements
            if requirement.id in completed_ids
        ]

        planner_input = {
            "original_request": design_brief.original_request,
            "room_type": design_brief.room_type,
            "turn_index": working_memory.turn_index,
            "current_focus_requirement": focus_requirement,
            "other_pending_hard_requirements": other_pending_primary,
            "already_satisfied_requirements": already_satisfied_requirements,
            "global_style_requirements": [
                requirement.text
                for requirement in design_brief.requirements
                if requirement.type == "style"
            ],
            "global_forbid_requirements": [
                requirement.text
                for requirement in design_brief.requirements
                if requirement.type == "forbid"
            ],
            "global_preserve_requirements": [
                requirement.text
                for requirement in design_brief.requirements
                if requirement.type == "preserve"
            ],
            "protected_ids": list(working_memory.protected_ids),
            "transform_protected_ids": list(working_memory.transform_protected_ids),
            "position_protected_ids": list(working_memory.position_protected_ids),
            "role_bindings": dict(working_memory.role_bindings),
            "recent_actions": [action.to_dict() for action in working_memory.recent_actions],
            "scene_summary": working_memory.scene_summary.to_dict(),
            "issues": active_issues,
            "current_focus_issues": current_focus_issues,
            "current_scene": _build_minimal_scene(current_scene),
        }
        if long_term_memory_summary:
            planner_input["long_term_memory"] = long_term_memory_summary
        return planner_input

    def build_messages(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        feedback: Feedback,
        current_scene: dict[str, Any],
        long_term_memory_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, str]]:
        planner_input = self.build_planner_input(
            design_brief=design_brief,
            working_memory=working_memory,
            feedback=feedback,
            current_scene=current_scene,
            long_term_memory_summary=long_term_memory_summary,
        )
        return build_planner_messages(
            planner_input=planner_input,
            system_prompt=self.config.system_prompt,
            few_shot_examples=self.config.few_shot_examples,
        )

    def parse_response(
        self,
        response_text: str,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
    ) -> list[dict[str, Any]]:
        tool_calls = _extract_tool_calls_payload(response_text)
        _validate_tool_calls(tool_calls)
        _guard_tool_calls(tool_calls, design_brief, working_memory)
        return tool_calls

    def plan_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        feedback: Feedback,
        current_scene: dict[str, Any],
        long_term_memory_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        deterministic_scale_tool_calls = _build_deterministic_scale_tool_calls(
            design_brief=design_brief,
            working_memory=working_memory,
            current_scene=current_scene,
        )
        if deterministic_scale_tool_calls is not None:
            return deterministic_scale_tool_calls
        if self.config.completion_fn is None:
            raise NotImplementedError(
                "No completion_fn configured. Use build_messages(...) with your API client "
                "or provide PlannerConfig.completion_fn."
            )
        messages = self.build_messages(
            design_brief=design_brief,
            working_memory=working_memory,
            feedback=feedback,
            current_scene=current_scene,
            long_term_memory_summary=long_term_memory_summary,
        )
        retries = max(int(self.config.parse_retry_limit), 0)
        last_error: Exception | None = None
        for attempt in range(retries + 1):
            response_text = self.config.completion_fn(messages, self.config)
            try:
                return self.parse_response(response_text, design_brief, working_memory)
            except (ValueError, PlannerGuardError) as exc:
                last_error = exc
                if attempt >= retries:
                    break
                messages = [
                    *messages,
                    {"role": "assistant", "content": response_text},
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool_calls were invalid: "
                            f"{exc}. "
                            "Regenerate a valid tool_calls array that strictly follows all planner rules."
                        ),
                    },
                ]
        reason = str(last_error) if last_error is not None else "planner_output_invalid"
        return [
            {
                "name": "terminate",
                "arguments": {
                    "reason": f"planner_guard_reject: {reason}",
                },
            }
        ]


def _serialize_requirement(requirement: Any) -> dict[str, Any] | None:
    if requirement is None:
        return None
    if hasattr(requirement, "to_dict"):
        return requirement.to_dict()
    payload = {
        "id": requirement.id,
        "type": requirement.type,
        "text": requirement.text,
    }
    if requirement.type in {"hard", "edit"} and requirement.priority is not None:
        payload["priority"] = requirement.priority
    return payload


def _build_minimal_scene(scene: dict[str, Any]) -> dict[str, Any]:
    scene = ensure_scene_object_uids(scene)
    return {
        "room_bounds": _extract_room_bounds(scene),
        "walls": _extract_minimal_walls(scene),
        "objects": _extract_minimal_objects(scene),
    }


def _extract_room_bounds(scene: dict[str, Any]) -> dict[str, list[Any]]:
    room_envelope = scene.get("room_envelope", {})
    bounds_bottom = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    bounds_top = room_envelope.get("bounds_top", scene.get("bounds_top", []))
    return {
        "bounds_bottom": bounds_bottom if isinstance(bounds_bottom, list) else [],
        "bounds_top": bounds_top if isinstance(bounds_top, list) else [],
    }


def _extract_minimal_objects(scene: dict[str, Any]) -> list[dict[str, Any]]:
    minimal_objects: list[dict[str, Any]] = []

    if "groups" in scene:
        for group in scene.get("groups", []):
            group_name = str(group.get("group_name") or "").strip()
            for obj in group.get("objects", []):
                item = _build_minimal_object(obj)
                if group_name:
                    item["group_name"] = group_name
                minimal_objects.append(item)
        return minimal_objects

    for obj in scene.get("objects", []):
        minimal_objects.append(_build_minimal_object(obj))
    return minimal_objects


def _build_minimal_object(obj: dict[str, Any]) -> dict[str, Any]:
    item = {
        "uid": _get_object_id(obj),
        "desc": _get_object_description(obj),
        "pos": _normalize_vector(obj.get("pos")),
        "rot": _normalize_vector(obj.get("rot")),
        "size": _normalize_vector(obj.get("size")),
    }
    placement = obj.get("placement")
    if isinstance(placement, dict):
        placement_payload: dict[str, Any] = {}
        for key in ("mode", "support_uid", "wall_id", "wall_direction"):
            value = placement.get(key)
            if isinstance(value, str) and value:
                placement_payload[key] = value
        if placement_payload:
            item["placement"] = placement_payload
    return item


def _extract_minimal_walls(scene: dict[str, Any]) -> list[dict[str, Any]]:
    room_envelope = scene.get("room_envelope", {})
    raw_bounds_bottom = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    walls = extract_wall_segments(scene, raw_bounds_bottom)
    output: list[dict[str, Any]] = []
    for wall in walls:
        output.append(
            {
                "id": wall.id,
                "direction": wall.direction,
                "segment": [
                    [round(wall.start[0], 4), round(wall.start[1], 4)],
                    [round(wall.end[0], 4), round(wall.end[1], 4)],
                ],
            }
        )
    return output


def _normalize_vector(value: Any) -> list[Any]:
    if not isinstance(value, list):
        return []
    return value


def _normalize_size_triplet(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    normalized: list[float] = []
    for item in value:
        if isinstance(item, bool):
            normalized.append(float(item))
            continue
        if isinstance(item, (int, float)):
            normalized.append(float(item))
            continue
        if isinstance(item, str):
            try:
                normalized.append(float(item.strip()))
                continue
            except ValueError:
                return None
        return None
    return normalized


def _get_object_id(obj: dict[str, Any]) -> str:
    return get_object_instance_id(obj)


def _get_object_description(obj: dict[str, Any]) -> str:
    for key in ("desc", "object_description", "name", "category"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _extract_tool_calls_payload(response_text: str) -> list[dict[str, Any]]:
    text = response_text.strip()
    if not text:
        raise ValueError("Planner response is empty.")

    match = re.search(r"<tool_calls>\s*(.*?)\s*</tool_calls>", text, re.DOTALL)
    if match:
        payload_text = match.group(1).strip()
    else:
        payload_text = text

    try:
        payload = json.loads(payload_text)
    except json.JSONDecodeError:
        fenced_match = re.search(r"```json\s*(\[.*\])\s*```", payload_text, re.DOTALL)
        if not fenced_match:
            raise ValueError("Failed to extract tool_calls JSON array from planner response.")
        payload = json.loads(fenced_match.group(1))

    if not isinstance(payload, list):
        raise ValueError("Planner tool_calls payload must be a JSON array.")
    return payload


def _build_deterministic_scale_tool_calls(
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    current_scene: dict[str, Any],
) -> list[dict[str, Any]] | None:
    focus_requirement_id = str(working_memory.current_focus_requirement_id or "").strip()
    if not focus_requirement_id:
        return None
    focus_requirement = next(
        (requirement for requirement in design_brief.requirements if requirement.id == focus_requirement_id),
        None,
    )
    if focus_requirement is None or focus_requirement.type != "edit":
        return None
    edit_constraint = getattr(focus_requirement, "edit_constraint", None)
    if edit_constraint is None or str(getattr(edit_constraint, "operation", "") or "").strip().lower() != "scale":
        return None
    target = getattr(edit_constraint, "target", None)
    if target is None:
        return None
    params = dict(getattr(edit_constraint, "params", {}) or {})
    baseline_size = _normalize_size_triplet(params.get("baseline_size"))
    target_ratio = _coerce_float(params.get("scale_ratio_target"))
    if baseline_size is None or target_ratio is None:
        return None
    current_scene = ensure_scene_object_uids(current_scene)
    target_object = _resolve_scale_target_object(current_scene, target)
    if target_object is None:
        return None
    current_size = _normalize_size_triplet(target_object.get("size"))
    if current_size is None:
        return None
    axes = _normalize_scale_axes(params.get("axes"))
    axis_index = {"x": 0, "y": 1, "z": 2}
    new_size = list(current_size)
    changed = False
    for axis in axes:
        index = axis_index[axis]
        target_size = round(baseline_size[index] * target_ratio, 6)
        if abs(new_size[index] - target_size) > 1e-4:
            changed = True
        new_size[index] = target_size
    if not changed:
        return None
    target_uid = _get_object_id(target_object)
    if not target_uid:
        return None
    return [
        {
            "name": "scale_object",
            "arguments": {
                "uid": target_uid,
                "new_size": [round(value, 6) for value in new_size],
            },
        }
    ]


def _resolve_scale_target_object(current_scene: dict[str, Any], target: Any) -> dict[str, Any] | None:
    target_uid = str(getattr(target, "uid", "") or "").strip()
    target_description = _normalize_match_text(getattr(target, "description", ""))
    target_canonical_type = _normalize_match_text(getattr(target, "canonical_type", ""))

    objects = list(_iter_scene_objects(current_scene))
    if target_uid:
        for obj in objects:
            if _get_object_id(obj) == target_uid:
                return obj

    if not target_description and not target_canonical_type:
        return None

    candidates: list[tuple[int, dict[str, Any]]] = []
    for obj in objects:
        desc = _normalize_match_text(_get_object_description(obj))
        score = 0
        if target_description and desc == target_description:
            score += 4
        elif target_description and target_description in desc:
            score += 3
        if target_canonical_type and target_canonical_type in desc:
            score += 2
        if score > 0:
            candidates.append((score, obj))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _iter_scene_objects(scene: dict[str, Any]):
    if "groups" in scene:
        for group in scene.get("groups", []):
            for obj in group.get("objects", []):
                if isinstance(obj, dict):
                    yield obj
        return
    for obj in scene.get("objects", []):
        if isinstance(obj, dict):
            yield obj


def _normalize_scale_axes(raw_value: Any) -> list[str]:
    if not isinstance(raw_value, list):
        return ["x", "y", "z"]
    axes = [str(item).strip().lower() for item in raw_value if str(item).strip().lower() in {"x", "y", "z"}]
    return axes or ["x", "y", "z"]


def _normalize_match_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower())


def _coerce_float(raw_value: Any) -> float | None:
    if isinstance(raw_value, bool):
        return float(raw_value)
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    if isinstance(raw_value, str):
        try:
            return float(raw_value.strip())
        except ValueError:
            return None
    return None


def _validate_tool_calls(tool_calls: list[dict[str, Any]]) -> None:
    if not tool_calls:
        raise ValueError("Planner tool_calls list must not be empty.")

    for index, tool_call in enumerate(tool_calls):
        if not isinstance(tool_call, dict):
            raise ValueError(f"tool_calls[{index}] must be an object.")

        tool_name = tool_call.get("name")
        if not isinstance(tool_name, str) or tool_name not in _ALLOWED_TOOL_NAMES:
            raise ValueError(f"tool_calls[{index}] has invalid tool name: {tool_name!r}")

        arguments = tool_call.get("arguments")
        if not isinstance(arguments, dict):
            raise ValueError(f"tool_calls[{index}] must contain an arguments object.")

        missing_arguments = [
            key for key in _REQUIRED_ARGUMENTS[tool_name] if key not in arguments
        ]
        if missing_arguments:
            raise ValueError(
                f"tool_calls[{index}] ({tool_name}) is missing required arguments: "
                f"{missing_arguments}"
            )

        if tool_name in _TOOLS_REQUIRING_OBJECT_ID:
            primary_key, secondary_key = _TOOLS_REQUIRING_OBJECT_ID[tool_name]
            if not arguments.get(primary_key) and not arguments.get(secondary_key):
                raise ValueError(
                    f"tool_calls[{index}] ({tool_name}) must provide "
                    f"{primary_key!r} or {secondary_key!r}."
                )

        if tool_name == "place_on_support":
            _validate_place_on_support_arguments(index, arguments)
        if tool_name == "place_under_support":
            _validate_place_under_support_arguments(index, arguments)
        if tool_name == "attach_to_wall":
            _validate_attach_to_wall_arguments(index, arguments)
        if tool_name == "add_object_with_relation":
            _validate_add_object_with_relation_arguments(index, arguments)
            _validate_relation_tool_arguments(index, tool_name, arguments)
        if tool_name == "replace_object":
            _validate_replace_object_arguments(index, arguments)
        if tool_name == "reposition_object_by_relation":
            _validate_relation_tool_arguments(index, tool_name, arguments)
        if tool_name in {"add_object", "move_object"}:
            _validate_placement_arguments(index, tool_name, arguments)


def _validate_add_object_with_relation_arguments(index: int, arguments: dict[str, Any]) -> None:
    if arguments.get("uid") or arguments.get("jid"):
        raise ValueError(
            f"tool_calls[{index}] (add_object_with_relation) is for new objects only "
            "and must not provide 'uid' or 'jid'."
        )
    if "size_hint" not in arguments and "size" not in arguments:
        raise ValueError(
            f"tool_calls[{index}] (add_object_with_relation) must provide 'size_hint' "
            "or 'size'."
        )


def _validate_replace_object_arguments(index: int, arguments: dict[str, Any]) -> None:
    if "size_hint" not in arguments and "size" not in arguments:
        raise ValueError(
            f"tool_calls[{index}] (replace_object) must provide 'size_hint' or 'size' "
            "for the replacement object."
        )


def _validate_target_mode_arguments(
    index: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[bool, bool]:
    has_existing_target = bool(arguments.get("uid") or arguments.get("jid"))
    has_new_target = bool(arguments.get("object_description"))
    if has_existing_target == has_new_target:
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) must provide exactly one target mode: "
            "'uid' for an existing object or 'object_description' for a new object."
        )
    if has_new_target and "size_hint" not in arguments and "size" not in arguments:
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) must provide 'size_hint' or 'size' "
            "when adding a new object."
        )
    return has_existing_target, has_new_target


def _validate_place_on_support_arguments(index: int, arguments: dict[str, Any]) -> None:
    _validate_target_mode_arguments(index, "place_on_support", arguments)


def _validate_place_under_support_arguments(index: int, arguments: dict[str, Any]) -> None:
    _validate_target_mode_arguments(index, "place_under_support", arguments)


def _validate_attach_to_wall_arguments(index: int, arguments: dict[str, Any]) -> None:
    _validate_target_mode_arguments(index, "attach_to_wall", arguments)
    wall_id = arguments.get("wall_id")
    wall_direction = arguments.get("wall_direction")
    if not (
        (isinstance(wall_id, str) and wall_id)
        or (isinstance(wall_direction, str) and wall_direction)
    ):
        raise ValueError(
            f"tool_calls[{index}] (attach_to_wall) must provide 'wall_id' or 'wall_direction'."
        )


def _validate_relation_tool_arguments(
    index: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    relation = arguments.get("relation")
    if not isinstance(relation, str) or relation not in _RELATION_PREDICATES:
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) has invalid relation: {relation!r}"
        )
    if "region_hint" in arguments:
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) must not provide 'region_hint'. "
            "Relation tools now use semantic distance_band values instead."
        )
    distance_band = arguments.get("distance_band")
    if distance_band is not None:
        if not isinstance(distance_band, str):
            raise ValueError(
                f"tool_calls[{index}] ({tool_name}) has invalid distance_band: {distance_band!r}. "
                "Use the semantic string 'near' or 'far'."
            )
        normalized_distance_band = distance_band.strip().lower()
        if normalized_distance_band not in _RELATION_DISTANCE_HINTS:
            raise ValueError(
                f"tool_calls[{index}] ({tool_name}) has invalid distance_band: {distance_band!r}. "
                "Use the semantic string 'near' or 'far'."
            )
        if relation == "near" and normalized_distance_band != "near":
            raise ValueError(
                f"tool_calls[{index}] ({tool_name}) cannot use distance_band='far' when relation='near'."
            )
        arguments["distance_band"] = normalized_distance_band
    if tool_name != "reposition_object_by_relation":
        return
    reference_uid = arguments.get("reference_uid")
    if not isinstance(reference_uid, str) or not reference_uid.strip():
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) must provide a non-empty reference_uid."
        )
    if reference_uid.strip().lower().startswith("wall_"):
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) must not use wall ids as reference_uid: {reference_uid!r}. "
            "Use attach_to_wall with wall_id or wall_direction for wall-related edits."
        )


def _validate_placement_arguments(
    index: int,
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    placement_mode = arguments.get("placement_mode")
    support_uid = arguments.get("support_uid")
    wall_id = arguments.get("wall_id")
    wall_direction = arguments.get("wall_direction")

    uses_placement_fields = any(
        isinstance(value, str) and value
        for value in (support_uid, wall_id, wall_direction)
    )
    if not placement_mode and not uses_placement_fields:
        return
    if not isinstance(placement_mode, str) or placement_mode not in _PLACEMENT_MODES:
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) has invalid placement_mode: {placement_mode!r}"
        )

    if placement_mode == "floor":
        return
    if placement_mode == "on_top_surface":
        if not isinstance(support_uid, str) or not support_uid:
            raise ValueError(
                f"tool_calls[{index}] ({tool_name}) with placement_mode='on_top_surface' "
                "must provide 'support_uid'."
            )
        return
    if not (
        (isinstance(wall_id, str) and wall_id)
        or (isinstance(wall_direction, str) and wall_direction)
    ):
        raise ValueError(
            f"tool_calls[{index}] ({tool_name}) with placement_mode='mount_on_wall' "
            "must provide 'wall_id' or 'wall_direction'."
        )


def _guard_tool_calls(
    tool_calls: list[dict[str, Any]],
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
) -> None:
    protected_ids = set(working_memory.protected_ids)
    transform_protected_ids = set(working_memory.transform_protected_ids)
    position_protected_ids = set(working_memory.position_protected_ids)
    forbid_keywords = _build_forbid_keywords(design_brief)

    for index, tool_call in enumerate(tool_calls):
        tool_name = str(tool_call.get("name") or "")
        arguments = tool_call.get("arguments", {})

        if tool_name in _DELETE_PROTECTED_TOOLS:
            target_id = _extract_target_object_id(tool_name, arguments)
            if target_id and target_id in protected_ids:
                raise PlannerGuardError(
                    f"tool_calls[{index}] tries to remove or replace protected object {target_id!r}."
                )

        if tool_name in _TRANSFORM_PROTECTED_TOOLS:
            target_id = _extract_target_object_id(tool_name, arguments)
            if target_id and target_id in transform_protected_ids:
                raise PlannerGuardError(
                    f"tool_calls[{index}] tries to transform protected object {target_id!r}."
                )

        if tool_name in _POSITION_PROTECTED_TOOLS:
            target_id = _extract_target_object_id(tool_name, arguments)
            if target_id and target_id in position_protected_ids:
                raise PlannerGuardError(
                    f"tool_calls[{index}] tries to move or rotate position-protected object {target_id!r}."
                )

        if tool_name in {
            "add_object",
            "add_object_with_relation",
            "place_on_support",
            "place_under_support",
            "attach_to_wall",
        }:
            description = str(arguments.get("object_description") or "")
            matched = _match_forbid_keyword(description, forbid_keywords)
            if matched:
                raise PlannerGuardError(
                    f"tool_calls[{index}] tries to add a forbidden object matching {matched!r}."
                )

        if tool_name == "replace_object":
            description = str(arguments.get("new_object_description") or "")
            matched = _match_forbid_keyword(description, forbid_keywords)
            if matched:
                raise PlannerGuardError(
                    f"tool_calls[{index}] tries to replace with a forbidden object matching {matched!r}."
                )


def _extract_target_object_id(tool_name: str, arguments: dict[str, Any]) -> str:
    if tool_name == "replace_object":
        return str(arguments.get("uid_to_replace") or arguments.get("jid_to_replace") or "")
    return str(arguments.get("uid") or arguments.get("jid") or "")


def _build_forbid_keywords(design_brief: DesignBrief) -> list[str]:
    keywords: list[str] = []
    seen: set[str] = set()

    for requirement in design_brief.requirements:
        if requirement.type != "forbid":
            continue
        for keyword in _extract_forbid_keywords_from_text(requirement.text):
            if keyword in seen:
                continue
            seen.add(keyword)
            keywords.append(keyword)
    return keywords


def _extract_forbid_keywords_from_text(text: str) -> list[str]:
    normalized = re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()
    if not normalized:
        return []

    candidate = normalized
    for pattern in _FORBID_PREFIX_PATTERNS:
        candidate = re.sub(pattern, "", candidate).strip()
    candidate = re.split(r"\b(if|when|once|because|that)\b", candidate)[0].strip()

    phrases: list[str] = []
    for part in re.split(r"\bor\b|\band\b|,", candidate):
        tokens = [
            token
            for token in part.strip().split()
            if token and token not in _FORBID_STOPWORDS
        ]
        if tokens:
            phrases.append(" ".join(tokens))
    return phrases or ([candidate] if candidate else [])


def _match_forbid_keyword(description: str, forbid_keywords: list[str]) -> str | None:
    normalized_description = re.sub(r"[^a-z0-9\s]", " ", description.lower()).strip()
    for keyword in forbid_keywords:
        if keyword and keyword in normalized_description:
            return keyword
    return None
