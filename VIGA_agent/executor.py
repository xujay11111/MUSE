from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import os
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union
import trimesh

from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id, iter_scene_objects
from utils.scene_editor import apply_tool_calls as apply_scene_tool_calls

from .asset_selector import APIAssetSelector, AssetSelectorConfig
from .hard_requirement_verifier import HardRequirementVerifierConfig
from .physics import (
    PhysicsMeshCache,
    _build_transformed_mesh,
    _resolve_model_path_uncached,
)
from .schemas import (
    AssetSelectionResult,
    AssetSource,
    BlockedToolCall,
    DesignBrief,
    ExecutionResult,
    ExecutorRunResult,
    ToolDegradation,
    UnresolvedAsset,
    WorkingMemory,
)
from .spatial_constraints import build_footprint, build_room_context, extract_yaw
from .surface_agent import ensure_room_surfaces


_DELETE_PROTECTED_TOOLS = {
    "remove_object",
    "replace_object",
}
_TRANSFORM_PROTECTED_TOOLS = {
    "move_object",
    "rotate_object",
    "scale_object",
}
_POSITION_PROTECTED_TOOLS = _TRANSFORM_PROTECTED_TOOLS - {"scale_object"}
_EDIT_TOOL_NAMES = {
    "add_object",
    "remove_object",
    "move_object",
    "rotate_object",
    "scale_object",
    "replace_object",
}
_ID_TOOL_NAMES = {
    "remove_object",
    "move_object",
    "rotate_object",
    "scale_object",
    "replace_object",
}
_FORBID_PREFIX_PATTERNS = (
    "do not add ",
    "don't add ",
    "do not place ",
    "don't place ",
    "avoid adding ",
    "without ",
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
_PLACEHOLDER_IDS = {"", "<NEED_RETRIEVAL>", "<NEED_RETRIVEAL>"}
_PLACEMENT_MODES = {"floor", "on_top_surface", "mount_on_wall"}
_SUPPORT_SURFACE_MARGIN = 0.03
_SUPPORT_SURFACE_MIN_STEP = 0.04
_SUPPORT_SURFACE_MAX_GRID_POINTS = 9
_SUPPORT_ADJACENT_GAPS = (0.04, 0.08, 0.14, 0.22)
_HIGH_LEVEL_TOOL_NAMES = {
    "add_object_with_relation",
    "attach_to_wall",
    "place_on_support",
    "place_under_support",
    "reposition_object_by_relation",
}
_RELATION_PREDICATES = {"front_of", "behind", "left_of", "right_of", "near"}
_RELATION_DISTANCE_HINTS = {"near", "far"}
_REGION_HINTS = {"center", "left", "right", "front", "back", "front_half", "back_half"}
_RELATION_DIRECTIONAL_TOLERANCE = 0.05
_RELATION_RELAXED_DIRECTIONAL_DEVIATION = 0.25
_OPEN_UNDER_SUPPORT_KEYWORDS = (
    "bench",
    "console",
    "desk",
    "rack",
    "rail",
    "stool",
    "table",
)
_EXECUTOR_SUPPORT_MESH_CACHE = PhysicsMeshCache()
_RELATION_DISTANCE_CONFIG = HardRequirementVerifierConfig()
_RELATION_NEAR_RATIO = _RELATION_DISTANCE_CONFIG.near_ratio
_RELATION_FAR_RATIO = _RELATION_DISTANCE_CONFIG.far_ratio


@dataclass(slots=True)
class ExecutorConfig:
    asset_source: AssetSource = "3d-future"
    asset_selector: APIAssetSelector | None = None


class APIExecutor:
    """Execute tool calls with code-level guards, then resolve assets."""

    def __init__(self, config: ExecutorConfig | None = None):
        self.config = config or ExecutorConfig()
        if self.config.asset_selector is None:
            self.config.asset_selector = APIAssetSelector(
                AssetSelectorConfig(asset_source=self.config.asset_source)
            )

    def execute_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        tool_calls: list[dict[str, Any]],
    ) -> ExecutorRunResult:
        current_scene = ensure_scene_object_uids(ensure_room_surfaces(deepcopy(current_scene)))
        normalized_tool_calls = [
            _normalize_tool_call(tool_call, current_scene) for tool_call in tool_calls
        ]
        terminate_requested = any(
            tool_call.get("name") == "terminate" for tool_call in normalized_tool_calls
        )
        lowered_tool_calls, lowering_blocked, degradation_events = _lower_high_level_tool_calls(
            current_scene=current_scene,
            tool_calls=normalized_tool_calls,
        )

        guarded_tool_calls, blocked_tool_calls = self._guard_tool_calls(
            design_brief=design_brief,
            working_memory=working_memory,
            current_scene=current_scene,
            tool_calls=lowered_tool_calls,
        )
        if lowering_blocked:
            blocked_tool_calls = [*lowering_blocked, *blocked_tool_calls]

        semantic_scene = deepcopy(current_scene)
        executed_tool_calls = list(guarded_tool_calls)
        if guarded_tool_calls:
            semantic_scene, executed_tool_calls, placement_blocked = _apply_tool_calls_with_placement(
                current_scene=semantic_scene,
                tool_calls=guarded_tool_calls,
            )
            blocked_tool_calls.extend(placement_blocked)

        asset_selection_result = self._resolve_assets_if_needed(semantic_scene)
        resolved_scene = asset_selection_result.resolved_scene

        failed_reasons = [blocked.reason for blocked in blocked_tool_calls]
        failed_reasons.extend(asset_selection_result.errors)
        failed_reasons.extend(
            f"{item.object_path}: {item.reason}"
            for item in asset_selection_result.unresolved_assets
        )

        execution_result = ExecutionResult(
            success=not failed_reasons,
            changed_ids=_collect_changed_ids(current_scene, resolved_scene, executed_tool_calls),
            failed_reasons=failed_reasons,
        )

        return ExecutorRunResult(
            semantic_scene=semantic_scene,
            resolved_scene=resolved_scene,
            executed_tool_calls=executed_tool_calls,
            blocked_tool_calls=blocked_tool_calls,
            degradation_events=degradation_events,
            terminate_requested=terminate_requested,
            execution_result=execution_result,
            asset_selection_result=asset_selection_result,
        )

    def _guard_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        tool_calls: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[BlockedToolCall]]:
        protected_ids = set(working_memory.protected_ids)
        transform_protected_ids = set(working_memory.transform_protected_ids)
        position_protected_ids = set(working_memory.position_protected_ids)
        current_ids = _collect_existing_ids(current_scene)
        forbid_keywords = _build_forbid_keywords(design_brief)
        wall_ids = _collect_wall_ids(current_scene)
        wall_directions = _collect_wall_directions(current_scene)

        executable: list[dict[str, Any]] = []
        blocked: list[BlockedToolCall] = []

        for tool_call in tool_calls:
            name = tool_call.get("name")
            if name == "terminate":
                continue
            if name not in _EDIT_TOOL_NAMES:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=f"unsupported tool name: {name}",
                    )
                )
                continue

            target_id = _extract_target_id(tool_call)
            if name in _ID_TOOL_NAMES:
                if not target_id:
                    blocked.append(
                        BlockedToolCall(
                            tool_call=tool_call,
                            reason=f"{name} is missing a valid object id",
                        )
                    )
                    continue
                if target_id not in current_ids:
                    blocked.append(
                        BlockedToolCall(
                            tool_call=tool_call,
                            reason=f"{name} references unknown object id: {target_id}",
                        )
                    )
                    continue

            if name in _DELETE_PROTECTED_TOOLS and target_id in protected_ids:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=(
                            f"{name} is blocked because {target_id} is protected "
                            "from removal or replacement"
                        ),
                    )
                )
                continue

            if name in _TRANSFORM_PROTECTED_TOOLS and target_id in transform_protected_ids:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=(
                            f"{name} is blocked because {target_id} is protected "
                            "from transform edits"
                        ),
                    )
                )
                continue

            if name in _POSITION_PROTECTED_TOOLS and target_id in position_protected_ids:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=(
                            f"{name} is blocked because {target_id} is protected "
                            "from position or rotation edits (scaling remains allowed)"
                        ),
                    )
                )
                continue

            forbidden_hit = _match_forbid_keyword(tool_call, forbid_keywords)
            if forbidden_hit:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=f"{name} is blocked by forbid requirement keyword: {forbidden_hit}",
                    )
                )
                continue

            placement_error = _validate_executor_placement(
                tool_call=tool_call,
                current_ids=current_ids,
                wall_ids=wall_ids,
                wall_directions=wall_directions,
            )
            if placement_error:
                blocked.append(
                    BlockedToolCall(
                        tool_call=tool_call,
                        reason=placement_error,
                    )
                )
                continue

            executable.append(tool_call)

        return executable, blocked

    def _resolve_assets_if_needed(self, scene: dict[str, Any]) -> AssetSelectionResult:
        unresolved = _collect_unresolved_assets(scene)
        if not unresolved:
            return AssetSelectionResult(
                resolved_scene=deepcopy(scene),
                asset_source=self.config.asset_source,
                attempted_count=0,
                resolved_count=0,
                unresolved_assets=[],
                errors=[],
            )

        if self.config.asset_selector is None:
            return AssetSelectionResult(
                resolved_scene=deepcopy(scene),
                asset_source=self.config.asset_source,
                attempted_count=len(unresolved),
                resolved_count=0,
                unresolved_assets=unresolved,
                errors=["asset selector is not configured"],
            )

        return self.config.asset_selector.resolve_scene_assets(
            scene=scene,
            asset_source=self.config.asset_source,
        )


def _normalize_tool_call(tool_call: dict[str, Any], current_scene: dict[str, Any]) -> dict[str, Any]:
    normalized = deepcopy(tool_call)
    arguments = normalized.get("arguments", {})
    if not isinstance(arguments, dict):
        arguments = {}
        normalized["arguments"] = arguments

    id_lookup = _build_scene_id_lookup(current_scene)

    current_id = _normalize_object_argument(arguments, "uid", "jid", id_lookup)
    if current_id:
        arguments["uid"] = current_id
    replace_id = _normalize_object_argument(
        arguments, "uid_to_replace", "jid_to_replace", id_lookup
    )
    if replace_id:
        arguments["uid_to_replace"] = replace_id
    for key in ("support_uid", "reference_uid"):
        raw_value = arguments.get(key)
        if isinstance(raw_value, str) and raw_value:
            arguments[key] = id_lookup.get(raw_value, raw_value)

    return normalized


def _lower_high_level_tool_calls(
    current_scene: dict[str, Any],
    tool_calls: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[BlockedToolCall], list[ToolDegradation]]:
    lowered: list[dict[str, Any]] = []
    blocked: list[BlockedToolCall] = []
    degradations: list[ToolDegradation] = []
    for tool_call in tool_calls:
        tool_name = str(tool_call.get("name") or "")
        if tool_name not in _HIGH_LEVEL_TOOL_NAMES:
            lowered.append(tool_call)
            continue
        lowered_tool_call, error, degradation = _lower_high_level_tool_call(current_scene, tool_call)
        if lowered_tool_call is None:
            blocked.append(
                BlockedToolCall(
                    tool_call=tool_call,
                    reason=error or f"failed to lower high-level tool call: {tool_name}",
                )
            )
            continue
        if degradation is not None:
            degradations.append(degradation)
        lowered.append(lowered_tool_call)
    return lowered, blocked, degradations


def _lower_high_level_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, ToolDegradation | None]:
    tool_name = str(tool_call.get("name") or "")
    if tool_name == "add_object_with_relation":
        return _lower_add_object_with_relation_tool_call(current_scene, tool_call)
    if tool_name == "attach_to_wall":
        lowered, error = _lower_attach_to_wall_tool_call(current_scene, tool_call)
        return lowered, error, None
    if tool_name == "place_on_support":
        lowered, error = _lower_place_on_support_tool_call(current_scene, tool_call)
        return lowered, error, None
    if tool_name == "place_under_support":
        lowered, error = _lower_place_under_support_tool_call(current_scene, tool_call)
        return lowered, error, None
    if tool_name == "reposition_object_by_relation":
        lowered, error = _lower_reposition_object_by_relation_tool_call(current_scene, tool_call)
        return lowered, error, None
    return deepcopy(tool_call), "", None


def _lower_add_object_with_relation_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, ToolDegradation | None]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return None, "add_object_with_relation requires an arguments object", None

    object_description = str(arguments.get("object_description") or "").strip()
    reference_uid = str(arguments.get("reference_uid") or "").strip()
    relation = str(arguments.get("relation") or "").strip().lower()
    if not object_description:
        return None, "add_object_with_relation requires object_description", None
    if relation not in _RELATION_PREDICATES:
        return None, f"unsupported relation for add_object_with_relation: {relation}", None
    if not reference_uid:
        return None, "add_object_with_relation requires reference_uid", None

    reference_object = _find_scene_object_by_id(current_scene, reference_uid)
    if reference_object is None:
        return None, f"add_object_with_relation reference object not found: {reference_uid}", None

    object_size = _size3(arguments.get("size_hint") or arguments.get("size"))
    floor_y, _ = _room_vertical_bounds(current_scene)
    reference_pos = _vector3(reference_object.get("pos"))
    position_hint = _high_level_position_hint(arguments)
    if position_hint is not None:
        seed_position = [float(position_hint[0]), float(floor_y), float(position_hint[2])]
    else:
        seed_position = [reference_pos[0], floor_y, reference_pos[2]]

    rotation = _rotation4(arguments.get("rotation"))
    orientation_policy = str(arguments.get("orientation_policy") or "").strip().lower()
    if orientation_policy == "align_to_reference":
        rotation = _rotation4(reference_object.get("rot"))

    proxy_target = {
        "uid": "__new_relation_target__",
        "pos": seed_position,
        "size": object_size,
        "rot": rotation,
    }
    relation_arguments = deepcopy(arguments)
    relation_arguments["position_hint"] = seed_position
    resolved_position, error = _resolve_relation_position(
        current_scene=current_scene,
        target_object=proxy_target,
        reference_object=reference_object,
        relation=relation,
        arguments=relation_arguments,
    )
    if resolved_position is None:
        if not _is_relation_add_fallback_reason(error):
            return None, error, None
        fallback_position = _resolve_free_floor_fallback_position(
            current_scene=current_scene,
            target_object=proxy_target,
            reference_object=reference_object,
            requested_position=seed_position,
        )
        if fallback_position is None:
            return None, error, None
        lowered_arguments = {
            "object_description": object_description,
            "position": fallback_position,
            "rotation": rotation,
            "size": object_size,
            "placement_mode": "floor",
        }
        group_name = arguments.get("group_name")
        if isinstance(group_name, str) and group_name.strip():
            lowered_arguments["group_name"] = group_name.strip()
        return {
            "name": "add_object",
            "arguments": lowered_arguments,
        }, "", ToolDegradation(
            original_tool_name="add_object_with_relation",
            fallback_tool_name="add_object",
            reason=error,
        )

    lowered_arguments = {
        "object_description": object_description,
        "position": resolved_position,
        "rotation": rotation,
        "size": object_size,
        "placement_mode": "floor",
    }
    group_name = arguments.get("group_name")
    if isinstance(group_name, str) and group_name.strip():
        lowered_arguments["group_name"] = group_name.strip()
    return {"name": "add_object", "arguments": lowered_arguments}, "", None


def _lower_place_on_support_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return None, "place_on_support requires an arguments object"
    support_uid = str(arguments.get("support_uid") or "").strip()
    support_object = _find_scene_object_by_id(current_scene, support_uid)
    if support_object is None:
        return None, f"support_uid not found: {support_uid}"

    existing_uid = str(arguments.get("uid") or arguments.get("jid") or "").strip()
    object_size = _size3(arguments.get("size_hint") or arguments.get("size"))
    if existing_uid:
        target_object = _find_scene_object_by_id(current_scene, existing_uid)
        if target_object is None:
            return None, f"place_on_support target object not found: {existing_uid}"
        object_size = _size3(target_object.get("size"))
    elif not arguments.get("object_description"):
        return None, "place_on_support requires uid for an existing object or object_description for a new object"

    position_hint = _high_level_position_hint(arguments)
    if position_hint is None:
        position_hint = _build_support_region_hint_position(
            support_object=support_object,
            object_size=object_size,
            region_hint=_normalize_region_hint(arguments.get("region_hint")),
        )

    if existing_uid:
        lowered = {
            "name": "move_object",
            "arguments": {
                "uid": existing_uid,
                "new_position": position_hint,
                "placement_mode": "on_top_surface",
                "support_uid": support_uid,
            },
        }
        return lowered, ""

    rotation = arguments.get("rotation")
    if not isinstance(rotation, list) or len(rotation) != 4:
        rotation = [0.0, 0.0, 0.0, 1.0]
    lowered_arguments = {
        "object_description": str(arguments.get("object_description") or "").strip(),
        "position": position_hint,
        "rotation": rotation,
        "size": object_size,
        "placement_mode": "on_top_surface",
        "support_uid": support_uid,
    }
    group_name = arguments.get("group_name")
    if isinstance(group_name, str) and group_name.strip():
        lowered_arguments["group_name"] = group_name.strip()
    return {"name": "add_object", "arguments": lowered_arguments}, ""


def _lower_reposition_object_by_relation_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return None, "reposition_object_by_relation requires an arguments object"

    target_uid = str(arguments.get("uid") or arguments.get("jid") or "").strip()
    reference_uid = str(arguments.get("reference_uid") or "").strip()
    relation = str(arguments.get("relation") or "").strip().lower()
    if relation not in _RELATION_PREDICATES:
        return None, f"unsupported relation for reposition_object_by_relation: {relation}"
    if not target_uid or not reference_uid:
        return None, "reposition_object_by_relation requires uid and reference_uid"
    if target_uid == reference_uid:
        return None, "reposition_object_by_relation cannot use the same object as both target and reference"

    target_object = _find_scene_object_by_id(current_scene, target_uid)
    if target_object is None:
        return None, f"reposition_object_by_relation target object not found: {target_uid}"
    reference_object = _find_scene_object_by_id(current_scene, reference_uid)
    if reference_object is None:
        return None, f"reposition_object_by_relation reference object not found: {reference_uid}"

    target_for_resolution = deepcopy(target_object)
    target_rotation = _rotation4(target_object.get("rot"))
    orientation_policy = str(arguments.get("orientation_policy") or "").strip().lower()
    if orientation_policy == "align_to_reference":
        target_rotation = _rotation4(reference_object.get("rot"))
        target_for_resolution["rot"] = target_rotation

    resolved_position, error = _resolve_relation_position(
        current_scene=current_scene,
        target_object=target_for_resolution,
        reference_object=reference_object,
        relation=relation,
        arguments=arguments,
    )
    if resolved_position is None:
        return None, error

    lowered_arguments: dict[str, Any] = {
        "uid": target_uid,
        "new_position": resolved_position,
    }
    if orientation_policy == "align_to_reference":
        lowered_arguments["new_rotation"] = target_rotation

    return {"name": "move_object", "arguments": lowered_arguments}, ""


def _lower_attach_to_wall_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return None, "attach_to_wall requires an arguments object"

    existing_uid = str(arguments.get("uid") or arguments.get("jid") or "").strip()
    object_size = _size3(arguments.get("size_hint") or arguments.get("size"))
    if existing_uid:
        target_object = _find_scene_object_by_id(current_scene, existing_uid)
        if target_object is None:
            return None, f"attach_to_wall target object not found: {existing_uid}"
        object_size = _size3(target_object.get("size"))
    elif not arguments.get("object_description"):
        return None, "attach_to_wall requires uid for an existing object or object_description for a new object"

    selector_arguments: dict[str, Any] = {}
    wall_id = str(arguments.get("wall_id") or "").strip()
    wall_direction = str(arguments.get("wall_direction") or "").strip().lower()
    if wall_id:
        selector_arguments["wall_id"] = wall_id
    if wall_direction:
        selector_arguments["wall_direction"] = wall_direction

    raw_position_hint = _high_level_position_hint(arguments)
    selector_position_key = "new_position" if existing_uid else "position"
    if raw_position_hint is not None:
        selector_arguments[selector_position_key] = raw_position_hint

    wall_candidates, error = _rank_target_walls(
        current_scene,
        {"name": "move_object" if existing_uid else "add_object", "arguments": selector_arguments},
        allow_direction_fallback=not wall_id,
    )
    if not wall_candidates:
        return None, error
    wall = wall_candidates[0]

    position_hint = _build_wall_region_hint_position(
        current_scene=current_scene,
        wall=wall,
        object_size=object_size,
        region_hint=_normalize_region_hint(arguments.get("region_hint")),
        description=(
            _get_object_description(target_object)
            if existing_uid
            else str(arguments.get("object_description") or "")
        ),
        height_band=_normalize_height_band(arguments.get("height_band")),
        position_hint=raw_position_hint,
    )

    if existing_uid:
        lowered_arguments = {
            "name": "move_object",
            "arguments": {
                "uid": existing_uid,
                "new_position": position_hint,
                "placement_mode": "mount_on_wall",
            },
        }
        if wall_id:
            lowered_arguments["arguments"]["wall_id"] = wall["id"]
        lowered_arguments["arguments"]["wall_direction"] = wall_direction or wall["direction"]
        if not wall_id:
            lowered_arguments["arguments"]["_preferred_wall_id"] = wall["id"]
            lowered_arguments["arguments"]["_allow_wall_fallback"] = True
        return lowered_arguments, ""

    rotation = arguments.get("rotation")
    if not isinstance(rotation, list) or len(rotation) != 4:
        rotation = [0.0, 0.0, 0.0, 1.0]
    lowered_arguments = {
        "object_description": str(arguments.get("object_description") or "").strip(),
        "position": position_hint,
        "rotation": rotation,
        "size": object_size,
        "placement_mode": "mount_on_wall",
    }
    if wall_id:
        lowered_arguments["wall_id"] = wall["id"]
    lowered_arguments["wall_direction"] = wall_direction or wall["direction"]
    if not wall_id:
        lowered_arguments["_preferred_wall_id"] = wall["id"]
        lowered_arguments["_allow_wall_fallback"] = True
    group_name = arguments.get("group_name")
    if isinstance(group_name, str) and group_name.strip():
        lowered_arguments["group_name"] = group_name.strip()
    return {"name": "add_object", "arguments": lowered_arguments}, ""


def _lower_place_under_support_tool_call(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return None, "place_under_support requires an arguments object"
    support_uid = str(arguments.get("support_uid") or "").strip()
    support_object = _find_scene_object_by_id(current_scene, support_uid)
    if support_object is None:
        return None, f"support_uid not found: {support_uid}"

    existing_uid = str(arguments.get("uid") or arguments.get("jid") or "").strip()
    object_size = _size3(arguments.get("size_hint") or arguments.get("size"))
    if existing_uid:
        target_object = _find_scene_object_by_id(current_scene, existing_uid)
        if target_object is None:
            return None, f"place_under_support target object not found: {existing_uid}"
        object_size = _size3(target_object.get("size"))
    elif not arguments.get("object_description"):
        return None, "place_under_support requires uid for an existing object or object_description for a new object"

    region_hint = _normalize_region_hint(arguments.get("region_hint"))
    clearance_min = _normalize_clearance_min(arguments.get("clearance_min"))
    available_clearance = _estimated_under_support_clearance(current_scene, support_object)
    floor_y, _ = _room_vertical_bounds(current_scene)
    requested_position = _high_level_position_hint(arguments)
    if requested_position is None:
        requested_position = _build_under_support_region_hint_position(
            current_scene=current_scene,
            support_object=support_object,
            object_size=object_size,
            region_hint=region_hint,
        )
    else:
        requested_position = [
            float(requested_position[0]),
            float(floor_y),
            float(requested_position[2]),
        ]

    candidate_rotation = (
        _rotation4(target_object.get("rot"))
        if existing_uid
        else _rotation4(arguments.get("rotation"))
    )
    target_id = existing_uid

    if available_clearance <= 1e-6:
        support_label = _get_object_description(support_object) or support_uid
        return None, (
            f"support_uid {support_uid} ({support_label}) does not expose usable under-support clearance"
        )

    if object_size[1] > max(available_clearance - clearance_min, 0.0) + 1e-6:
        return None, (
            "place_under_support object is too tall for available clearance: "
            f"required={round(object_size[1] + clearance_min, 4)} available={round(available_clearance, 4)}"
        )

    candidate_positions, error = _build_under_support_candidate_positions(
        current_scene=current_scene,
        support_object=support_object,
        object_size=object_size,
        requested_position=requested_position,
    )
    if not candidate_positions:
        return None, error or f"no candidate positions generated under support {support_uid}"

    room_bounds = _room_floor_bounds(current_scene)
    support_id = get_object_instance_id(support_object)
    ignore_ids = {support_id} if support_id else set()
    best_position: list[float] | None = None
    best_score: tuple[int, int, float, float, float] | None = None
    found_feasible = False
    for candidate in candidate_positions:
        room_violation = 0 if _candidate_inside_room(
            candidate,
            object_size,
            room_bounds,
            candidate_rotation,
        ) else 1
        overlap_area, min_clearance = _candidate_overlap_metrics(
            scene=current_scene,
            target_id=target_id,
            candidate_position=candidate,
            object_size=object_size,
            candidate_rotation=candidate_rotation,
            ignore_ids=ignore_ids,
        )
        if room_violation == 0 and overlap_area <= 1e-6:
            found_feasible = True
        request_penalty = math.dist(
            (candidate[0], candidate[2]),
            (requested_position[0], requested_position[2]),
        )
        support_center_penalty = math.dist(
            (candidate[0], candidate[2]),
            (support_object.get("pos", [0.0, 0.0, 0.0])[0], support_object.get("pos", [0.0, 0.0, 0.0])[2]),
        )
        score = (
            room_violation,
            0 if overlap_area <= 1e-6 else 1,
            round(overlap_area, 6),
            round(request_penalty, 6),
            round(support_center_penalty - min_clearance * 0.01, 6),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_position = candidate
    if not found_feasible or best_position is None:
        return None, f"no collision-free in-room candidate found under support {support_uid}"

    return _build_floor_lowered_tool_call(tool_call, existing_uid, object_size, best_position), ""


def _apply_tool_calls_with_placement(
    current_scene: dict[str, Any],
    tool_calls: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[BlockedToolCall]]:
    working_scene = deepcopy(current_scene)
    executed: list[dict[str, Any]] = []
    blocked: list[BlockedToolCall] = []

    for tool_call in tool_calls:
        prepared_tool_call, error = _prepare_tool_call_with_placement(working_scene, tool_call)
        if prepared_tool_call is None:
            blocked.append(
                BlockedToolCall(
                    tool_call=tool_call,
                    reason=error or "failed to prepare placement arguments",
                )
            )
            continue
        working_scene = apply_scene_tool_calls(working_scene, [prepared_tool_call])
        executed.append(prepared_tool_call)

    return working_scene, executed, blocked


def _prepare_tool_call_with_placement(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    prepared = deepcopy(tool_call)
    arguments = prepared.get("arguments", {})
    if not isinstance(arguments, dict):
        prepared["arguments"] = {}
        return prepared, ""

    placement_mode = _normalize_placement_mode(arguments)
    if not placement_mode:
        return prepared, ""
    if placement_mode not in _PLACEMENT_MODES:
        return None, f"unsupported placement_mode: {placement_mode}"

    arguments["placement_mode"] = placement_mode
    tool_name = str(prepared.get("name") or "")
    if tool_name not in {"add_object", "move_object"}:
        return prepared, ""

    if placement_mode == "floor":
        return prepared, ""
    if placement_mode == "on_top_surface":
        resolved_position, resolved_rotation, error = _resolve_on_top_surface_position(current_scene, prepared)
        if resolved_position is None or resolved_rotation is None:
            return None, error
        position_key = "position" if tool_name == "add_object" else "new_position"
        rotation_key = "rotation" if tool_name == "add_object" else "new_rotation"
        arguments[position_key] = resolved_position
        arguments[rotation_key] = resolved_rotation
        return prepared, ""

    resolved_position, resolved_rotation, resolved_wall, error = _resolve_wall_mount_placement(
        current_scene,
        prepared,
    )
    if resolved_position is None or resolved_rotation is None or resolved_wall is None:
        return None, error
    position_key = "position" if tool_name == "add_object" else "new_position"
    rotation_key = "rotation" if tool_name == "add_object" else "new_rotation"
    arguments[position_key] = resolved_position
    arguments[rotation_key] = resolved_rotation
    arguments["wall_id"] = resolved_wall["id"]
    arguments["wall_direction"] = resolved_wall["direction"]
    return prepared, ""


def _extract_target_id(tool_call: dict[str, Any]) -> str:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return ""
    for key in ("uid", "uid_to_replace", "jid", "jid_to_replace"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _normalize_placement_mode(arguments: dict[str, Any]) -> str:
    placement_mode = arguments.get("placement_mode")
    if isinstance(placement_mode, str) and placement_mode.strip():
        return placement_mode.strip().lower()

    if isinstance(arguments.get("support_uid"), str) and arguments.get("support_uid"):
        return "on_top_surface"
    if (
        isinstance(arguments.get("wall_id"), str)
        and arguments.get("wall_id")
    ) or (
        isinstance(arguments.get("wall_direction"), str)
        and arguments.get("wall_direction")
    ):
        return "mount_on_wall"
    return ""


def _collect_existing_ids(scene: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for obj in iter_scene_objects(scene):
        object_id = get_object_instance_id(obj)
        if object_id:
            ids.add(object_id)
    return ids


def _collect_wall_ids(scene: dict[str, Any]) -> set[str]:
    wall_ids: set[str] = set()
    for wall in scene.get("walls", []):
        if not isinstance(wall, dict):
            continue
        wall_id = wall.get("id")
        if isinstance(wall_id, str) and wall_id:
            wall_ids.add(wall_id)
    return wall_ids


def _collect_wall_directions(scene: dict[str, Any]) -> set[str]:
    directions: set[str] = set()
    for wall in scene.get("walls", []):
        if not isinstance(wall, dict):
            continue
        direction = wall.get("direction")
        if isinstance(direction, str) and direction:
            directions.add(direction.lower())
    return directions


def _collect_changed_ids(
    previous_scene: dict[str, Any],
    resolved_scene: dict[str, Any],
    executed_tool_calls: list[dict[str, Any]],
) -> list[str]:
    changed_ids: list[str] = []

    for tool_call in executed_tool_calls:
        target_id = _extract_target_id(tool_call)
        if target_id:
            changed_ids.append(target_id)

    previous_ids = _collect_existing_ids(previous_scene)
    resolved_ids = _collect_existing_ids(resolved_scene)

    for object_id in resolved_ids:
        if object_id not in previous_ids:
            changed_ids.append(object_id)
    for object_id in previous_ids:
        if object_id not in resolved_ids:
            changed_ids.append(object_id)

    return _dedupe_preserve_order(changed_ids)


def _build_forbid_keywords(design_brief: DesignBrief) -> list[str]:
    keywords: list[str] = []
    for requirement in design_brief.requirements:
        if requirement.type != "forbid":
            continue
        text = requirement.text.strip().lower()
        normalized = text
        for prefix in _FORBID_PREFIX_PATTERNS:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
                break
        normalized = normalized.strip(" .,!;:")
        tokens = [
            token
            for token in normalized.replace("-", " ").split()
            if token and token not in _FORBID_STOPWORDS
        ]
        if not tokens:
            continue
        keywords.append(" ".join(tokens))
        if len(tokens) > 1:
            keywords.append(tokens[-1])
    return _dedupe_preserve_order(keywords)


def _match_forbid_keyword(tool_call: dict[str, Any], forbid_keywords: list[str]) -> str:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return ""

    description = ""
    if tool_call.get("name") == "add_object":
        description = str(arguments.get("object_description", "")).lower()
    elif tool_call.get("name") == "replace_object":
        description = str(arguments.get("new_object_description", "")).lower()

    if not description:
        return ""

    for keyword in forbid_keywords:
        if keyword and keyword in description:
            return keyword
    return ""


def _validate_executor_placement(
    tool_call: dict[str, Any],
    current_ids: set[str],
    wall_ids: set[str],
    wall_directions: set[str],
) -> str:
    if tool_call.get("name") not in {"add_object", "move_object"}:
        return ""

    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return ""

    placement_mode = _normalize_placement_mode(arguments)
    if not placement_mode:
        return ""
    if placement_mode not in _PLACEMENT_MODES:
        return f"{tool_call.get('name')} has invalid placement_mode: {placement_mode}"

    if placement_mode == "on_top_surface":
        support_uid = arguments.get("support_uid")
        if not isinstance(support_uid, str) or not support_uid:
            return f"{tool_call.get('name')} with placement_mode=on_top_surface requires support_uid"
        if support_uid not in current_ids:
            return f"{tool_call.get('name')} references unknown support_uid: {support_uid}"
        target_id = _extract_target_id(tool_call)
        if target_id and target_id == support_uid:
            return f"{tool_call.get('name')} cannot place an object on top of itself"
        return ""

    if placement_mode == "mount_on_wall":
        wall_id = arguments.get("wall_id")
        wall_direction = arguments.get("wall_direction")
        if not (
            isinstance(wall_id, str)
            and wall_id
            or isinstance(wall_direction, str)
            and wall_direction
        ):
            return f"{tool_call.get('name')} with placement_mode=mount_on_wall requires wall_id or wall_direction"
        if isinstance(wall_id, str) and wall_id and wall_ids and wall_id not in wall_ids:
            return f"{tool_call.get('name')} references unknown wall_id: {wall_id}"
        if (
            isinstance(wall_direction, str)
            and wall_direction
            and wall_directions
            and wall_direction.lower() not in wall_directions
        ):
            return f"{tool_call.get('name')} references unknown wall_direction: {wall_direction}"
        return ""

    return ""


def _resolve_on_top_surface_position(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[list[float] | None, list[float] | None, str]:
    arguments = tool_call.get("arguments", {})
    support_uid = str(arguments.get("support_uid") or "").strip()
    support_object = _find_scene_object_by_id(current_scene, support_uid)
    if support_object is None:
        return None, None, f"support_uid not found: {support_uid}"

    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    object_size, error = _get_tool_call_size(current_scene, tool_call)
    if error:
        return None, None, error

    requested_position = _tool_call_position_hint(tool_call, default=support_pos)
    support_top_y = support_pos[1] + support_size[1]
    support_forward, support_right = _reference_relation_axes(support_object)
    target_id = _extract_target_id(tool_call)
    occupied_footprints = _collect_support_surface_footprints(
        scene=current_scene,
        support_object=support_object,
        support_uid=support_uid,
        target_id=target_id,
    )
    base_rotation = _tool_call_rotation(current_scene, tool_call)
    candidate_rotations = _build_support_candidate_rotations(base_rotation, object_size)
    support_surface_polygon = _load_support_surface_polygon(
        current_scene=current_scene,
        support_object=support_object,
    )
    best_position: list[float] | None = None
    best_rotation: list[float] | None = None
    best_score: tuple[int, float, int, float, int, float, float, float] | None = None

    for rotation_index, candidate_rotation in enumerate(candidate_rotations):
        footprint_extent_x, footprint_extent_z = _footprint_axis_extents(object_size, candidate_rotation)
        max_offset_x = max((support_size[0] - footprint_extent_x) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)
        max_offset_z = max((support_size[2] - footprint_extent_z) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)
        preferred_dx, preferred_dz = _project_position_onto_support_axes(
            position=requested_position,
            support_pos=support_pos,
            support_right=support_right,
            support_forward=support_forward,
        )
        preferred_dx = _clamp(preferred_dx, -max_offset_x, max_offset_x)
        preferred_dz = _clamp(preferred_dz, -max_offset_z, max_offset_z)
        candidate_offsets = _build_support_surface_candidate_offsets(
            max_offset_x=max_offset_x,
            max_offset_z=max_offset_z,
            preferred_dx=preferred_dx,
            preferred_dz=preferred_dz,
            object_size=[footprint_extent_x, object_size[1], footprint_extent_z],
            support_size=support_size,
        )
        candidate_positions = [
            _support_local_position(
                support_pos=support_pos,
                support_right=support_right,
                support_forward=support_forward,
                right_offset=dx,
                forward_offset=dz,
                y_value=support_top_y,
            )
            for dx, dz in candidate_offsets
        ]
        if support_surface_polygon is not None:
            candidate_positions.extend(
                _build_mesh_support_candidate_positions(
                    support_surface_polygon=support_surface_polygon,
                    requested_position=requested_position,
                    support_top_y=support_top_y,
                    object_size=[footprint_extent_x, object_size[1], footprint_extent_z],
                )
            )
            candidate_positions = _dedupe_positions(candidate_positions)

        if not candidate_positions:
            candidate_positions = [[
                round(support_pos[0], 4),
                round(support_top_y, 4),
                round(support_pos[2], 4),
            ]]

        for candidate in candidate_positions:
            score = _score_support_surface_candidate(
                candidate_position=candidate,
                requested_position=requested_position,
                object_size=object_size,
                candidate_rotation=candidate_rotation,
                support_object=support_object,
                occupied_footprints=occupied_footprints,
                support_surface_polygon=support_surface_polygon,
                rotation_penalty=rotation_index,
            )
            if best_score is None or score < best_score:
                best_score = score
                best_position = candidate
                best_rotation = candidate_rotation
            if (
                support_surface_polygon is None
                and score[0] == 0
                and score[1] <= 1e-6
                and score[2] == 0
                and score[3] <= 1e-6
                and score[4] == 0
            ):
                return candidate, candidate_rotation, ""

    if best_position is None or best_rotation is None:
        return None, None, "no candidate positions generated on support surface"
    return best_position, best_rotation, ""


def _build_support_surface_candidate_offsets(
    *,
    max_offset_x: float,
    max_offset_z: float,
    preferred_dx: float,
    preferred_dz: float,
    object_size: list[float],
    support_size: list[float],
) -> list[tuple[float, float]]:
    x_offsets = _build_support_axis_offsets(
        max_offset=max_offset_x,
        preferred_offset=preferred_dx,
        object_extent=object_size[0],
        support_extent=support_size[0],
    )
    z_offsets = _build_support_axis_offsets(
        max_offset=max_offset_z,
        preferred_offset=preferred_dz,
        object_extent=object_size[2],
        support_extent=support_size[2],
    )
    candidate_offsets: list[tuple[float, float]] = [
        (preferred_dx, preferred_dz),
        (0.0, 0.0),
        (-max_offset_x, -max_offset_z),
        (-max_offset_x, max_offset_z),
        (max_offset_x, -max_offset_z),
        (max_offset_x, max_offset_z),
    ]
    for x_offset in x_offsets:
        candidate_offsets.append((x_offset, preferred_dz))
        candidate_offsets.append((x_offset, 0.0))
        for z_offset in z_offsets:
            candidate_offsets.append((x_offset, z_offset))
    for z_offset in z_offsets:
        candidate_offsets.append((preferred_dx, z_offset))
        candidate_offsets.append((0.0, z_offset))
    return _dedupe_vector_pairs(candidate_offsets)


def _build_support_candidate_rotations(
    base_rotation: list[float],
    object_size: list[float],
) -> list[list[float]]:
    rotations = [_rotation4(base_rotation)]
    if abs(float(object_size[0]) - float(object_size[2])) <= 0.02:
        return rotations
    base_yaw = extract_yaw(base_rotation)
    rotated = _yaw_to_rotation(base_yaw + math.pi / 2.0)
    if not _rotations_close(rotations[0], rotated):
        rotations.append(rotated)
    return rotations


def _yaw_to_rotation(yaw: float) -> list[float]:
    half_yaw = yaw / 2.0
    return [0.0, round(math.sin(half_yaw), 6), 0.0, round(math.cos(half_yaw), 6)]


def _rotations_close(rotation_a: list[float], rotation_b: list[float]) -> bool:
    return all(abs(float(a_value) - float(b_value)) <= 1e-5 for a_value, b_value in zip(rotation_a, rotation_b, strict=False))


def _build_floor_lowered_tool_call(
    tool_call: dict[str, Any],
    existing_uid: str,
    object_size: list[float],
    position: list[float],
) -> dict[str, Any]:
    arguments = tool_call.get("arguments", {})
    if existing_uid:
        return {
            "name": "move_object",
            "arguments": {
                "uid": existing_uid,
                "new_position": position,
                "placement_mode": "floor",
            },
        }

    rotation = arguments.get("rotation")
    if not isinstance(rotation, list) or len(rotation) != 4:
        rotation = [0.0, 0.0, 0.0, 1.0]
    lowered_arguments = {
        "object_description": str(arguments.get("object_description") or "").strip(),
        "position": position,
        "rotation": rotation,
        "size": object_size,
        "placement_mode": "floor",
    }
    group_name = arguments.get("group_name")
    if isinstance(group_name, str) and group_name.strip():
        lowered_arguments["group_name"] = group_name.strip()
    return {"name": "add_object", "arguments": lowered_arguments}


def _build_support_axis_offsets(
    *,
    max_offset: float,
    preferred_offset: float,
    object_extent: float,
    support_extent: float,
) -> list[float]:
    if max_offset <= 1e-6:
        return [0.0]
    span = max_offset * 2.0
    step = max(
        _SUPPORT_SURFACE_MIN_STEP,
        min(object_extent * 0.5, support_extent / max(_SUPPORT_SURFACE_MAX_GRID_POINTS, 1)),
    )
    count = max(3, int(math.floor(span / step)) + 1)
    count = min(_SUPPORT_SURFACE_MAX_GRID_POINTS, count)
    values = [
        preferred_offset,
        0.0,
        -max_offset,
        max_offset,
        -max_offset * 0.5,
        max_offset * 0.5,
    ]
    if count == 1:
        return [0.0]
    for index in range(count):
        ratio = index / (count - 1)
        values.append(-max_offset + span * ratio)
    return _dedupe_float_values(
        [_clamp(float(value), -max_offset, max_offset) for value in values]
    )


def _collect_support_surface_footprints(
    *,
    scene: dict[str, Any],
    support_object: dict[str, Any],
    support_uid: str,
    target_id: str,
) -> list[list[tuple[float, float]]]:
    support_id = get_object_instance_id(support_object)
    footprints: list[list[tuple[float, float]]] = []
    for obj in iter_scene_objects(scene):
        object_id = get_object_instance_id(obj)
        if object_id in {target_id, support_id}:
            continue
        if not _is_object_on_support_surface(obj, support_object, support_uid):
            continue
        footprints.append(_scene_object_footprint(obj))
    return footprints


def _is_object_on_support_surface(
    obj: dict[str, Any],
    support_object: dict[str, Any],
    support_uid: str,
) -> bool:
    placement = obj.get("placement")
    if isinstance(placement, dict) and str(placement.get("support_uid") or "").strip() == support_uid:
        return True

    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    support_top_y = support_pos[1] + support_size[1]
    obj_pos = _vector3(obj.get("pos"))
    obj_size = _size3(obj.get("size"))
    if abs(obj_pos[1] - support_top_y) > max(0.18, obj_size[1] * 0.2):
        return False
    support_footprint = _scene_object_footprint(support_object)
    obj_center = (obj_pos[0], obj_pos[2])
    return (
        _point_in_convex_polygon(obj_center, support_footprint)
        or _point_to_polygon_distance(obj_center, support_footprint) <= 0.1
    )


def _score_support_surface_candidate(
    *,
    candidate_position: list[float],
    requested_position: list[float],
    object_size: list[float],
    candidate_rotation: list[float],
    support_object: dict[str, Any],
    occupied_footprints: list[list[tuple[float, float]]],
    support_surface_polygon: Polygon | MultiPolygon | None,
    rotation_penalty: int = 0,
) -> tuple[int, float, int, float, int, float, float, float]:
    support_pos = _vector3(support_object.get("pos"))
    candidate_footprint = _build_object_footprint(
        candidate_position,
        object_size,
        candidate_rotation,
    )
    candidate_polygon = Polygon(candidate_footprint)

    unsupported_area = 0.0
    if support_surface_polygon is not None:
        support_surface_with_tol = support_surface_polygon.buffer(0.003)
        unsupported_area = float(candidate_polygon.difference(support_surface_with_tol).area)

    overlap_area = 0.0
    min_clearance = math.inf
    for footprint in occupied_footprints:
        overlap_area += _footprint_overlap_area(candidate_footprint, footprint)
        min_clearance = min(
            min_clearance,
            _footprint_clearance(candidate_footprint, footprint),
        )
    if math.isinf(min_clearance):
        min_clearance = 10.0

    request_penalty = abs(candidate_position[0] - requested_position[0]) + abs(candidate_position[2] - requested_position[2])
    center_penalty = abs(candidate_position[0] - support_pos[0]) + abs(candidate_position[2] - support_pos[2])
    return (
        0 if unsupported_area <= 1e-6 else 1,
        round(unsupported_area, 6),
        0 if overlap_area <= 1e-6 else 1,
        round(overlap_area, 6),
        rotation_penalty,
        -round(min_clearance, 6),
        round(request_penalty, 6),
        round(center_penalty, 6),
    )


def _resolve_wall_mount_placement(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[list[float] | None, list[float] | None, dict[str, str] | None, str]:
    arguments = tool_call.get("arguments", {})
    walls = current_scene.get("walls", [])
    if not isinstance(walls, list) or not walls:
        return None, None, None, "no wall metadata is available for mount_on_wall placement"

    object_size, error = _get_tool_call_size(current_scene, tool_call)
    if error:
        return None, None, None, error

    requested_position = _tool_call_position_hint(tool_call)
    preferred_wall_id = str(arguments.get("_preferred_wall_id") or "").strip()
    allow_wall_fallback = bool(arguments.get("_allow_wall_fallback"))
    wall_candidates, error = _rank_target_walls(
        current_scene,
        tool_call,
        allow_direction_fallback=allow_wall_fallback,
        preferred_wall_id=preferred_wall_id,
    )
    if not wall_candidates:
        return None, None, None, error

    best_position: list[float] | None = None
    best_rotation: list[float] | None = None
    best_wall: dict[str, str] | None = None
    best_score: tuple[int, float, int, float] | None = None
    candidate_error = ""

    for wall_index, wall in enumerate(wall_candidates):
        position, rotation, resolved_wall, overlap_score, offset_penalty, wall_error = _resolve_single_wall_mount_placement(
            current_scene=current_scene,
            tool_call=tool_call,
            wall=wall,
            object_size=object_size,
            requested_position=requested_position,
        )
        if position is None or rotation is None or resolved_wall is None:
            candidate_error = wall_error or candidate_error
            continue
        score = (
            0 if overlap_score <= 1e-6 else 1,
            round(overlap_score, 6),
            wall_index,
            round(offset_penalty, 6),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_position = position
            best_rotation = rotation
            best_wall = resolved_wall
        if overlap_score <= 1e-6:
            break

    if best_position is None or best_rotation is None or best_wall is None:
        return None, None, None, candidate_error or error or "no valid wall mount placement found"
    return best_position, best_rotation, best_wall, ""


def _resolve_single_wall_mount_placement(
    *,
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
    wall: dict[str, Any],
    object_size: list[float],
    requested_position: list[float] | None,
) -> tuple[list[float] | None, list[float] | None, dict[str, str] | None, float, float, str]:
    floor_y, ceiling_y = _room_vertical_bounds(current_scene)
    start = wall["start"]
    end = wall["end"]
    wall_center = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    tangent = _normalize_vec2((end[0] - start[0], end[1] - start[1]))
    if tangent is None:
        return None, None, None, math.inf, math.inf, f"wall {wall['id']} has an invalid segment"

    inward = (-wall["outward_normal"][0], -wall["outward_normal"][1])
    desired_offset = 0.0
    if requested_position is not None:
        desired_offset = (
            (requested_position[0] - wall_center[0]) * tangent[0]
            + (requested_position[2] - wall_center[1]) * tangent[1]
        )
    available_half_span = max(wall["width"] / 2.0 - object_size[0] / 2.0 - 0.04, 0.0)
    clamped_offset = _clamp(desired_offset, -available_half_span, available_half_span)
    candidate_offsets = _dedupe_float_values(
        [
            _clamp(value, -available_half_span, available_half_span)
            for value in [clamped_offset, 0.0, clamped_offset - 0.45, clamped_offset + 0.45, -0.75, 0.75]
        ]
    )

    requested_bottom_y = None
    if requested_position is not None and requested_position[1] > floor_y + 0.05:
        requested_bottom_y = requested_position[1]
    bottom_y = _clamp(
        requested_bottom_y
        if requested_bottom_y is not None
        else _default_wall_mount_bottom_y(
            description=_get_tool_call_description(current_scene, tool_call),
            object_height=object_size[1],
            floor_y=floor_y,
            ceiling_y=ceiling_y,
        ),
        floor_y + 0.15,
        max(ceiling_y - object_size[1] - 0.05, floor_y + 0.15),
    )

    target_id = _extract_target_id(tool_call)
    best_offset = candidate_offsets[0] if candidate_offsets else 0.0
    best_score = math.inf
    for offset in candidate_offsets:
        overlap_score = _wall_mount_overlap_score(
            scene=current_scene,
            wall=wall,
            offset=offset,
            bottom_y=bottom_y,
            object_size=object_size,
            target_id=target_id,
        )
        if overlap_score < best_score:
            best_score = overlap_score
            best_offset = offset
        if overlap_score <= 1e-6:
            break

    wall_anchor_x = wall_center[0] + tangent[0] * best_offset
    wall_anchor_z = wall_center[1] + tangent[1] * best_offset
    clearance = max(min(object_size[2] * 0.15, 0.05), 0.02)
    position = [
        round(wall_anchor_x + inward[0] * (object_size[2] / 2.0 + clearance), 4),
        round(bottom_y, 4),
        round(wall_anchor_z + inward[1] * (object_size[2] / 2.0 + clearance), 4),
    ]

    yaw = math.atan2(inward[0], inward[1])
    rotation = [0.0, round(math.sin(yaw / 2.0), 6), 0.0, round(math.cos(yaw / 2.0), 6)]
    resolved_wall = {
        "id": wall["id"],
        "direction": wall["direction"],
    }
    return position, rotation, resolved_wall, best_score, abs(best_offset - desired_offset), ""


def _collect_unresolved_assets(scene: dict[str, Any]) -> list[UnresolvedAsset]:
    unresolved: list[UnresolvedAsset] = []
    if "groups" in scene:
        for group_idx, group in enumerate(scene.get("groups", [])):
            for obj_idx, obj in enumerate(group.get("objects", [])):
                if _needs_asset_selection(obj):
                    unresolved.append(
                        UnresolvedAsset(
                            object_path=f"groups[{group_idx}].objects[{obj_idx}]",
                            description=_get_object_description(obj),
                            reason="still missing jid before asset selection",
                        )
                    )
        return unresolved

    for obj_idx, obj in enumerate(scene.get("objects", [])):
        if _needs_asset_selection(obj):
            unresolved.append(
                UnresolvedAsset(
                    object_path=f"objects[{obj_idx}]",
                    description=_get_object_description(obj),
                    reason="still missing jid before asset selection",
                )
            )
    return unresolved


def _build_scene_id_lookup(scene: dict[str, Any]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for obj in iter_scene_objects(scene):
        instance_id = get_object_instance_id(obj)
        if not instance_id:
            continue
        for key in ("uid", "id", "jid"):
            raw_value = obj.get(key)
            if isinstance(raw_value, str) and raw_value and raw_value not in lookup:
                lookup[raw_value] = instance_id
    return lookup


def _normalize_object_argument(
    arguments: dict[str, Any],
    preferred_key: str,
    legacy_key: str,
    id_lookup: dict[str, str],
) -> str:
    for key in (preferred_key, legacy_key):
        raw_value = arguments.get(key)
        if isinstance(raw_value, str) and raw_value:
            return id_lookup.get(raw_value, raw_value)
    return ""


def _needs_asset_selection(obj: dict[str, Any]) -> bool:
    jid = obj.get("jid")
    if isinstance(jid, str) and jid not in _PLACEHOLDER_IDS:
        return False
    return True


def _get_object_description(obj: dict[str, Any]) -> str:
    description = obj.get("desc")
    if isinstance(description, str) and description:
        return description
    return "unknown object"


def _find_scene_object_by_id(scene: dict[str, Any], object_id: str) -> dict[str, Any] | None:
    if not object_id:
        return None
    for obj in iter_scene_objects(scene):
        if get_object_instance_id(obj) == object_id:
            return obj
    return None


def _high_level_position_hint(arguments: dict[str, Any]) -> list[float] | None:
    value = arguments.get("position_hint")
    if isinstance(value, list) and len(value) >= 3:
        return [float(value[0]), float(value[1]), float(value[2])]
    return None


def _is_relation_add_fallback_reason(error: str) -> bool:
    normalized = str(error or "").strip().lower()
    return normalized.startswith("no candidate positions generated for relation ") or normalized.startswith(
        "no collision-free in-room candidate found for relation "
    )


def _resolve_free_floor_fallback_position(
    *,
    current_scene: dict[str, Any],
    target_object: dict[str, Any],
    reference_object: dict[str, Any],
    requested_position: list[float],
) -> list[float] | None:
    room_bounds = _room_floor_bounds(current_scene)
    target_id = get_object_instance_id(target_object)
    if not target_id:
        return None
    target_size = _size3(target_object.get("size"))
    target_rotation = _rotation4(target_object.get("rot"))
    reference_pos = _vector3(reference_object.get("pos"))
    if room_bounds is None:
        return [
            round(float(requested_position[0]), 4),
            round(float(requested_position[1]), 4),
            round(float(requested_position[2]), 4),
        ]

    footprint_extent_x, footprint_extent_z = _footprint_axis_extents(target_size, target_rotation)
    min_x, max_x, min_z, max_z = room_bounds
    margin_x = footprint_extent_x / 2.0 + 0.02
    margin_z = footprint_extent_z / 2.0 + 0.02
    if min_x + margin_x > max_x - margin_x or min_z + margin_z > max_z - margin_z:
        return None

    step = max(0.25, min(max(footprint_extent_x, footprint_extent_z) * 0.75, 0.9))
    candidate_xs = _build_floor_fallback_axis_samples(
        requested_value=float(requested_position[0]),
        minimum=min_x + margin_x,
        maximum=max_x - margin_x,
        step=step,
    )
    candidate_zs = _build_floor_fallback_axis_samples(
        requested_value=float(requested_position[2]),
        minimum=min_z + margin_z,
        maximum=max_z - margin_z,
        step=step,
    )

    requested_y = float(requested_position[1])
    candidates: list[list[float]] = []
    for candidate_x in candidate_xs:
        for candidate_z in candidate_zs:
            candidates.append([candidate_x, requested_y, candidate_z])
    candidates = _dedupe_positions(candidates)
    candidates.sort(
        key=lambda candidate: (
            round(math.dist((candidate[0], candidate[2]), (requested_position[0], requested_position[2])), 6),
            round(math.dist((candidate[0], candidate[2]), (reference_pos[0], reference_pos[2])), 6),
        )
    )

    best_position: list[float] | None = None
    best_score: tuple[float, float, float] | None = None
    for candidate in candidates:
        if not _candidate_inside_room(candidate, target_size, room_bounds, target_rotation):
            continue
        overlap_area, min_clearance = _candidate_overlap_metrics(
            scene=current_scene,
            target_id=target_id,
            candidate_position=candidate,
            object_size=target_size,
            candidate_rotation=target_rotation,
        )
        if overlap_area > 1e-6:
            continue
        score = (
            round(math.dist((candidate[0], candidate[2]), (requested_position[0], requested_position[2])), 6),
            round(math.dist((candidate[0], candidate[2]), (reference_pos[0], reference_pos[2])), 6),
            round(-min_clearance, 6),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_position = candidate
    return best_position


def _build_floor_fallback_axis_samples(
    *,
    requested_value: float,
    minimum: float,
    maximum: float,
    step: float,
) -> list[float]:
    if minimum >= maximum:
        return [round((minimum + maximum) / 2.0, 4)]
    values = [requested_value, _clamp(requested_value, minimum, maximum), (minimum + maximum) / 2.0, minimum, maximum]
    current = minimum
    while current <= maximum + 1e-6:
        values.append(current)
        current += step
    return _dedupe_float_values([round(_clamp(float(value), minimum, maximum), 4) for value in values])


def _get_tool_call_size(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[list[float], str]:
    arguments = tool_call.get("arguments", {})
    if tool_call.get("name") == "add_object":
        size = _size3(arguments.get("size"))
        return size, ""

    target_object = _find_scene_object_by_id(current_scene, _extract_target_id(tool_call))
    if target_object is None:
        return [1.0, 1.0, 1.0], f"target object not found for {tool_call.get('name')}"
    return _size3(target_object.get("size")), ""


def _get_tool_call_description(current_scene: dict[str, Any], tool_call: dict[str, Any]) -> str:
    arguments = tool_call.get("arguments", {})
    if tool_call.get("name") == "add_object":
        return str(arguments.get("object_description") or "")
    target_object = _find_scene_object_by_id(current_scene, _extract_target_id(tool_call))
    return _get_object_description(target_object or {})


def _tool_call_position_hint(
    tool_call: dict[str, Any],
    default: list[float] | None = None,
) -> list[float] | None:
    arguments = tool_call.get("arguments", {})
    key = "position" if tool_call.get("name") == "add_object" else "new_position"
    value = arguments.get(key)
    if isinstance(value, list) and len(value) >= 3:
        return [float(value[0]), float(value[1]), float(value[2])]
    if default is None:
        return None
    return [float(default[0]), float(default[1]), float(default[2])]


def _normalize_region_hint(value: Any) -> str:
    if not isinstance(value, str):
        return "center"
    normalized = value.strip().lower()
    return normalized if normalized in _REGION_HINTS else "center"


def _build_support_region_hint_position(
    *,
    support_object: dict[str, Any],
    object_size: list[float],
    region_hint: str,
) -> list[float]:
    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    support_top_y = support_pos[1] + support_size[1]
    support_forward, support_right = _reference_relation_axes(support_object)
    max_offset_x = max((support_size[0] - object_size[0]) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)
    max_offset_z = max((support_size[2] - object_size[2]) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)

    dx = 0.0
    dz = 0.0
    if region_hint == "left":
        dx = -max_offset_x
    elif region_hint == "right":
        dx = max_offset_x
    elif region_hint in {"front", "front_half"}:
        dz = max_offset_z
    elif region_hint in {"back", "back_half"}:
        dz = -max_offset_z
    return _support_local_position(
        support_pos=support_pos,
        support_right=support_right,
        support_forward=support_forward,
        right_offset=dx,
        forward_offset=dz,
        y_value=support_top_y,
    )


def _resolve_relation_position(
    *,
    current_scene: dict[str, Any],
    target_object: dict[str, Any],
    reference_object: dict[str, Any],
    relation: str,
    arguments: dict[str, Any],
) -> tuple[list[float] | None, str]:
    target_id = get_object_instance_id(target_object)
    if not target_id:
        return None, "target object is missing uid"
    target_size = _size3(target_object.get("size"))
    target_pos = _vector3(target_object.get("pos"))
    target_rotation = _rotation4(target_object.get("rot"))
    reference_size = _size3(reference_object.get("size"))
    reference_pos = _vector3(reference_object.get("pos"))
    reference_forward, reference_right = _reference_relation_axes(reference_object)
    position_hint = _high_level_position_hint(arguments)
    if "region_hint" in arguments:
        return None, "relation tools no longer support region_hint; use semantic distance_band instead"
    distance_hint, error = _normalize_relation_distance_hint(
        relation=relation,
        value=arguments.get("distance_band"),
    )
    if distance_hint is None:
        return None, error
    distance_band = _resolve_relation_gap_band(
        current_scene=current_scene,
        relation=relation,
        target_size=target_size,
        reference_size=reference_size,
        distance_hint=distance_hint,
    )
    near_distance_limit = _relation_near_distance_limit(current_scene)
    relaxed_near_distance_limit = _relation_relaxed_near_distance_limit(current_scene)
    room_bounds = _room_floor_bounds(current_scene)

    candidate_positions = _build_relation_candidate_positions(
        relation=relation,
        target_size=target_size,
        target_pos=target_pos,
        reference_size=reference_size,
        reference_pos=reference_pos,
        reference_forward=reference_forward,
        reference_right=reference_right,
        target_rotation=target_rotation,
        distance_band=distance_band,
        position_hint=position_hint,
        room_bounds=room_bounds,
    )
    if not candidate_positions:
        return None, f"no candidate positions generated for relation {relation}"

    best_strict_position: list[float] | None = None
    best_strict_score: tuple[float, float, float] | None = None
    best_relaxed_position: list[float] | None = None
    best_relaxed_score: tuple[float, float, float, float] | None = None
    for candidate in candidate_positions:
        room_violation = 0 if _candidate_inside_room(
            candidate,
            target_size,
            room_bounds,
            target_rotation,
        ) else 1
        overlap_area, min_clearance = _candidate_overlap_metrics(
            scene=current_scene,
            target_id=target_id,
            candidate_position=candidate,
            object_size=target_size,
            candidate_rotation=target_rotation,
        )
        relation_deviation = _candidate_relation_deviation(
            candidate,
            reference_pos,
            reference_forward,
            reference_right,
            relation,
            near_distance_limit=near_distance_limit,
        )
        if room_violation != 0 or overlap_area > 1e-6:
            continue
        request_penalty = 0.0
        if position_hint is not None:
            request_penalty = math.dist((candidate[0], candidate[2]), (position_hint[0], position_hint[2]))
        displacement_penalty = math.dist((candidate[0], candidate[2]), (target_pos[0], target_pos[2]))
        base_score = (
            round(request_penalty, 6),
            round(displacement_penalty - min_clearance * 0.01, 6),
            round(-min_clearance, 6),
        )
        if relation_deviation <= 1e-6:
            if best_strict_score is None or base_score < best_strict_score:
                best_strict_score = base_score
                best_strict_position = candidate
            continue
        if relation_deviation <= _relation_relaxed_deviation_limit(
            relation,
            near_distance_limit=near_distance_limit,
            relaxed_near_distance_limit=relaxed_near_distance_limit,
        ):
            relaxed_score = (
                round(relation_deviation, 6),
                *base_score,
            )
            if best_relaxed_score is None or relaxed_score < best_relaxed_score:
                best_relaxed_score = relaxed_score
                best_relaxed_position = candidate
    if best_strict_position is not None:
        return best_strict_position, ""
    if best_relaxed_position is not None:
        return best_relaxed_position, ""
    if not candidate_positions:
        return None, f"no collision-free in-room candidate found for relation {relation}"
    return None, f"no collision-free in-room candidate found for relation {relation}"


def _build_relation_candidate_positions(
    *,
    relation: str,
    target_size: list[float],
    target_pos: list[float],
    reference_size: list[float],
    reference_pos: list[float],
    reference_forward: tuple[float, float],
    reference_right: tuple[float, float],
    target_rotation: list[float],
    distance_band: tuple[float, float],
    position_hint: list[float] | None,
    room_bounds: tuple[float, float, float, float] | None,
) -> list[list[float]]:
    min_gap, max_gap = distance_band
    gap_values = _build_relation_gap_values(min_gap, max_gap)
    candidates: list[list[float]] = []

    if relation in {"front_of", "behind"}:
        axis_offsets = _build_relation_axis_offsets(
            target_offset=_project_relation_offset(target_pos, reference_pos, reference_right),
            reference_extent=reference_size[0],
            target_extent=target_size[0],
            position_hint_offset=(
                _project_relation_offset(position_hint, reference_pos, reference_right)
                if position_hint is not None
                else None
            ),
        )
        direction = 1.0 if relation == "front_of" else -1.0
        for gap in gap_values:
            distance = direction * (
                reference_size[2] / 2.0 + target_size[2] / 2.0 + max(gap, 0.05)
            )
            base_x = reference_pos[0] + reference_forward[0] * distance
            base_z = reference_pos[2] + reference_forward[1] * distance
            for lateral_offset in axis_offsets:
                x_coord = base_x + reference_right[0] * lateral_offset
                z_coord = base_z + reference_right[1] * lateral_offset
                candidates.append([round(x_coord, 4), round(target_pos[1], 4), round(z_coord, 4)])
    elif relation in {"left_of", "right_of"}:
        axis_offsets = _build_relation_axis_offsets(
            target_offset=_project_relation_offset(target_pos, reference_pos, reference_forward),
            reference_extent=reference_size[2],
            target_extent=target_size[2],
            position_hint_offset=(
                _project_relation_offset(position_hint, reference_pos, reference_forward)
                if position_hint is not None
                else None
            ),
        )
        direction = -1.0 if relation == "left_of" else 1.0
        for gap in gap_values:
            distance = direction * (
                reference_size[0] / 2.0 + target_size[0] / 2.0 + max(gap, 0.05)
            )
            base_x = reference_pos[0] + reference_right[0] * distance
            base_z = reference_pos[2] + reference_right[1] * distance
            for lateral_offset in axis_offsets:
                x_coord = base_x + reference_forward[0] * lateral_offset
                z_coord = base_z + reference_forward[1] * lateral_offset
                candidates.append([round(x_coord, 4), round(target_pos[1], 4), round(z_coord, 4)])
    else:
        candidates.extend(
            _build_near_candidate_positions(
                target_size=target_size,
                target_pos=target_pos,
                reference_size=reference_size,
                reference_pos=reference_pos,
                reference_forward=reference_forward,
                reference_right=reference_right,
                gap_values=gap_values,
                position_hint=position_hint,
            )
        )

    candidates.append([round(target_pos[0], 4), round(target_pos[1], 4), round(target_pos[2], 4)])
    if position_hint is not None:
        candidates.append([round(position_hint[0], 4), round(target_pos[1], 4), round(position_hint[2], 4)])
    deduped = _dedupe_positions(candidates)
    if room_bounds is None:
        return deduped
    return [
        _clamp_candidate_to_room(candidate, target_size, room_bounds, target_rotation)
        for candidate in deduped
    ]


def _build_relation_axis_offsets(
    *,
    target_offset: float,
    reference_extent: float,
    target_extent: float,
    position_hint_offset: float | None,
) -> list[float]:
    span = max(reference_extent / 2.0 - target_extent / 4.0, 0.0)
    values = [
        0.0,
        target_offset,
        -span,
        span,
        -span * 0.75,
        span * 0.75,
        -span * 0.5,
        span * 0.5,
        -span * 0.25,
        span * 0.25,
    ]
    if position_hint_offset is not None:
        values.insert(0, position_hint_offset)
    return _dedupe_float_values(values)


def _build_near_candidate_positions(
    *,
    target_size: list[float],
    target_pos: list[float],
    reference_size: list[float],
    reference_pos: list[float],
    reference_forward: tuple[float, float],
    reference_right: tuple[float, float],
    gap_values: list[float],
    position_hint: list[float] | None,
) -> list[list[float]]:
    candidates: list[list[float]] = []
    directions = ["front", "right", "left", "back"]
    for gap in gap_values:
        x_distance = reference_size[0] / 2.0 + target_size[0] / 2.0 + max(gap, 0.05)
        z_distance = reference_size[2] / 2.0 + target_size[2] / 2.0 + max(gap, 0.05)
        for direction in directions:
            if direction == "front":
                candidates.append([
                    reference_pos[0] + reference_forward[0] * z_distance,
                    target_pos[1],
                    reference_pos[2] + reference_forward[1] * z_distance,
                ])
            elif direction == "back":
                candidates.append([
                    reference_pos[0] - reference_forward[0] * z_distance,
                    target_pos[1],
                    reference_pos[2] - reference_forward[1] * z_distance,
                ])
            elif direction == "left":
                candidates.append([
                    reference_pos[0] - reference_right[0] * x_distance,
                    target_pos[1],
                    reference_pos[2] - reference_right[1] * x_distance,
                ])
            else:
                candidates.append([
                    reference_pos[0] + reference_right[0] * x_distance,
                    target_pos[1],
                    reference_pos[2] + reference_right[1] * x_distance,
                ])
        diagonal_scales = [1.0, 0.75]
        diagonal_vectors = [
            (
                reference_forward[0] * z_distance + reference_right[0] * x_distance,
                reference_forward[1] * z_distance + reference_right[1] * x_distance,
            ),
            (
                reference_forward[0] * z_distance - reference_right[0] * x_distance,
                reference_forward[1] * z_distance - reference_right[1] * x_distance,
            ),
            (
                -reference_forward[0] * z_distance + reference_right[0] * x_distance,
                -reference_forward[1] * z_distance + reference_right[1] * x_distance,
            ),
            (
                -reference_forward[0] * z_distance - reference_right[0] * x_distance,
                -reference_forward[1] * z_distance - reference_right[1] * x_distance,
            ),
        ]
        for scale in diagonal_scales:
            for vector_x, vector_z in diagonal_vectors:
                candidates.append([
                    reference_pos[0] + vector_x * scale,
                    target_pos[1],
                    reference_pos[2] + vector_z * scale,
                ])
    if position_hint is not None:
        candidates.insert(0, [position_hint[0], target_pos[1], position_hint[2]])
    return [[round(item[0], 4), round(item[1], 4), round(item[2], 4)] for item in candidates]


def _build_relation_gap_values(min_gap: float, max_gap: float) -> list[float]:
    gap_span = max(max_gap - min_gap, 0.0)
    midpoint = (min_gap + max_gap) / 2.0
    return _dedupe_float_values(
        [
            min_gap,
            midpoint,
            max_gap,
            max(min_gap - min(gap_span * 0.25, 0.15), 0.0),
            min_gap + gap_span * 0.25,
            min_gap + gap_span * 0.75,
            max_gap + min(max(gap_span * 0.5, 0.1), 0.35),
        ]
    )


def _candidate_overlap_metrics(
    *,
    scene: dict[str, Any],
    target_id: str,
    candidate_position: list[float],
    object_size: list[float],
    candidate_rotation: list[float],
    ignore_ids: set[str] | None = None,
) -> tuple[float, float]:
    ignored = ignore_ids or set()
    candidate_footprint = _build_object_footprint(
        candidate_position,
        object_size,
        candidate_rotation,
    )
    candidate_min_y = candidate_position[1]
    candidate_max_y = candidate_position[1] + object_size[1]
    total_overlap_area = 0.0
    min_clearance = math.inf
    for obj in iter_scene_objects(scene):
        object_id = get_object_instance_id(obj)
        if object_id == target_id or object_id in ignored:
            continue
        obj_pos = _vector3(obj.get("pos"))
        obj_size = _size3(obj.get("size"))
        obj_min_y = obj_pos[1]
        obj_max_y = obj_pos[1] + obj_size[1]
        if _interval_overlap(candidate_min_y, candidate_max_y, obj_min_y, obj_max_y) <= 1e-6:
            continue
        footprint = _scene_object_footprint(obj)
        total_overlap_area += _footprint_overlap_area(candidate_footprint, footprint)
        min_clearance = min(
            min_clearance,
            _footprint_clearance(candidate_footprint, footprint),
        )
    if math.isinf(min_clearance):
        min_clearance = 10.0
    return round(total_overlap_area, 6), round(min_clearance, 6)


def _normalize_relation_distance_hint(
    *,
    relation: str,
    value: Any,
) -> tuple[str | None, str]:
    if value is None:
        return "near", ""
    if not isinstance(value, str):
        return None, "relation distance_band must be the semantic string 'near' or 'far'"
    normalized = value.strip().lower()
    if normalized not in _RELATION_DISTANCE_HINTS:
        return None, "relation distance_band must be the semantic string 'near' or 'far'"
    if relation == "near" and normalized != "near":
        return None, "relation='near' cannot be combined with distance_band='far'"
    return normalized, ""


def _resolve_relation_gap_band(
    *,
    current_scene: dict[str, Any],
    relation: str,
    target_size: list[float],
    reference_size: list[float],
    distance_hint: str,
) -> tuple[float, float]:
    room_scale = _relation_room_scale(current_scene)
    primary_clearance = _relation_primary_clearance_distance(
        relation=relation,
        target_size=target_size,
        reference_size=reference_size,
    )
    if distance_hint == "far":
        center_min = room_scale * _RELATION_FAR_RATIO
        center_max = max(center_min + max(room_scale * 0.2, 0.4), room_scale * 0.8)
    else:
        center_min = 0.0
        center_max = room_scale * _RELATION_NEAR_RATIO
    min_gap = max(center_min - primary_clearance, 0.05)
    max_gap = max(center_max - primary_clearance, min_gap)
    return round(min_gap, 4), round(max_gap, 4)


def _relation_primary_clearance_distance(
    *,
    relation: str,
    target_size: list[float],
    reference_size: list[float],
) -> float:
    if relation in {"front_of", "behind"}:
        return reference_size[2] / 2.0 + target_size[2] / 2.0
    if relation in {"left_of", "right_of"}:
        return reference_size[0] / 2.0 + target_size[0] / 2.0
    return min(
        reference_size[0] / 2.0 + target_size[0] / 2.0,
        reference_size[2] / 2.0 + target_size[2] / 2.0,
    )


def _relation_room_scale(scene: dict[str, Any]) -> float:
    room_context = build_room_context(scene)
    if room_context is not None:
        return max(room_context.scale, 1e-6)
    room_bounds = _room_floor_bounds(scene)
    if room_bounds is None:
        return 4.0
    min_x, max_x, min_z, max_z = room_bounds
    return max(min(max_x - min_x, max_z - min_z), 1e-6)


def _relation_near_distance_limit(scene: dict[str, Any]) -> float:
    return _relation_room_scale(scene) * _RELATION_NEAR_RATIO


def _relation_relaxed_near_distance_limit(scene: dict[str, Any]) -> float:
    return _relation_room_scale(scene) * _RELATION_FAR_RATIO


def _candidate_satisfies_relation(
    candidate_position: list[float],
    reference_position: list[float],
    reference_forward: tuple[float, float],
    reference_right: tuple[float, float],
    relation: str,
    near_distance_limit: float,
) -> bool:
    return _candidate_relation_deviation(
        candidate_position,
        reference_position,
        reference_forward,
        reference_right,
        relation,
        near_distance_limit=near_distance_limit,
    ) <= 1e-6


def _candidate_relation_deviation(
    candidate_position: list[float],
    reference_position: list[float],
    reference_forward: tuple[float, float],
    reference_right: tuple[float, float],
    relation: str,
    near_distance_limit: float,
) -> float:
    tolerance = _RELATION_DIRECTIONAL_TOLERANCE
    offset_x = candidate_position[0] - reference_position[0]
    offset_z = candidate_position[2] - reference_position[2]
    forward_projection = offset_x * reference_forward[0] + offset_z * reference_forward[1]
    right_projection = offset_x * reference_right[0] + offset_z * reference_right[1]
    if relation == "front_of":
        return max(tolerance - forward_projection, 0.0)
    if relation == "behind":
        return max(tolerance + forward_projection, 0.0)
    if relation == "left_of":
        return max(tolerance + right_projection, 0.0)
    if relation == "right_of":
        return max(tolerance - right_projection, 0.0)
    if relation == "near":
        return max(
            math.dist(
                (candidate_position[0], candidate_position[2]),
                (reference_position[0], reference_position[2]),
            ) - near_distance_limit,
            0.0,
        )
    return math.inf


def _relation_relaxed_deviation_limit(
    relation: str,
    *,
    near_distance_limit: float,
    relaxed_near_distance_limit: float,
) -> float:
    if relation == "near":
        return max(relaxed_near_distance_limit - near_distance_limit, 0.0)
    return _RELATION_RELAXED_DIRECTIONAL_DEVIATION


def _room_floor_bounds(scene: dict[str, Any]) -> tuple[float, float, float, float] | None:
    room_envelope = scene.get("room_envelope", {})
    bounds_bottom = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    if not isinstance(bounds_bottom, list) or len(bounds_bottom) < 3:
        return None
    xs = [float(point[0]) for point in bounds_bottom if isinstance(point, list) and len(point) >= 3]
    zs = [float(point[2]) for point in bounds_bottom if isinstance(point, list) and len(point) >= 3]
    if not xs or not zs:
        return None
    return min(xs), max(xs), min(zs), max(zs)


def _candidate_inside_room(
    candidate_position: list[float],
    object_size: list[float],
    room_bounds: tuple[float, float, float, float] | None,
    object_rotation: list[float],
) -> bool:
    if room_bounds is None:
        return True
    min_x, max_x, min_z, max_z = room_bounds
    candidate_footprint = _build_object_footprint(candidate_position, object_size, object_rotation)
    return all(
        min_x - 1e-6 <= point[0] <= max_x + 1e-6
        and min_z - 1e-6 <= point[1] <= max_z + 1e-6
        for point in candidate_footprint
    )


def _clamp_candidate_to_room(
    candidate_position: list[float],
    object_size: list[float],
    room_bounds: tuple[float, float, float, float],
    object_rotation: list[float],
) -> list[float]:
    min_x, max_x, min_z, max_z = room_bounds
    candidate_footprint = _build_object_footprint(candidate_position, object_size, object_rotation)
    footprint_min_x, footprint_max_x, footprint_min_z, footprint_max_z = _footprint_bounds(candidate_footprint)
    shift_x = 0.0
    shift_z = 0.0
    if footprint_min_x < min_x:
        shift_x = min_x - footprint_min_x
    elif footprint_max_x > max_x:
        shift_x = max_x - footprint_max_x
    if footprint_min_z < min_z:
        shift_z = min_z - footprint_min_z
    elif footprint_max_z > max_z:
        shift_z = max_z - footprint_max_z
    return [
        round(candidate_position[0] + shift_x, 4),
        round(candidate_position[1], 4),
        round(candidate_position[2] + shift_z, 4),
    ]


def _dedupe_positions(values: list[list[float]]) -> list[list[float]]:
    deduped: list[list[float]] = []
    seen: set[tuple[float, float, float]] = set()
    for value in values:
        if len(value) < 3:
            continue
        key = (round(float(value[0]), 4), round(float(value[1]), 4), round(float(value[2]), 4))
        if key in seen:
            continue
        seen.add(key)
        deduped.append([key[0], key[1], key[2]])
    return deduped


def _tool_call_rotation(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> list[float]:
    arguments = tool_call.get("arguments", {})
    if not isinstance(arguments, dict):
        return [0.0, 0.0, 0.0, 1.0]
    rotation_key = "rotation" if tool_call.get("name") == "add_object" else "new_rotation"
    if rotation_key in arguments:
        return _rotation4(arguments.get(rotation_key))
    target_object = _find_scene_object_by_id(current_scene, _extract_target_id(tool_call))
    if target_object is None:
        return [0.0, 0.0, 0.0, 1.0]
    return _rotation4(target_object.get("rot"))


def _scene_object_footprint(obj: dict[str, Any]) -> list[tuple[float, float]]:
    return _build_object_footprint(
        _vector3(obj.get("pos")),
        _size3(obj.get("size")),
        _rotation4(obj.get("rot")),
    )


def _build_object_footprint(
    position: list[float],
    object_size: list[float],
    rotation: list[float],
) -> list[tuple[float, float]]:
    return build_footprint(
        position[0],
        position[2],
        object_size[0],
        object_size[2],
        extract_yaw(rotation),
    )


def _footprint_bounds(
    footprint: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    xs = [point[0] for point in footprint]
    zs = [point[1] for point in footprint]
    return min(xs), max(xs), min(zs), max(zs)


def _polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    area = 0.0
    for index, point in enumerate(points):
        next_point = points[(index + 1) % len(points)]
        area += point[0] * next_point[1] - next_point[0] * point[1]
    return abs(area) / 2.0


def _polygon_intersection(
    polygon_a: list[tuple[float, float]],
    polygon_b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for point in polygon_a:
        if _point_in_convex_polygon(point, polygon_b):
            points.append(point)
    for point in polygon_b:
        if _point_in_convex_polygon(point, polygon_a):
            points.append(point)

    for index_a, start_a in enumerate(polygon_a):
        end_a = polygon_a[(index_a + 1) % len(polygon_a)]
        for index_b, start_b in enumerate(polygon_b):
            end_b = polygon_b[(index_b + 1) % len(polygon_b)]
            intersection = _segment_intersection(start_a, end_a, start_b, end_b)
            if intersection is not None:
                points.append(intersection)

    points = _dedupe_polygon_points(points)
    if len(points) < 3:
        return []
    center_x = sum(point[0] for point in points) / len(points)
    center_z = sum(point[1] for point in points) / len(points)
    return sorted(points, key=lambda point: math.atan2(point[1] - center_z, point[0] - center_x))


def _dedupe_polygon_points(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    seen: set[tuple[float, float]] = set()
    output: list[tuple[float, float]] = []
    for point in points:
        rounded = (round(point[0], 6), round(point[1], 6))
        if rounded in seen:
            continue
        seen.add(rounded)
        output.append((float(point[0]), float(point[1])))
    return output


def _point_in_convex_polygon(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
    tolerance: float = 1e-8,
) -> bool:
    if len(polygon) < 3:
        return False
    sign = 0
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        cross_value = _cross2d(
            (end[0] - start[0], end[1] - start[1]),
            (point[0] - start[0], point[1] - start[1]),
        )
        if abs(cross_value) <= tolerance:
            continue
        current_sign = 1 if cross_value > 0.0 else -1
        if sign == 0:
            sign = current_sign
            continue
        if current_sign != sign:
            return False
    return True


def _segment_intersection(
    start_a: tuple[float, float],
    end_a: tuple[float, float],
    start_b: tuple[float, float],
    end_b: tuple[float, float],
    tolerance: float = 1e-8,
) -> tuple[float, float] | None:
    vector_a = (end_a[0] - start_a[0], end_a[1] - start_a[1])
    vector_b = (end_b[0] - start_b[0], end_b[1] - start_b[1])
    delta = (start_b[0] - start_a[0], start_b[1] - start_a[1])
    denominator = _cross2d(vector_a, vector_b)
    if abs(denominator) <= tolerance:
        if abs(_cross2d(delta, vector_a)) > tolerance:
            return None
        for point in (start_a, end_a, start_b, end_b):
            if _point_on_segment(point, start_a, end_a) and _point_on_segment(point, start_b, end_b):
                return point
        return None

    factor_a = _cross2d(delta, vector_b) / denominator
    factor_b = _cross2d(delta, vector_a) / denominator
    if -tolerance <= factor_a <= 1.0 + tolerance and -tolerance <= factor_b <= 1.0 + tolerance:
        return (
            start_a[0] + factor_a * vector_a[0],
            start_a[1] + factor_a * vector_a[1],
        )
    return None


def _point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    tolerance: float = 1e-8,
) -> bool:
    if abs(_cross2d((end[0] - start[0], end[1] - start[1]), (point[0] - start[0], point[1] - start[1]))) > tolerance:
        return False
    return (
        min(start[0], end[0]) - tolerance <= point[0] <= max(start[0], end[0]) + tolerance
        and min(start[1], end[1]) - tolerance <= point[1] <= max(start[1], end[1]) + tolerance
    )


def _point_to_polygon_distance(
    point: tuple[float, float],
    polygon: list[tuple[float, float]],
) -> float:
    if _point_in_convex_polygon(point, polygon):
        return 0.0
    min_distance = math.inf
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        min_distance = min(min_distance, _point_to_segment_distance(point, start, end))
    if math.isinf(min_distance):
        return 0.0
    return min_distance


def _point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    segment = (end[0] - start[0], end[1] - start[1])
    length_sq = segment[0] * segment[0] + segment[1] * segment[1]
    if length_sq <= 1e-8:
        return math.dist(point, start)
    projection = (
        (point[0] - start[0]) * segment[0]
        + (point[1] - start[1]) * segment[1]
    ) / length_sq
    projection = _clamp(projection, 0.0, 1.0)
    closest = (start[0] + projection * segment[0], start[1] + projection * segment[1])
    return math.dist(point, closest)


def _cross2d(vector_a: tuple[float, float], vector_b: tuple[float, float]) -> float:
    return vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0]


def _footprint_overlap_area(
    candidate_footprint: list[tuple[float, float]],
    footprint: list[tuple[float, float]],
) -> float:
    intersection = _polygon_intersection(candidate_footprint, footprint)
    return round(_polygon_area(intersection), 6)


def _footprint_clearance(
    candidate_footprint: list[tuple[float, float]],
    footprint: list[tuple[float, float]],
) -> float:
    if _footprint_overlap_area(candidate_footprint, footprint) > 1e-6:
        return 0.0
    min_distance = math.inf
    for point in candidate_footprint:
        min_distance = min(min_distance, _point_to_polygon_distance(point, footprint))
    for point in footprint:
        min_distance = min(min_distance, _point_to_polygon_distance(point, candidate_footprint))
    if math.isinf(min_distance):
        return 0.0
    return min_distance


def _select_target_wall(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
) -> tuple[dict[str, Any] | None, str]:
    candidates, error = _rank_target_walls(current_scene, tool_call)
    if not candidates:
        return None, error
    return candidates[0], ""


def _rank_target_walls(
    current_scene: dict[str, Any],
    tool_call: dict[str, Any],
    *,
    allow_direction_fallback: bool = False,
    preferred_wall_id: str = "",
) -> tuple[list[dict[str, Any]], str]:
    arguments = tool_call.get("arguments", {})
    requested_wall_id = str(arguments.get("wall_id") or "").strip()
    requested_direction = str(arguments.get("wall_direction") or "").strip().lower()
    requested_position = _tool_call_position_hint(tool_call)

    candidates: list[dict[str, Any]] = []
    for raw_wall in current_scene.get("walls", []):
        wall = _normalize_wall(raw_wall)
        if wall is None:
            continue
        if requested_wall_id and wall["id"] != requested_wall_id:
            continue
        if requested_direction and not allow_direction_fallback and wall["direction"].lower() != requested_direction:
            continue
        candidates.append(wall)

    if not candidates and requested_wall_id:
        return [], f"wall_id not found: {requested_wall_id}"
    if not candidates and requested_direction and not allow_direction_fallback:
        return [], f"wall_direction not found: {requested_direction}"
    if not candidates:
        for raw_wall in current_scene.get("walls", []):
            wall = _normalize_wall(raw_wall)
            if wall is not None:
                candidates.append(wall)
    if not candidates:
        return [], "no valid walls available"

    def wall_rank_score(wall: dict[str, Any]) -> tuple[int, int, float, float]:
        preferred_penalty = 0 if preferred_wall_id and wall["id"] == preferred_wall_id else 1
        direction_penalty = 0 if requested_direction and wall["direction"].lower() == requested_direction else (0 if not requested_direction else 1)
        center_x = (wall["start"][0] + wall["end"][0]) / 2.0
        center_z = (wall["start"][1] + wall["end"][1]) / 2.0
        distance_score = (
            math.dist((requested_position[0], requested_position[2]), (center_x, center_z))
            if requested_position is not None
            else 0.0
        )
        return (preferred_penalty, direction_penalty, round(distance_score, 6), -round(wall["width"], 6))

    candidates.sort(key=wall_rank_score)
    return candidates, ""


def _wall_mount_overlap_score(
    scene: dict[str, Any],
    wall: dict[str, Any],
    offset: float,
    bottom_y: float,
    object_size: list[float],
    target_id: str,
) -> float:
    score = 0.0
    for obj in iter_scene_objects(scene):
        object_id = get_object_instance_id(obj)
        if object_id == target_id:
            continue
        placement = obj.get("placement", {})
        if not isinstance(placement, dict):
            continue
        placed_wall_id = str(placement.get("wall_id") or "").strip()
        placed_direction = str(placement.get("wall_direction") or "").strip().lower()
        if placed_wall_id and placed_wall_id != wall["id"]:
            continue
        if not placed_wall_id and placed_direction and placed_direction != wall["direction"].lower():
            continue
        if not placed_wall_id and not placed_direction:
            continue

        obj_pos = _vector3(obj.get("pos"))
        obj_size = _size3(obj.get("size"))
        other_offset = _project_point_onto_wall_tangent(wall, obj_pos)
        overlap_along_wall = _interval_overlap(
            offset - object_size[0] / 2.0,
            offset + object_size[0] / 2.0,
            other_offset - obj_size[0] / 2.0,
            other_offset + obj_size[0] / 2.0,
        )
        overlap_vertical = _interval_overlap(
            bottom_y,
            bottom_y + object_size[1],
            obj_pos[1],
            obj_pos[1] + obj_size[1],
        )
        if overlap_along_wall > 0.0 and overlap_vertical > 0.0:
            score += overlap_along_wall * overlap_vertical
    return score


def _project_point_onto_wall_tangent(wall: dict[str, Any], position: list[float]) -> float:
    tangent = _normalize_vec2((wall["end"][0] - wall["start"][0], wall["end"][1] - wall["start"][1]))
    if tangent is None:
        return 0.0
    center_x = (wall["start"][0] + wall["end"][0]) / 2.0
    center_z = (wall["start"][1] + wall["end"][1]) / 2.0
    return (position[0] - center_x) * tangent[0] + (position[2] - center_z) * tangent[1]


def _default_wall_mount_bottom_y(
    description: str,
    object_height: float,
    floor_y: float,
    ceiling_y: float,
) -> float:
    normalized = description.lower()
    if "wall shelf" in normalized or "wall cabinet" in normalized or "media console" in normalized:
        preferred = floor_y + 1.15
    elif "tv" in normalized or "television" in normalized:
        preferred = floor_y + 1.1
    elif any(token in normalized for token in ("mirror", "picture", "frame", "art")):
        preferred = floor_y + max(1.45 - object_height / 2.0, 0.55)
    else:
        preferred = floor_y + 1.25
    return _clamp(preferred, floor_y + 0.2, max(ceiling_y - object_height - 0.05, floor_y + 0.2))


def _normalize_wall(raw_wall: Any) -> dict[str, Any] | None:
    if not isinstance(raw_wall, dict):
        return None
    wall_id = str(raw_wall.get("id") or "").strip()
    direction = str(raw_wall.get("direction") or "").strip().lower()
    segment = raw_wall.get("segment")
    outward_normal = raw_wall.get("outward_normal")
    if not wall_id or not direction or not isinstance(segment, list) or len(segment) < 2:
        return None
    start = _segment_point(segment[0])
    end = _segment_point(segment[1])
    if start is None or end is None:
        return None
    normal = _vec2(outward_normal)
    if normal is None:
        return None
    width = math.dist(start, end)
    if width <= 1e-6:
        return None
    return {
        "id": wall_id,
        "direction": direction,
        "start": start,
        "end": end,
        "outward_normal": normal,
        "width": width,
    }


def _room_vertical_bounds(scene: dict[str, Any]) -> tuple[float, float]:
    room_envelope = scene.get("room_envelope", {})
    bounds_bottom = room_envelope.get("bounds_bottom", scene.get("bounds_bottom", []))
    bounds_top = room_envelope.get("bounds_top", scene.get("bounds_top", []))
    floor_y = 0.0
    ceiling_y = 2.6
    if isinstance(bounds_bottom, list) and bounds_bottom:
        floor_y = min(float(point[1]) for point in bounds_bottom if isinstance(point, list) and len(point) >= 2)
    if isinstance(bounds_top, list) and bounds_top:
        ceiling_y = max(float(point[1]) for point in bounds_top if isinstance(point, list) and len(point) >= 2)
    return floor_y, max(ceiling_y, floor_y + 2.0)


def _normalize_height_band(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    lower = float(value[0])
    upper = float(value[1])
    if upper < lower:
        lower, upper = upper, lower
    return lower, upper


def _normalize_clearance_min(value: Any) -> float:
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return 0.03


def _vector3(value: Any) -> list[float]:
    if not isinstance(value, list) or len(value) < 3:
        return [0.0, 0.0, 0.0]
    return [float(value[0]), float(value[1]), float(value[2])]


def _size3(value: Any) -> list[float]:
    raw = _vector3(value)
    return [max(raw[0], 0.01), max(raw[1], 0.01), max(raw[2], 0.01)]


def _rotation4(value: Any) -> list[float]:
    if isinstance(value, list) and len(value) >= 4:
        return [float(value[0]), float(value[1]), float(value[2]), float(value[3])]
    return [0.0, 0.0, 0.0, 1.0]


def _reference_relation_axes(
    reference_object: dict[str, Any],
) -> tuple[tuple[float, float], tuple[float, float]]:
    rotation = reference_object.get("rot")
    forward = _quat_rotate_xz(rotation, (0.0, 0.0, 1.0))
    right = _quat_rotate_xz(rotation, (1.0, 0.0, 0.0))
    normalized_forward = _normalize_vec2((forward[0], forward[1]))
    normalized_right = _normalize_vec2((right[0], right[1]))
    if normalized_forward is None or normalized_right is None:
        return (0.0, 1.0), (1.0, 0.0)
    return normalized_forward, normalized_right


def _project_position_onto_support_axes(
    *,
    position: list[float],
    support_pos: list[float],
    support_right: tuple[float, float],
    support_forward: tuple[float, float],
) -> tuple[float, float]:
    delta_x = float(position[0]) - float(support_pos[0])
    delta_z = float(position[2]) - float(support_pos[2])
    return (
        delta_x * support_right[0] + delta_z * support_right[1],
        delta_x * support_forward[0] + delta_z * support_forward[1],
    )


def _support_local_position(
    *,
    support_pos: list[float],
    support_right: tuple[float, float],
    support_forward: tuple[float, float],
    right_offset: float,
    forward_offset: float,
    y_value: float,
) -> list[float]:
    return [
        round(
            float(support_pos[0])
            + float(support_right[0]) * float(right_offset)
            + float(support_forward[0]) * float(forward_offset),
            4,
        ),
        round(float(y_value), 4),
        round(
            float(support_pos[2])
            + float(support_right[1]) * float(right_offset)
            + float(support_forward[1]) * float(forward_offset),
            4,
        ),
    ]


def _project_relation_offset(
    position: list[float] | None,
    reference_position: list[float],
    axis: tuple[float, float],
) -> float:
    if position is None:
        return 0.0
    return (
        (position[0] - reference_position[0]) * axis[0]
        + (position[2] - reference_position[2]) * axis[1]
    )


def _quat_rotate_xz(
    rotation: Any,
    vector: tuple[float, float, float],
) -> tuple[float, float]:
    if not isinstance(rotation, list) or len(rotation) != 4:
        return vector[0], vector[2]
    x_value = float(rotation[0])
    y_value = float(rotation[1])
    z_value = float(rotation[2])
    w_value = float(rotation[3])
    vx, vy, vz = vector
    tx = 2.0 * (y_value * vz - z_value * vy)
    ty = 2.0 * (z_value * vx - x_value * vz)
    tz = 2.0 * (x_value * vy - y_value * vx)
    rotated_x = vx + w_value * tx + (y_value * tz - z_value * ty)
    rotated_z = vz + w_value * tz + (x_value * ty - y_value * tx)
    return rotated_x, rotated_z


def _build_under_support_region_hint_position(
    *,
    current_scene: dict[str, Any],
    support_object: dict[str, Any],
    object_size: list[float],
    region_hint: str,
) -> list[float]:
    floor_y, _ = _room_vertical_bounds(current_scene)
    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    support_forward, support_right = _reference_relation_axes(support_object)
    max_offset_x = max((support_size[0] - object_size[0]) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)
    max_offset_z = max((support_size[2] - object_size[2]) / 2.0 - _SUPPORT_SURFACE_MARGIN, 0.0)

    dx = 0.0
    dz = 0.0
    if region_hint == "left":
        dx = -max_offset_x
    elif region_hint == "right":
        dx = max_offset_x
    elif region_hint in {"front", "front_half"}:
        dz = max_offset_z
    elif region_hint in {"back", "back_half"}:
        dz = -max_offset_z
    return _support_local_position(
        support_pos=support_pos,
        support_right=support_right,
        support_forward=support_forward,
        right_offset=dx,
        forward_offset=dz,
        y_value=floor_y,
    )


def _load_support_surface_polygon(
    *,
    current_scene: dict[str, Any],
    support_object: dict[str, Any],
) -> Polygon | MultiPolygon | None:
    models_base_path = _executor_models_base_path()
    if not models_base_path:
        return None

    format_type = "ours" if "room_envelope" in current_scene else "respace"
    resolved_path = _resolve_model_path_uncached(
        obj=support_object,
        format_type=format_type,
        models_base_path=models_base_path,
        prefer_real_mesh=True,
    )
    if resolved_path is None:
        return None

    try:
        support_mesh = _build_transformed_mesh(
            obj=support_object,
            format_type=format_type,
            models_base_path=models_base_path,
            prefer_real_mesh=True,
            mesh_cache=_EXECUTOR_SUPPORT_MESH_CACHE,
        )
    except Exception:
        return None
    return _extract_top_surface_polygon(support_mesh)


def _executor_models_base_path() -> str:
    env_path = str(os.environ.get("PTH_3DFUTURE_ASSETS") or "").strip()
    if env_path:
        return env_path
    try:
        from utils.path_config import PathConfig

        config = PathConfig.get_instance()
        return str(config.future3d_models_dir or "").strip()
    except Exception:
        return ""


def _extract_top_surface_polygon(
    support_mesh: trimesh.Trimesh,
) -> Polygon | MultiPolygon | None:
    triangles = np.array(getattr(support_mesh, "triangles", []), dtype=float)
    face_normals = np.array(getattr(support_mesh, "face_normals", []), dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
        return None
    bounds = np.array(support_mesh.bounds, dtype=float)
    if bounds.shape != (2, 3):
        return None
    max_y = float(bounds[1, 1])
    height = max(float(bounds[1, 1] - bounds[0, 1]), 0.1)
    top_band_tol = min(max(height * 0.04, 0.02), 0.06)
    polygons: list[Polygon] = []

    for triangle, normal in zip(triangles, face_normals, strict=False):
        if normal.shape[0] < 3 or float(normal[1]) < 0.85:
            continue
        if max_y - float(np.max(triangle[:, 1])) > top_band_tol:
            continue
        if float(np.ptp(triangle[:, 1])) > top_band_tol * 1.5:
            continue
        polygon = Polygon(
            [
                (float(vertex[0]), float(vertex[2]))
                for vertex in triangle
            ]
        )
        if polygon.area <= 1e-6:
            continue
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.is_empty:
            continue
        polygons.append(polygon)

    if not polygons:
        return None
    surface_polygon = unary_union(polygons)
    if surface_polygon.is_empty:
        return None
    if not surface_polygon.is_valid:
        surface_polygon = surface_polygon.buffer(0)
    return surface_polygon if not surface_polygon.is_empty else None


def _build_mesh_support_candidate_positions(
    *,
    support_surface_polygon: Polygon | MultiPolygon,
    requested_position: list[float],
    support_top_y: float,
    object_size: list[float],
) -> list[list[float]]:
    min_x, min_z, max_x, max_z = support_surface_polygon.bounds
    span_x = max(float(max_x - min_x), object_size[0], _SUPPORT_SURFACE_MIN_STEP)
    span_z = max(float(max_z - min_z), object_size[2], _SUPPORT_SURFACE_MIN_STEP)
    step_x = max(_SUPPORT_SURFACE_MIN_STEP, min(object_size[0] * 0.5, span_x / max(_SUPPORT_SURFACE_MAX_GRID_POINTS, 1)))
    step_z = max(_SUPPORT_SURFACE_MIN_STEP, min(object_size[2] * 0.5, span_z / max(_SUPPORT_SURFACE_MAX_GRID_POINTS, 1)))
    count_x = min(_SUPPORT_SURFACE_MAX_GRID_POINTS, max(3, int(math.floor(span_x / step_x)) + 1))
    count_z = min(_SUPPORT_SURFACE_MAX_GRID_POINTS, max(3, int(math.floor(span_z / step_z)) + 1))

    center = support_surface_polygon.centroid
    representative = support_surface_polygon.representative_point()
    x_values = _dedupe_float_values([
        float(requested_position[0]),
        float(center.x),
        float(representative.x),
        float(min_x),
        float(max_x),
        float(min_x + span_x * 0.25),
        float(min_x + span_x * 0.5),
        float(min_x + span_x * 0.75),
        *(
            float(min_x + span_x * (index / max(count_x - 1, 1)))
            for index in range(count_x)
        ),
    ])
    z_values = _dedupe_float_values([
        float(requested_position[2]),
        float(center.y),
        float(representative.y),
        float(min_z),
        float(max_z),
        float(min_z + span_z * 0.25),
        float(min_z + span_z * 0.5),
        float(min_z + span_z * 0.75),
        *(
            float(min_z + span_z * (index / max(count_z - 1, 1)))
            for index in range(count_z)
        ),
    ])

    positions: list[list[float]] = [
        [round(float(requested_position[0]), 4), round(float(support_top_y), 4), round(float(requested_position[2]), 4)],
        [round(float(representative.x), 4), round(float(support_top_y), 4), round(float(representative.y), 4)],
        [round(float(center.x), 4), round(float(support_top_y), 4), round(float(center.y), 4)],
    ]
    for x_value in x_values:
        positions.append([round(x_value, 4), round(float(support_top_y), 4), round(float(requested_position[2]), 4)])
        positions.append([round(x_value, 4), round(float(support_top_y), 4), round(float(center.y), 4)])
        for z_value in z_values:
            positions.append([round(x_value, 4), round(float(support_top_y), 4), round(z_value, 4)])
    for z_value in z_values:
        positions.append([round(float(requested_position[0]), 4), round(float(support_top_y), 4), round(z_value, 4)])
        positions.append([round(float(center.x), 4), round(float(support_top_y), 4), round(z_value, 4)])
    return positions


def _dedupe_positions(values: list[list[float]]) -> list[list[float]]:
    seen: set[tuple[float, float, float]] = set()
    output: list[list[float]] = []
    for value in values:
        if len(value) < 3:
            continue
        key = (round(float(value[0]), 4), round(float(value[1]), 4), round(float(value[2]), 4))
        if key in seen:
            continue
        seen.add(key)
        output.append([key[0], key[1], key[2]])
    return output


def _build_under_support_candidate_positions(
    *,
    current_scene: dict[str, Any],
    support_object: dict[str, Any],
    object_size: list[float],
    requested_position: list[float],
) -> tuple[list[list[float]], str]:
    floor_y, _ = _room_vertical_bounds(current_scene)
    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    support_forward, support_right = _reference_relation_axes(support_object)
    max_offset_x = (support_size[0] - object_size[0]) / 2.0 - _SUPPORT_SURFACE_MARGIN
    max_offset_z = (support_size[2] - object_size[2]) / 2.0 - _SUPPORT_SURFACE_MARGIN
    if max_offset_x < -1e-6 or max_offset_z < -1e-6:
        return [], "target object footprint is too large to fit under the requested support"

    max_offset_x = max(max_offset_x, 0.0)
    max_offset_z = max(max_offset_z, 0.0)
    preferred_dx, preferred_dz = _project_position_onto_support_axes(
        position=requested_position,
        support_pos=support_pos,
        support_right=support_right,
        support_forward=support_forward,
    )
    preferred_dx = _clamp(preferred_dx, -max_offset_x, max_offset_x)
    preferred_dz = _clamp(preferred_dz, -max_offset_z, max_offset_z)
    candidate_offsets = _build_support_surface_candidate_offsets(
        max_offset_x=max_offset_x,
        max_offset_z=max_offset_z,
        preferred_dx=preferred_dx,
        preferred_dz=preferred_dz,
        object_size=object_size,
        support_size=support_size,
    )
    return [
        _support_local_position(
            support_pos=support_pos,
            support_right=support_right,
            support_forward=support_forward,
            right_offset=dx,
            forward_offset=dz,
            y_value=floor_y,
        )
        for dx, dz in candidate_offsets
    ], ""


def _footprint_axis_extents(
    object_size: list[float],
    object_rotation: list[float],
) -> tuple[float, float]:
    footprint = _build_object_footprint([0.0, 0.0, 0.0], object_size, object_rotation)
    if not footprint:
        return float(object_size[0]), float(object_size[2])
    min_x, max_x, min_z, max_z = _footprint_bounds(footprint)
    return round(max_x - min_x, 6), round(max_z - min_z, 6)


def _object_half_extent_along_axis(
    object_size: list[float],
    object_rotation: list[float],
    axis: tuple[float, float],
) -> float:
    footprint = _build_object_footprint([0.0, 0.0, 0.0], object_size, object_rotation)
    if not footprint:
        return 0.0
    return max(
        abs(point[0] * axis[0] + point[1] * axis[1])
        for point in footprint
    )


def _estimated_under_support_clearance(
    current_scene: dict[str, Any],
    support_object: dict[str, Any],
) -> float:
    floor_y, _ = _room_vertical_bounds(current_scene)
    support_pos = _vector3(support_object.get("pos"))
    support_size = _size3(support_object.get("size"))
    direct_clearance = max(support_pos[1] - floor_y, 0.0)
    if direct_clearance > 0.05:
        return round(direct_clearance, 4)

    description = _get_object_description(support_object).lower()
    if _has_open_under_support_semantics(description):
        return round(max(support_size[1] * 0.45, 0.12), 4)
    return 0.0


def _has_open_under_support_semantics(description: str) -> bool:
    normalized = description.lower()
    if any(token in normalized for token in ("nightstand", "bedside table", "bedside cabinet")):
        return False
    return any(token in normalized for token in _OPEN_UNDER_SUPPORT_KEYWORDS)


def _build_wall_region_hint_position(
    *,
    current_scene: dict[str, Any],
    wall: dict[str, Any],
    object_size: list[float],
    region_hint: str,
    description: str,
    height_band: tuple[float, float] | None,
    position_hint: list[float] | None,
) -> list[float]:
    floor_y, ceiling_y = _room_vertical_bounds(current_scene)
    start = wall["start"]
    end = wall["end"]
    wall_center = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    tangent = _normalize_vec2((end[0] - start[0], end[1] - start[1]))
    available_half_span = max(wall["width"] / 2.0 - object_size[0] / 2.0 - 0.04, 0.0)

    desired_offset = 0.0
    if position_hint is not None and tangent is not None:
        desired_offset = (
            (position_hint[0] - wall_center[0]) * tangent[0]
            + (position_hint[2] - wall_center[1]) * tangent[1]
        )
    if region_hint == "left":
        desired_offset = -available_half_span
    elif region_hint == "right":
        desired_offset = available_half_span
    clamped_offset = _clamp(desired_offset, -available_half_span, available_half_span)

    if tangent is None:
        wall_anchor_x = wall_center[0]
        wall_anchor_z = wall_center[1]
    else:
        wall_anchor_x = wall_center[0] + tangent[0] * clamped_offset
        wall_anchor_z = wall_center[1] + tangent[1] * clamped_offset

    if height_band is None:
        bottom_y = _default_wall_mount_bottom_y(
            description=description,
            object_height=object_size[1],
            floor_y=floor_y,
            ceiling_y=ceiling_y,
        )
    else:
        desired_bottom_y = (height_band[0] + height_band[1]) / 2.0
        bottom_y = _clamp(
            desired_bottom_y,
            floor_y + 0.15,
            max(ceiling_y - object_size[1] - 0.05, floor_y + 0.15),
        )
    if position_hint is not None and position_hint[1] > floor_y + 0.05:
        bottom_y = _clamp(
            position_hint[1],
            floor_y + 0.15,
            max(ceiling_y - object_size[1] - 0.05, floor_y + 0.15),
        )

    return [
        round(wall_anchor_x, 4),
        round(bottom_y, 4),
        round(wall_anchor_z, 4),
    ]


def _segment_point(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    return (float(value[0]), float(value[1]))


def _vec2(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, list) or len(value) < 2:
        return None
    x_value = float(value[0])
    z_value = float(value[1])
    length = math.hypot(x_value, z_value)
    if length <= 1e-6:
        return None
    return (x_value / length, z_value / length)


def _normalize_vec2(value: tuple[float, float]) -> tuple[float, float] | None:
    length = math.hypot(value[0], value[1])
    if length <= 1e-6:
        return None
    return (value[0] / length, value[1] / length)


def _interval_overlap(a_min: float, a_max: float, b_min: float, b_max: float) -> float:
    return max(min(a_max, b_max) - max(a_min, b_min), 0.0)


def _clamp(value: float, lower: float, upper: float) -> float:
    if lower > upper:
        lower, upper = upper, lower
    return max(lower, min(value, upper))


def _dedupe_vector_pairs(values: list[tuple[float, float]]) -> list[tuple[float, float]]:
    seen: set[tuple[float, float]] = set()
    output: list[tuple[float, float]] = []
    for x_value, z_value in values:
        item = (round(float(x_value), 4), round(float(z_value), 4))
        if item in seen:
            continue
        seen.add(item)
        output.append(item)
    return output


def _dedupe_float_values(values: list[float]) -> list[float]:
    seen: set[float] = set()
    output: list[float] = []
    for value in values:
        rounded = round(float(value), 4)
        if rounded in seen:
            continue
        seen.add(rounded)
        output.append(rounded)
    return output


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if item and item not in seen:
            output.append(item)
            seen.add(item)
    return output
