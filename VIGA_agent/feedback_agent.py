from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from json import JSONDecodeError, JSONDecoder
from pathlib import Path
from typing import Any
from collections.abc import Callable

from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id

from .prompts import (
    FEEDBACK_SYSTEM_PROMPT,
    build_feedback_messages,
    get_default_feedback_examples,
)
from .hard_requirement_verifier import get_requirement_verification_mode
from .schemas import (
    DesignBrief,
    ExecutionResult,
    Feedback,
    FeedbackIssue,
    RenderArtifact,
    Requirement,
    RequirementStatus,
    WorkingMemory,
)


@dataclass(slots=True)
class FeedbackAgentConfig:
    model: str = ""
    system_prompt: str = FEEDBACK_SYSTEM_PROMPT
    few_shot_examples: list[dict[str, Any]] = field(
        default_factory=get_default_feedback_examples
    )
    completion_fn: Callable[[list[dict[str, Any]], "FeedbackAgentConfig"], str] | None = None
    semantic_retry_limit: int = 1


class APIFeedbackAgent:
    """API feedback agent that evaluates the current scene with scene JSON and image context."""

    def __init__(self, config: FeedbackAgentConfig | None = None):
        self.config = config or FeedbackAgentConfig()

    def build_feedback_input(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        last_tool_calls: list[dict[str, Any]],
        current_scene: dict[str, Any],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact | dict[str, Any] | None,
    ) -> dict[str, Any]:
        return {
            "original_request": design_brief.original_request,
            "room_type": design_brief.room_type,
            "turn_index": working_memory.turn_index,
            "current_focus_requirement_id": working_memory.current_focus_requirement_id,
            "requirements": [_serialize_feedback_requirement(requirement) for requirement in design_brief.requirements],
            "completed_requirement_ids": list(working_memory.completed_requirement_ids),
            "pending_requirement_ids": list(working_memory.pending_requirement_ids),
            "recent_actions": [action.to_dict() for action in working_memory.recent_actions],
            "scene_summary": working_memory.scene_summary.to_dict(),
            "last_tool_calls": list(last_tool_calls),
            "execution_result": execution_result.to_dict(),
            "render_artifact": _serialize_render_artifact(render_artifact),
            "current_scene": _build_minimal_scene(current_scene),
        }

    def build_messages(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        last_tool_calls: list[dict[str, Any]],
        current_scene: dict[str, Any],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact | dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        feedback_input = self.build_feedback_input(
            design_brief=design_brief,
            working_memory=working_memory,
            last_tool_calls=last_tool_calls,
            current_scene=current_scene,
            execution_result=execution_result,
            render_artifact=render_artifact,
        )
        image_data_url = _build_image_data_url(render_artifact)
        return build_feedback_messages(
            feedback_input=feedback_input,
            image_data_url=image_data_url,
            system_prompt=self.config.system_prompt,
            few_shot_examples=self.config.few_shot_examples,
        )

    def parse_response(self, response_text: str) -> Feedback:
        payload = _extract_feedback_payload(response_text)
        requirement_status = [
            RequirementStatus(
                id=_normalize_optional_string(item.get("id")),
                status=_normalize_status(item.get("status")),
                reason=_normalize_optional_string(item.get("reason")),
                failure_mode=_normalize_failure_mode(item.get("failure_mode")),
            )
            for item in _normalize_requirement_status_items(payload.get("requirement_status", []))
            if _normalize_optional_string(item.get("id"))
        ]
        issues = _normalize_issue_items(payload.get("issues", []))
        suggested_next_focus_requirement_id = _normalize_optional_string(
            payload.get("suggested_next_focus_requirement_id")
        )
        should_terminate = _normalize_bool(payload.get("should_terminate", False))
        terminate_reason = _normalize_optional_string(payload.get("terminate_reason"))
        return Feedback(
            requirement_status=requirement_status,
            issues=issues,
            suggested_next_focus_requirement_id=suggested_next_focus_requirement_id,
            should_terminate=should_terminate,
            terminate_reason=terminate_reason,
        )

    def generate_feedback(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        last_tool_calls: list[dict[str, Any]],
        current_scene: dict[str, Any],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact | dict[str, Any] | None,
    ) -> Feedback:
        if self.config.completion_fn is None:
            raise NotImplementedError(
                "No completion_fn configured. Use build_messages(...) with your API client "
                "or provide FeedbackAgentConfig.completion_fn."
            )
        messages = self.build_messages(
            design_brief=design_brief,
            working_memory=working_memory,
            last_tool_calls=last_tool_calls,
            current_scene=current_scene,
            execution_result=execution_result,
            render_artifact=render_artifact,
        )
        response_text = ""
        last_feedback: Feedback | None = None
        semantic_retry_limit = max(0, int(self.config.semantic_retry_limit))
        for attempt_index in range(semantic_retry_limit + 1):
            response_text = self.config.completion_fn(messages, self.config)
            try:
                candidate_feedback = self.parse_response(response_text)
            except ValueError as exc:
                if attempt_index >= semantic_retry_limit:
                    return _build_feedback_fallback(
                        design_brief=design_brief,
                        working_memory=working_memory,
                        partial_feedback=None,
                        error_message=str(exc),
                    )
                messages = _build_feedback_repair_messages(
                    messages=messages,
                    response_text=response_text,
                    errors=[str(exc)],
                    design_brief=design_brief,
                )
                continue

            validation_errors = _validate_feedback_completeness(candidate_feedback, design_brief)
            if not validation_errors:
                return candidate_feedback
            last_feedback = candidate_feedback
            if attempt_index >= semantic_retry_limit:
                return _build_feedback_fallback(
                    design_brief=design_brief,
                    working_memory=working_memory,
                    partial_feedback=last_feedback,
                    error_message="; ".join(validation_errors),
                )
            messages = _build_feedback_repair_messages(
                messages=messages,
                response_text=response_text,
                errors=validation_errors,
                design_brief=design_brief,
            )
        return _build_feedback_fallback(
            design_brief=design_brief,
            working_memory=working_memory,
            partial_feedback=last_feedback,
            error_message="feedback semantic retry loop exited unexpectedly",
        )


def _serialize_feedback_requirement(requirement: Requirement) -> dict[str, Any]:
    payload = requirement.to_dict()
    if requirement.type in {"hard", "edit"}:
        payload["verification_mode"] = get_requirement_verification_mode(requirement)
    return payload


def _validate_feedback_completeness(feedback: Feedback, design_brief: DesignBrief) -> list[str]:
    errors: list[str] = []
    requirement_ids = [requirement.id for requirement in design_brief.requirements]
    required_id_set = set(requirement_ids)
    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    for item in feedback.requirement_status:
        if item.id in seen_ids:
            duplicate_ids.append(item.id)
        seen_ids.add(item.id)

    missing_ids = [requirement_id for requirement_id in requirement_ids if requirement_id not in seen_ids]
    unexpected_ids = [item.id for item in feedback.requirement_status if item.id not in required_id_set]

    if missing_ids:
        errors.append(f"missing requirement_status ids: {missing_ids}")
    if duplicate_ids:
        errors.append(f"duplicate requirement_status ids: {duplicate_ids}")
    if unexpected_ids:
        errors.append(f"unexpected requirement_status ids: {unexpected_ids}")

    suggested_id = feedback.suggested_next_focus_requirement_id
    if suggested_id and suggested_id not in required_id_set:
        errors.append(f"invalid suggested_next_focus_requirement_id: {suggested_id}")
    return errors


def _build_feedback_repair_messages(
    messages: list[dict[str, Any]],
    response_text: str,
    errors: list[str],
    design_brief: DesignBrief,
) -> list[dict[str, Any]]:
    requirement_ids = [requirement.id for requirement in design_brief.requirements]
    repair_messages = list(messages)
    repair_messages.append({"role": "assistant", "content": response_text})
    repair_messages.append(
        {
            "role": "user",
            "content": (
                "Your previous JSON response was structurally invalid.\n"
                f"Errors: {'; '.join(error for error in errors if error)}\n"
                f"You must return exactly one JSON object. Include exactly one requirement_status item for each "
                f"requirement id in this list and no others: {requirement_ids}.\n"
                "If you are uncertain, keep the best-effort status and do not omit the requirement.\n"
                "suggested_next_focus_requirement_id must be one of those ids or an empty string."
            ),
        }
    )
    return repair_messages


def _build_feedback_fallback(
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    partial_feedback: Feedback | None,
    error_message: str,
) -> Feedback:
    partial_status_by_id: dict[str, RequirementStatus] = {}
    if partial_feedback is not None:
        for item in partial_feedback.requirement_status:
            if item.id and item.id not in partial_status_by_id:
                partial_status_by_id[item.id] = item

    completed_ids = set(working_memory.completed_requirement_ids)
    pending_ids = set(working_memory.pending_requirement_ids)
    repaired_statuses: list[RequirementStatus] = []
    for requirement in design_brief.requirements:
        existing = partial_status_by_id.get(requirement.id)
        if existing is not None:
            repaired_statuses.append(existing)
            continue
        previous_status = "satisfied" if requirement.id in completed_ids and requirement.id not in pending_ids else "unsatisfied"
        repaired_statuses.append(
            RequirementStatus(
                id=requirement.id,
                status=previous_status,
                reason=(
                    "preserved previous requirement state because the feedback response was structurally incomplete"
                ),
            )
        )

    pending_requirement_ids = [
        item.id
        for item in repaired_statuses
        if item.status != "satisfied"
    ]
    suggested_id = ""
    if partial_feedback is not None:
        suggested_id = partial_feedback.suggested_next_focus_requirement_id
    if suggested_id and suggested_id not in {requirement.id for requirement in design_brief.requirements}:
        suggested_id = ""
    if not suggested_id:
        current_focus_requirement_id = working_memory.current_focus_requirement_id
        if current_focus_requirement_id and current_focus_requirement_id in pending_requirement_ids:
            suggested_id = current_focus_requirement_id

    repaired_issues = list(partial_feedback.issues) if partial_feedback is not None else []
    if not repaired_issues and suggested_id:
        fallback_reason = next(
            (
                item.reason
                for item in repaired_statuses
                if item.id == suggested_id and item.status != "satisfied" and item.reason
            ),
            "",
        )
        if fallback_reason:
            repaired_issues.append(
                FeedbackIssue(
                    id="issue_fallback_focus",
                    source="feedback_model",
                    category="requirement_status",
                    severity="high",
                    requirement_id=suggested_id,
                    is_blocking=True,
                    message=fallback_reason,
                )
            )

    repaired_feedback = Feedback(
        requirement_status=repaired_statuses,
        issues=repaired_issues,
        suggested_next_focus_requirement_id=suggested_id,
        should_terminate=False,
        terminate_reason=error_message.strip() or "feedback response was structurally invalid",
    )
    return repaired_feedback


def _serialize_render_artifact(
    render_artifact: RenderArtifact | dict[str, Any] | None,
) -> dict[str, Any]:
    if render_artifact is None:
        return {
            "render_ok": False,
            "is_placeholder": True,
            "merged_image_path": "",
        }
    if isinstance(render_artifact, RenderArtifact):
        return {
            "render_ok": render_artifact.render_ok,
            "is_placeholder": render_artifact.is_placeholder,
            "merged_image_path": render_artifact.merged_image_path,
        }
    return {
        "render_ok": bool(render_artifact.get("render_ok", False)),
        "is_placeholder": bool(render_artifact.get("is_placeholder", True)),
        "merged_image_path": str(render_artifact.get("merged_image_path", "")).strip(),
    }


def _build_image_data_url(render_artifact: RenderArtifact | dict[str, Any] | None) -> str:
    artifact = _serialize_render_artifact(render_artifact)
    if not artifact["render_ok"] or artifact["is_placeholder"]:
        return ""
    image_path = Path(artifact["merged_image_path"])
    if not image_path.exists():
        return ""
    image_bytes = image_path.read_bytes()
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _build_minimal_scene(scene: dict[str, Any]) -> dict[str, Any]:
    scene = ensure_scene_object_uids(scene)
    return {
        "room_bounds": _extract_room_bounds(scene),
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
    payload = {
        "uid": _get_object_id(obj),
        "desc": _get_object_description(obj),
        "pos": _normalize_vector(obj.get("pos")),
        "rot": _normalize_vector(obj.get("rot")),
        "size": _normalize_vector(obj.get("size")),
    }
    asset_source = obj.get("asset_source")
    if isinstance(asset_source, str) and asset_source:
        payload["asset_source"] = asset_source
    return payload


def _get_object_id(obj: dict[str, Any]) -> str:
    return get_object_instance_id(obj)


def _get_object_description(obj: dict[str, Any]) -> str:
    for key in ("desc", "object_description", "name", "category"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _normalize_vector(value: Any) -> list[Any]:
    if not isinstance(value, list):
        return []
    return value


def _extract_feedback_payload(response_text: str) -> dict[str, Any]:
    decoder = JSONDecoder()
    for start in (index for index, ch in enumerate(response_text) if ch == "{"):
        try:
            payload, _ = decoder.raw_decode(response_text[start:])
        except JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError("Could not parse feedback JSON object from response")


def _normalize_status(value: Any) -> str:
    text = str(value).strip().lower()
    if text == "satisfied":
        return "satisfied"
    return "unsatisfied"


def _normalize_requirement_status_items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = []
    return [item for item in items if isinstance(item, dict)]


def _normalize_issue_items(value: Any) -> list[FeedbackIssue | dict[str, Any] | str]:
    if not isinstance(value, list):
        return []
    items: list[FeedbackIssue | dict[str, Any] | str] = []
    for item in value:
        if isinstance(item, (FeedbackIssue, dict)):
            items.append(item)
        elif isinstance(item, str) and item.strip():
            items.append(item.strip())
    return items

def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no", ""}:
            return False
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _normalize_optional_string(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "null":
        return ""
    return text


def _normalize_failure_mode(value: Any) -> str:
    text = _normalize_optional_string(value).lower().replace("-", "_")
    if text in {
        "",
        "missing_subject",
        "missing_object",
        "wrong_count",
        "wrong_relation",
        "wrong_placement",
        "unsupported_layout",
        "physics_blocked",
    }:
        return text
    return ""
