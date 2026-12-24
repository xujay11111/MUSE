from __future__ import annotations

import hashlib
from collections import Counter
from random import Random
from typing import Any, Iterable

from utils.scene_ids import ensure_scene_object_uids, get_object_instance_id, iter_scene_objects

from .hard_requirement_verifier import get_requirement_verification_mode
from .schemas import (
    BlockedToolCall,
    DesignBrief,
    ExecutionResult,
    Feedback,
    FeedbackIssue,
    RecentAction,
    Requirement,
    SceneSummary,
    ToolDegradation,
    WorkingMemory,
)
from .spatial_constraints import collect_scene_object_views, match_objects


_ANCHOR_KEYWORDS = (
    "bed",
    "sofa",
    "table",
    "desk",
    "conference table",
    "bench",
    "tv stand",
)
_ROOM_TYPE_ANCHOR_KEYWORDS = {
    "bedroom": ("bed",),
    "livingroom": ("sofa",),
    "diningroom": ("table",),
    "studyroom": ("desk", "bookshelf"),
    "office": ("desk", "conference table"),
    "gym": ("bench",),
    "entertainmentroom": ("tv stand",),
}
_ROOM_TYPE_MAX_ANCHORS = {
    "bedroom": 2,
    "livingroom": 2,
    "diningroom": 1,
    "studyroom": 2,
    "office": 2,
    "gym": 2,
    "entertainmentroom": 2,
}
_COMMON_OBJECT_KEYWORDS = (
    "bed",
    "sofa",
    "couch",
    "sectional",
    "table",
    "desk",
    "chair",
    "lamp",
    "wardrobe",
    "cabinet",
    "tv",
)
_TARGET_ARGUMENT_KEYS = (
    "uid",
    "uid_to_replace",
    "jid",
    "jid_to_replace",
    "object_id",
    "id",
)
_AREA_HINT_PHRASES = {
    "left nightstand": "left_nightstand",
    "right nightstand": "right_nightstand",
    "nightstand": "nightstand",
    "writing desk": "desk",
    "desk": "desk",
    "media console": "console",
    "console": "console",
    "bookshelf": "bookshelf",
    "shelf": "bookshelf",
    "storage bench": "bench",
    "bench": "bench",
    "wardrobe cabinet": "wardrobe",
    "wardrobe": "wardrobe",
    "shoe rack": "rack",
    "rack": "rack",
    "rug": "rug",
    "mirror": "mirror",
    "window": "window",
    "bed": "bed",
}
_ROLE_CANONICAL_FALLBACK_ALLOWLIST = {
    "bed_anchor",
    "left_nightstand",
    "right_nightstand",
    "desk_bookshelf",
}
_INEFFECTIVE_PROGRESS_TOOLS = {
    "remove_object",
    "move_object",
    "reposition_object_by_relation",
    "rotate_object",
    "scale_object",
    "replace_object",
}
_FALLBACK_SHORTLIST_SIZE = 3


def initialize_working_memory(
    design_brief: DesignBrief, current_scene: dict[str, Any] | None = None
) -> WorkingMemory:
    scene = ensure_scene_object_uids(current_scene or {})
    anchor_objects = _extract_anchor_objects(scene, design_brief.room_type)
    role_bindings = _build_role_bindings(design_brief, scene)
    return WorkingMemory(
        turn_index=0,
        current_focus_requirement_id=_select_initial_focus_requirement(design_brief),
        completed_requirement_ids=[],
        pending_requirement_ids=[req.id for req in design_brief.requirements],
        role_bindings=role_bindings,
        target_ids=[],
        protected_ids=_build_protected_ids(design_brief, scene, anchor_objects, [], role_bindings=role_bindings),
        transform_protected_ids=_build_transform_protected_ids(
            design_brief, scene, [], role_bindings=role_bindings
        ),
        position_protected_ids=_build_position_protected_ids(
            design_brief, scene, [], role_bindings=role_bindings
        ),
        recent_actions=[],
        scene_summary=SceneSummary(
            anchor_objects=anchor_objects,
            summary=_build_scene_summary(scene, anchor_objects, []),
        ),
    )


def bootstrap_working_memory(
    design_brief: DesignBrief,
    initial_working_memory: WorkingMemory,
    current_scene: dict[str, Any],
    feedback: Feedback,
) -> WorkingMemory:
    current_scene = ensure_scene_object_uids(current_scene)
    anchor_objects = _extract_anchor_objects(current_scene, design_brief.room_type)
    completed_requirement_ids, pending_requirement_ids = _partition_requirements_by_feedback(
        design_brief.requirements,
        feedback,
    )

    current_focus_requirement_id = _pick_feedback_or_next_focus_requirement_id(
        feedback=feedback,
        requirements=design_brief.requirements,
        pending_requirement_ids=pending_requirement_ids,
        previous_focus_requirement_id=initial_working_memory.current_focus_requirement_id,
        turn_index=initial_working_memory.turn_index,
    )
    active_issues = _build_active_issues(feedback, current_focus_requirement_id)

    role_bindings = _build_role_bindings(
        design_brief,
        current_scene,
        previous_bindings=initial_working_memory.role_bindings,
    )
    return WorkingMemory(
        turn_index=initial_working_memory.turn_index,
        current_focus_requirement_id=current_focus_requirement_id,
        completed_requirement_ids=completed_requirement_ids,
        pending_requirement_ids=pending_requirement_ids,
        role_bindings=role_bindings,
        target_ids=[],
        protected_ids=_build_protected_ids(
            design_brief, current_scene, anchor_objects, [], role_bindings=role_bindings
        ),
        transform_protected_ids=_build_transform_protected_ids(
            design_brief, current_scene, [], role_bindings=role_bindings
        ),
        position_protected_ids=_build_position_protected_ids(
            design_brief, current_scene, [], role_bindings=role_bindings
        ),
        recent_actions=list(initial_working_memory.recent_actions),
        scene_summary=SceneSummary(
            anchor_objects=anchor_objects,
            summary=_build_scene_summary(current_scene, anchor_objects, _issue_messages(active_issues)),
        ),
        active_issues=active_issues,
    )


def update_working_memory(
    design_brief: DesignBrief,
    prev_working_memory: WorkingMemory,
    tool_calls: list[dict[str, Any]],
    execution_result: ExecutionResult,
    current_scene: dict[str, Any],
    feedback: Feedback,
    planner_tool_calls: list[dict[str, Any]] | None = None,
    blocked_tool_calls: list[BlockedToolCall] | None = None,
    degradation_events: list[ToolDegradation] | None = None,
    history_limit: int = 5,
) -> WorkingMemory:
    current_scene = ensure_scene_object_uids(current_scene)
    anchor_objects = _extract_anchor_objects(current_scene, design_brief.room_type)
    completed_requirement_ids, pending_requirement_ids = _partition_requirements_by_feedback(
        design_brief.requirements,
        feedback,
    )

    target_ids = _extract_target_ids(tool_calls, execution_result)
    role_bindings = _build_role_bindings(
        design_brief,
        current_scene,
        previous_bindings=prev_working_memory.role_bindings,
    )
    protected_ids = _build_protected_ids(
        design_brief, current_scene, anchor_objects, target_ids, role_bindings=role_bindings
    )
    transform_protected_ids = _build_transform_protected_ids(
        design_brief, current_scene, target_ids, role_bindings=role_bindings
    )
    position_protected_ids = _build_position_protected_ids(
        design_brief, current_scene, target_ids, role_bindings=role_bindings
    )
    attempted_tool_names = _extract_tool_names(planner_tool_calls or tool_calls)
    blocked_tool_names = _extract_blocked_tool_names(blocked_tool_calls or [])
    blocked_reasons = _extract_blocked_reasons(blocked_tool_calls or [])
    degraded_from_tools, degraded_to_tools, degradation_reasons = _extract_degraded_tool_info(
        degradation_events or []
    )
    blocked_tool_names = _dedupe_preserve_order([*blocked_tool_names, *degraded_from_tools])
    blocked_reasons = _dedupe_preserve_order([*blocked_reasons, *degradation_reasons])

    new_action = RecentAction(
        turn_index=prev_working_memory.turn_index + 1,
        action=_summarize_recent_action(
            tool_calls=tool_calls,
            attempted_tool_names=attempted_tool_names,
            degraded_from_tools=degraded_from_tools,
            degraded_to_tools=degraded_to_tools,
        ),
        changed_ids=list(execution_result.changed_ids),
        result=_classify_execution_result(execution_result),
        tool_names=_extract_tool_names(tool_calls),
        attempted_tool_names=attempted_tool_names,
        blocked_tool_names=blocked_tool_names,
        blocked_reasons=blocked_reasons,
        degraded_from_tools=degraded_from_tools,
        degraded_to_tools=degraded_to_tools,
        focus_requirement_id=prev_working_memory.current_focus_requirement_id,
        focus_status_after=_get_requirement_status(feedback, prev_working_memory.current_focus_requirement_id),
    )
    recent_actions = [*prev_working_memory.recent_actions, new_action][-history_limit:]

    blocked_requirement_ids = _identify_ineffective_focus_requirement_ids(
        recent_actions=recent_actions,
        feedback=feedback,
        current_focus_requirement_id=prev_working_memory.current_focus_requirement_id,
    )
    current_focus_requirement_id = _pick_feedback_or_next_focus_requirement_id(
        feedback=feedback,
        requirements=design_brief.requirements,
        pending_requirement_ids=pending_requirement_ids,
        previous_focus_requirement_id=prev_working_memory.current_focus_requirement_id,
        turn_index=prev_working_memory.turn_index + 1,
        blocked_requirement_ids=blocked_requirement_ids,
    )
    active_issues = _build_active_issues(feedback, current_focus_requirement_id)

    scene_summary = SceneSummary(
        anchor_objects=anchor_objects,
        summary=_build_scene_summary(current_scene, anchor_objects, _issue_messages(active_issues)),
    )

    return WorkingMemory(
        turn_index=prev_working_memory.turn_index + 1,
        current_focus_requirement_id=current_focus_requirement_id,
        completed_requirement_ids=completed_requirement_ids,
        pending_requirement_ids=pending_requirement_ids,
        role_bindings=role_bindings,
        target_ids=target_ids,
        protected_ids=protected_ids,
        transform_protected_ids=transform_protected_ids,
        position_protected_ids=position_protected_ids,
        recent_actions=recent_actions,
        scene_summary=scene_summary,
        active_issues=active_issues,
    )


def _select_initial_focus_requirement(design_brief: DesignBrief) -> str:
    hard_requirements = [req for req in design_brief.requirements if req.type == "hard"]
    edit_requirements = [req for req in design_brief.requirements if req.type == "edit"]
    candidate_requirements = hard_requirements or edit_requirements
    if not candidate_requirements:
        return ""
    best = max(
        _score_focus_candidates(
            candidate_requirements,
            previous_focus_requirement=None,
            turn_index=0,
        ),
        key=lambda pair: (pair[0], pair[1].id),
    )[1]
    return best.id


def _pick_next_focus_requirement_id(
    requirements: Iterable[Requirement],
    pending_requirement_ids: list[str],
    *,
    previous_focus_requirement_id: str = "",
    turn_index: int = 0,
    blocked_requirement_ids: set[str] | None = None,
) -> str:
    requirement_list = list(requirements)
    requirements_by_id = {requirement.id: requirement for requirement in requirement_list}
    pending_set = set(pending_requirement_ids)
    pending_hard = [req for req in requirement_list if req.id in pending_set and req.type == "hard"]
    pending_edit = [req for req in requirement_list if req.id in pending_set and req.type == "edit"]
    pending_style = [req for req in requirement_list if req.id in pending_set and req.type == "style"]
    blocked_ids = set(blocked_requirement_ids or set())
    eligible_pending_hard = [
        req
        for req in pending_hard
        if _is_requirement_focus_eligible(
            requirement=req,
            requirements_by_id=requirements_by_id,
            pending_requirement_ids=pending_set,
        )
    ]
    eligible_pending_edit = [
        req
        for req in pending_edit
        if _is_requirement_focus_eligible(
            requirement=req,
            requirements_by_id=requirements_by_id,
            pending_requirement_ids=pending_set,
        )
    ]
    allowed_pending_hard = [req for req in eligible_pending_hard if req.id not in blocked_ids]
    allowed_pending_edit = [req for req in eligible_pending_edit if req.id not in blocked_ids]
    allowed_pending_style = [req for req in pending_style if req.id not in blocked_ids]
    if eligible_pending_hard:
        candidate_requirements = allowed_pending_hard or eligible_pending_hard
    elif pending_hard:
        candidate_requirements = [req for req in pending_hard if req.id not in blocked_ids] or pending_hard
    elif eligible_pending_edit:
        candidate_requirements = allowed_pending_edit or eligible_pending_edit
    elif pending_edit:
        candidate_requirements = [req for req in pending_edit if req.id not in blocked_ids] or pending_edit
    elif pending_style:
        candidate_requirements = allowed_pending_style or pending_style
    else:
        return ""
    previous_focus_requirement = requirements_by_id.get(previous_focus_requirement_id)
    scored_candidates = _score_focus_candidates(
        candidate_requirements,
        previous_focus_requirement=previous_focus_requirement,
        turn_index=turn_index,
    )
    if not scored_candidates:
        return ""
    shortlisted = sorted(
        scored_candidates,
        key=lambda pair: (-pair[0], pair[1].id),
    )[:_FALLBACK_SHORTLIST_SIZE]
    seed_text = "|".join(
        [
            str(turn_index),
            previous_focus_requirement_id,
            ",".join(sorted(requirement.id for _score, requirement in shortlisted)),
            ",".join(sorted(blocked_ids)),
        ]
    )
    rng = Random(int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16))
    weights = [max(score, 1) for score, _requirement in shortlisted]
    chosen_requirement = rng.choices([requirement for _score, requirement in shortlisted], weights=weights, k=1)[0]
    return chosen_requirement.id


def _partition_requirements_by_feedback(
    requirements: Iterable[Requirement],
    feedback: Feedback,
) -> tuple[list[str], list[str]]:
    requirement_status = {item.id: item.status for item in feedback.requirement_status}
    completed_requirement_ids = [
        req.id
        for req in requirements
        if requirement_status.get(req.id) == "satisfied"
    ]
    pending_requirement_ids = [
        req.id
        for req in requirements
        if req.id not in completed_requirement_ids
    ]
    return completed_requirement_ids, pending_requirement_ids


def _pick_feedback_or_next_focus_requirement_id(
    feedback: Feedback,
    requirements: Iterable[Requirement],
    pending_requirement_ids: list[str],
    *,
    previous_focus_requirement_id: str = "",
    turn_index: int = 0,
    blocked_requirement_ids: set[str] | None = None,
) -> str:
    requirement_list = list(requirements)
    requirements_by_id = {requirement.id: requirement for requirement in requirement_list}
    blocked_ids = set(blocked_requirement_ids or set())
    pending_ids = set(pending_requirement_ids)
    suggested_id = feedback.suggested_next_focus_requirement_id
    if (
        suggested_id
        and suggested_id in pending_ids
        and suggested_id not in blocked_ids
        and _is_requirement_focus_eligible(
            requirement=requirements_by_id.get(suggested_id),
            requirements_by_id=requirements_by_id,
            pending_requirement_ids=pending_ids,
        )
    ):
        return suggested_id
    dependency_fallback_id = _resolve_unsatisfied_dependency_focus_requirement_id(
        feedback=feedback,
        requirements_by_id=requirements_by_id,
        pending_requirement_ids=pending_ids,
        focus_requirement_id=previous_focus_requirement_id,
        blocked_requirement_ids=blocked_ids,
    )
    if dependency_fallback_id:
        return dependency_fallback_id
    if (
        previous_focus_requirement_id
        and previous_focus_requirement_id in pending_ids
        and previous_focus_requirement_id not in blocked_ids
        and _get_requirement_status(feedback, previous_focus_requirement_id) == "unsatisfied"
        and _is_requirement_focus_eligible(
            requirement=requirements_by_id.get(previous_focus_requirement_id),
            requirements_by_id=requirements_by_id,
            pending_requirement_ids=pending_ids,
        )
    ):
        return previous_focus_requirement_id
    return _pick_next_focus_requirement_id(
        requirement_list,
        pending_requirement_ids,
        previous_focus_requirement_id=previous_focus_requirement_id,
        turn_index=turn_index,
        blocked_requirement_ids=blocked_ids,
    )


def _build_active_issues(
    feedback: Feedback,
    current_focus_requirement_id: str,
) -> list[FeedbackIssue]:
    active_issues: list[FeedbackIssue] = []
    for issue in feedback.issues:
        if issue.requirement_id:
            if current_focus_requirement_id and issue.requirement_id == current_focus_requirement_id:
                active_issues.append(issue)
            continue
        active_issues.append(issue)
    return active_issues


def _issue_messages(issues: list[FeedbackIssue]) -> list[str]:
    return [issue.message for issue in issues if issue.message]


def _score_focus_candidates(
    requirements: list[Requirement],
    *,
    previous_focus_requirement: Requirement | None,
    turn_index: int,
) -> list[tuple[int, Requirement]]:
    previous_area_tokens = _extract_requirement_area_tokens(previous_focus_requirement)
    scored_candidates: list[tuple[int, Requirement]] = []
    for index, requirement in enumerate(requirements):
        priority = requirement.priority if requirement.priority is not None else 1
        verification_mode = get_requirement_verification_mode(requirement)
        score = 0
        constraint_kind = _get_constraint_kind(requirement)
        if verification_mode == "rule_based":
            score += 100
        if constraint_kind == "entity":
            score += 35
        elif constraint_kind == "edit":
            score += 45
        elif constraint_kind == "placement":
            score += 10
        elif constraint_kind == "layout":
            score -= 15
        score += max(0, 20 - priority * 5)
        area_tokens = _extract_requirement_area_tokens(requirement)
        shared_tokens = previous_area_tokens & area_tokens
        if shared_tokens:
            score += 30 + min(15, len(shared_tokens) * 5)
        if previous_focus_requirement is not None and requirement.id == previous_focus_requirement.id:
            score -= 50
        score += max(0, _FALLBACK_SHORTLIST_SIZE - index)
        score += max(0, turn_index)
        scored_candidates.append((score, requirement))
    return scored_candidates


def _extract_requirement_area_tokens(requirement: Requirement | None) -> set[str]:
    if requirement is None:
        return set()
    texts = [requirement.text]
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    if verifier_constraint is not None:
        for ref in (
            getattr(verifier_constraint, "subject", None),
            getattr(verifier_constraint, "object", None),
        ):
            if ref is None:
                continue
            texts.extend(
                [
                    str(getattr(ref, "description", "") or ""),
                    str(getattr(ref, "canonical_type", "") or ""),
                    str(getattr(ref, "role", "") or "").replace("_", " "),
                ]
            )
    edit_constraint = getattr(requirement, "edit_constraint", None)
    edit_target = getattr(edit_constraint, "target", None)
    if edit_target is not None:
        texts.extend(
            [
                str(getattr(edit_target, "description", "") or ""),
                str(getattr(edit_target, "canonical_type", "") or ""),
                str(getattr(edit_target, "role", "") or "").replace("_", " "),
            ]
        )

    tokens: set[str] = set()
    for raw_text in texts:
        normalized = str(raw_text or "").strip().lower()
        if not normalized:
            continue
        for phrase, token in _AREA_HINT_PHRASES.items():
            if phrase in normalized:
                tokens.add(token)
    return tokens


def _identify_ineffective_focus_requirement_ids(
    *,
    recent_actions: list[RecentAction],
    feedback: Feedback,
    current_focus_requirement_id: str,
) -> set[str]:
    if not current_focus_requirement_id:
        return set()
    current_focus_status = _get_requirement_status(feedback, current_focus_requirement_id)
    if current_focus_status != "unsatisfied":
        return set()
    if len(recent_actions) < 2:
        return set()
    last_two_actions = recent_actions[-2:]
    if any(action.focus_requirement_id != current_focus_requirement_id for action in last_two_actions):
        return set()
    primary_tools = [_action_primary_tool_name(action) for action in last_two_actions]
    if any(tool_name not in _INEFFECTIVE_PROGRESS_TOOLS for tool_name in primary_tools):
        return set()
    if len(set(primary_tools)) != 1:
        return set()
    if any(action.focus_status_after != "unsatisfied" for action in last_two_actions):
        return set()
    changed_id_overlap = set(last_two_actions[0].changed_ids) & set(last_two_actions[1].changed_ids)
    if not changed_id_overlap:
        # Hard fallback: if two consecutive same-tool attempts for the same focus
        # both produced no object-level changes, force a focus switch in the next
        # turn instead of repeating the same ineffective strategy.
        if all(not action.changed_ids for action in last_two_actions):
            return {current_focus_requirement_id}
        return set()
    return {current_focus_requirement_id}


def _build_role_bindings(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    previous_bindings: dict[str, str] | None = None,
) -> dict[str, str]:
    role_bindings = dict(previous_bindings or {})
    objects = collect_scene_object_views(scene)
    if not objects:
        return role_bindings

    bed_candidates = match_objects("bed", objects)
    desk_candidates = match_objects("desk", objects)

    for requirement in design_brief.requirements:
        verifier_constraint = getattr(requirement, "verifier_constraint", None)
        candidate_refs: list[tuple[str, str, str, str]] = []
        if verifier_constraint is not None:
            for ref in (
                getattr(verifier_constraint, "subject", None),
                getattr(verifier_constraint, "object", None),
            ):
                if ref is None:
                    continue
                candidate_refs.append(
                    (
                        str(getattr(ref, "role", "") or "").strip(),
                        str(getattr(ref, "description", "") or "").strip(),
                        str(getattr(ref, "semantic_type", "") or "").strip(),
                        str(getattr(ref, "canonical_type", "") or "").strip(),
                    )
                )
        for role, description, semantic_type, canonical_type in candidate_refs:
            if not role or role in role_bindings:
                continue
            candidates = _match_role_binding_candidates(
                objects,
                role=role,
                description=description,
                semantic_type=semantic_type,
                canonical_type=canonical_type,
            )
            chosen = _select_role_candidate(role, candidates, bed_candidates, desk_candidates)
            if chosen is not None:
                role_bindings[role] = chosen.uid
    return role_bindings


def _match_role_binding_candidates(
    objects: list[Any],
    *,
    role: str,
    description: str,
    semantic_type: str,
    canonical_type: str,
) -> list[Any]:
    label = description or semantic_type.replace("_", " ") or canonical_type or role.replace("_", " ")
    semantic_matches = [
        item for item in objects if semantic_type and str(getattr(item, "semantic_type", "") or "").strip() == semantic_type
    ]
    primary_matches = _dedupe_object_views(
        [
            *semantic_matches,
            *(match_objects(label, objects) if label else []),
            *(match_objects(semantic_type.replace("_", " "), objects) if semantic_type else []),
        ]
    )
    if primary_matches:
        return primary_matches
    if canonical_type and role in _ROLE_CANONICAL_FALLBACK_ALLOWLIST:
        return _dedupe_object_views(match_objects(canonical_type, objects))
    return []


def _dedupe_object_views(items: list[Any]) -> list[Any]:
    deduped: list[Any] = []
    seen_ids: set[str] = set()
    for item in items:
        uid = str(getattr(item, "uid", "") or "").strip()
        if uid and uid in seen_ids:
            continue
        if uid:
            seen_ids.add(uid)
        deduped.append(item)
    return deduped


def _select_role_candidate(
    role: str,
    candidates: list[Any],
    bed_candidates: list[Any],
    desk_candidates: list[Any],
) -> Any | None:
    if not candidates:
        return None
    if role == "bed_anchor":
        return bed_candidates[0] if bed_candidates else candidates[0]
    if role in {"left_nightstand", "right_nightstand"} and bed_candidates:
        bed = bed_candidates[0]
        directional = [
            candidate
            for candidate in candidates
            if (candidate.center_x < bed.center_x if role == "left_nightstand" else candidate.center_x > bed.center_x)
        ]
        if directional:
            directional.sort(key=lambda item: abs(item.center_x - bed.center_x) + abs(item.center_z - bed.center_z))
            return directional[0]
    if role == "desk_bookshelf" and desk_candidates:
        desk = desk_candidates[0]
        ranked = sorted(
            candidates,
            key=lambda item: (
                0 if item.center_y >= desk.top_y else 1,
                abs(item.center_x - desk.center_x) + abs(item.center_z - desk.center_z),
            ),
        )
        if ranked:
            return ranked[0]
    return candidates[0]


def _extract_anchor_objects(scene: dict[str, Any], room_type: str = "") -> list[str]:
    normalized_room_type = str(room_type or scene.get("room_type") or "").strip().lower()
    room_keywords = _ROOM_TYPE_ANCHOR_KEYWORDS.get(normalized_room_type)
    if not room_keywords:
        anchors: list[str] = []
        for obj in iter_scene_objects(scene):
            object_id = _get_object_id(obj)
            if not object_id:
                continue
            description = _get_object_description(obj)
            if any(keyword in description for keyword in _ANCHOR_KEYWORDS):
                anchors.append(object_id)
        return _dedupe_preserve_order(anchors)

    max_anchors = _ROOM_TYPE_MAX_ANCHORS.get(normalized_room_type, 2)
    scene_objects = list(iter_scene_objects(scene))
    anchors: list[str] = []
    seen_ids: set[str] = set()

    for keyword in room_keywords:
        for obj in scene_objects:
            object_id = _get_object_id(obj)
            if not object_id or object_id in seen_ids:
                continue
            description = _get_object_description(obj)
            if keyword in description:
                anchors.append(object_id)
                seen_ids.add(object_id)
                break
        if len(anchors) >= max_anchors:
            break

    return anchors


def _build_scene_summary(
    scene: dict[str, Any], anchor_objects: list[str], issues: list[str]
) -> list[str]:
    summary: list[str] = []
    if not scene.get("objects"):
        summary.append("the scene is currently empty")
    for anchor_id in anchor_objects[:2]:
        summary.append(f"{anchor_id} is treated as a scene anchor")
    for issue in issues[:2]:
        if issue not in summary:
            summary.append(issue)
    if not summary:
        summary.append("the scene contains editable objects")
    return summary[:5]


def _build_protected_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    anchor_objects: list[str],
    target_ids: list[str],
    *,
    role_bindings: dict[str, str] | None = None,
) -> list[str]:
    scale_target_ids = _collect_scale_edit_target_ids(design_brief, scene, role_bindings=role_bindings)
    preserve_ids = _collect_preserve_target_ids(design_brief, scene, scale_target_ids=scale_target_ids)
    protected = [*anchor_objects, *preserve_ids]
    target_set = set(target_ids)
    scale_target_set = set(scale_target_ids)

    return [
        object_id
        for object_id in _dedupe_preserve_order(protected)
        if object_id not in target_set or object_id in scale_target_set
    ]


def _build_transform_protected_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    target_ids: list[str],
    *,
    role_bindings: dict[str, str] | None = None,
) -> list[str]:
    scale_target_set = set(
        _collect_scale_edit_target_ids(design_brief, scene, role_bindings=role_bindings)
    )
    target_set = set(target_ids)
    full_preserve_ids, _ = _partition_preserve_target_ids(
        design_brief, scene, scale_target_ids=scale_target_set
    )
    return [
        object_id
        for object_id in full_preserve_ids
        if object_id not in target_set and object_id not in scale_target_set
    ]


def _build_position_protected_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    target_ids: list[str],
    *,
    role_bindings: dict[str, str] | None = None,
) -> list[str]:
    scale_target_set = set(
        _collect_scale_edit_target_ids(design_brief, scene, role_bindings=role_bindings)
    )
    target_set = set(target_ids)
    full_preserve_ids, position_only_ids = _partition_preserve_target_ids(
        design_brief, scene, scale_target_ids=scale_target_set
    )
    full_preserve_set = set(full_preserve_ids)
    position_protected = [
        *position_only_ids,
        *(
            object_id
            for object_id in full_preserve_ids
            if object_id in scale_target_set
        ),
    ]
    return [
        object_id
        for object_id in _dedupe_preserve_order(position_protected)
        if (object_id in scale_target_set)
        or (object_id not in target_set and object_id not in full_preserve_set)
    ]


_POSITION_ONLY_PRESERVE_PHRASES = (
    "position unchanged",
    "position fixed",
    "keep its position",
    "keep the position",
    "same position",
    "in place",
    "where it is",
    "same location",
    "location unchanged",
    "do not move",
    "don't move",
    "without moving",
    "位置不变",
    "保持位置",
    "原地",
)
_SIZE_PRESERVE_PHRASES = (
    "size unchanged",
    "keep its size",
    "same size",
    "do not scale",
    "don't scale",
    "do not resize",
    "don't resize",
    "dimensions unchanged",
)
_SCALE_REQUIREMENT_PATTERNS = (
    "scale ",
    "resize ",
    "enlarge ",
    "larger",
    "smaller",
    "wider",
    "taller",
    "deeper",
    "percent larger",
    "percent smaller",
    "% larger",
    "% smaller",
)


def _is_position_only_preserve_text(text: str) -> bool:
    lowered = str(text or "").strip().lower()
    if not lowered:
        return False
    if any(phrase in lowered for phrase in _SIZE_PRESERVE_PHRASES):
        return False
    return any(phrase in lowered for phrase in _POSITION_ONLY_PRESERVE_PHRASES) or (
        "position" in lowered and ("keep" in lowered or "preserve" in lowered or "unchanged" in lowered or "fixed" in lowered)
    )


def _is_scale_requirement(requirement: Any) -> bool:
    edit_constraint = getattr(requirement, "edit_constraint", None)
    if edit_constraint is not None and getattr(edit_constraint, "operation", "") == "scale":
        return True
    if getattr(requirement, "type", "") not in {"edit", "hard"}:
        return False
    lowered = str(getattr(requirement, "text", "") or "").strip().lower()
    return any(pattern in lowered for pattern in _SCALE_REQUIREMENT_PATTERNS)


def _collect_scale_edit_target_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    *,
    role_bindings: dict[str, str] | None = None,
) -> list[str]:
    scene_views = collect_scene_object_views(scene)
    existing_ids = {view.uid for view in scene_views if view.uid}
    bindings = role_bindings or {}
    targets: list[str] = []

    for requirement in design_brief.requirements:
        if not _is_scale_requirement(requirement):
            continue
        edit_constraint = getattr(requirement, "edit_constraint", None)
        edit_target = getattr(edit_constraint, "target", None) if edit_constraint is not None else None
        matched_any = False

        if edit_target is not None:
            for raw_uid in (
                getattr(edit_target, "uid", ""),
                bindings.get(getattr(edit_target, "role", ""), ""),
            ):
                if isinstance(raw_uid, str) and raw_uid in existing_ids:
                    targets.append(raw_uid)
                    matched_any = True

            if not matched_any:
                for label_attr in ("description", "label", "semantic_type", "canonical_type"):
                    raw_label = str(getattr(edit_target, label_attr, "") or "").replace("_", " ").strip()
                    if not raw_label:
                        continue
                    matches = match_objects(raw_label, scene_views)
                    if matches:
                        targets.extend(item.uid for item in matches if item.uid)
                        matched_any = True
                        break

        if not matched_any:
            req_text = str(getattr(requirement, "text", "") or "").lower()
            for obj in iter_scene_objects(scene):
                object_id = _get_object_id(obj)
                description = _get_object_description(obj)
                if object_id and (
                    object_id.lower() in req_text
                    or (description and description in req_text)
                    or _object_matches_preserve_text(description, req_text)
                ):
                    targets.append(object_id)

    return _dedupe_preserve_order(targets)


def _partition_preserve_target_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    *,
    scale_target_ids: set[str] | list[str] = (),
) -> tuple[list[str], list[str]]:
    full_protected: list[str] = []
    position_only_protected: list[str] = []
    scale_targets = list(scale_target_ids)

    for requirement in design_brief.requirements:
        if requirement.type != "preserve":
            continue
        text = requirement.text.lower()
        is_position_only = _is_position_only_preserve_text(text)
        matched_for_req: list[str] = []
        for obj in iter_scene_objects(scene):
            object_id = _get_object_id(obj)
            description = _get_object_description(obj)
            if object_id and (
                object_id.lower() in text
                or (description and description in text)
                or _object_matches_preserve_text(description, text)
            ):
                matched_for_req.append(object_id)

        if not matched_for_req and is_position_only and scale_targets:
            # Pronoun-based position preservation (e.g., "Keep its position unchanged.")
            # binds to the explicit scale target(s) rather than locking unrelated objects.
            matched_for_req = list(scale_targets)

        if is_position_only:
            position_only_protected.extend(matched_for_req)
        else:
            full_protected.extend(matched_for_req)

    # Also protect position if the scale requirement itself embeds a position-only clause
    # (e.g., "Make the coffee table 20% larger while keeping its position unchanged.").
    for requirement in design_brief.requirements:
        if _is_scale_requirement(requirement) and _is_position_only_preserve_text(requirement.text):
            position_only_protected.extend(scale_targets)

    return _dedupe_preserve_order(full_protected), _dedupe_preserve_order(position_only_protected)


def _collect_preserve_target_ids(
    design_brief: DesignBrief,
    scene: dict[str, Any],
    *,
    scale_target_ids: set[str] | list[str] = (),
) -> list[str]:
    full_protected, position_only_protected = _partition_preserve_target_ids(
        design_brief, scene, scale_target_ids=scale_target_ids
    )
    return _dedupe_preserve_order([*full_protected, *position_only_protected])


def _object_matches_preserve_text(description: str, preserve_text: str) -> bool:
    return any(
        keyword in preserve_text and keyword in description
        for keyword in _COMMON_OBJECT_KEYWORDS
    )


def _extract_target_ids(
    tool_calls: list[dict[str, Any]], execution_result: ExecutionResult
) -> list[str]:
    target_ids = list(execution_result.changed_ids)
    for tool_call in tool_calls:
        arguments = tool_call.get("arguments", {})
        if not isinstance(arguments, dict):
            continue
        for key in _TARGET_ARGUMENT_KEYS:
            value = arguments.get(key)
            if isinstance(value, str) and value:
                target_ids.append(value)
    return _dedupe_preserve_order(target_ids)


def _summarize_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    if not tool_calls:
        return "executed no tool calls"
    names = [
        tool_call.get("name", "unknown_tool")
        for tool_call in tool_calls
        if tool_call.get("name") != "terminate"
    ]
    if not names:
        return "issued terminate"
    counts = Counter(names)
    return ", ".join(f"{name} x{count}" for name, count in counts.items())


def _summarize_recent_action(
    *,
    tool_calls: list[dict[str, Any]],
    attempted_tool_names: list[str],
    degraded_from_tools: list[str],
    degraded_to_tools: list[str],
) -> str:
    executed_summary = _summarize_tool_calls(tool_calls)
    if not attempted_tool_names:
        return executed_summary
    attempted_counts = Counter(attempted_tool_names)
    attempted_summary = ", ".join(
        f"{name} x{count}" for name, count in attempted_counts.items()
    )
    if degraded_from_tools and degraded_to_tools:
        degraded_pairs = Counter(zip(degraded_from_tools, degraded_to_tools))
        degraded_summary = ", ".join(
            f"{from_tool}->{to_tool} x{count}"
            for (from_tool, to_tool), count in degraded_pairs.items()
        )
        return f"attempted {attempted_summary}; executed {executed_summary}; degraded {degraded_summary}"
    if attempted_summary == executed_summary:
        return executed_summary
    return f"attempted {attempted_summary}; executed {executed_summary}"


def _extract_tool_names(tool_calls: list[dict[str, Any]]) -> list[str]:
    names = [
        str(tool_call.get("name") or "").strip()
        for tool_call in tool_calls
        if str(tool_call.get("name") or "").strip() and tool_call.get("name") != "terminate"
    ]
    return _dedupe_preserve_order(names)


def _primary_tool_name(tool_names: list[str]) -> str:
    return tool_names[0] if tool_names else ""


def _extract_blocked_tool_names(blocked_tool_calls: list[BlockedToolCall]) -> list[str]:
    names: list[str] = []
    for blocked_tool_call in blocked_tool_calls:
        tool_call = blocked_tool_call.tool_call
        if not isinstance(tool_call, dict):
            continue
        tool_name = str(tool_call.get("name") or "").strip()
        if tool_name:
            names.append(tool_name)
    return _dedupe_preserve_order(names)


def _extract_blocked_reasons(blocked_tool_calls: list[BlockedToolCall]) -> list[str]:
    reasons = [
        str(blocked_tool_call.reason).strip()
        for blocked_tool_call in blocked_tool_calls
        if str(blocked_tool_call.reason).strip()
    ]
    return _dedupe_preserve_order(reasons)


def _extract_degraded_tool_info(
    degradation_events: list[ToolDegradation],
) -> tuple[list[str], list[str], list[str]]:
    from_tools: list[str] = []
    to_tools: list[str] = []
    reasons: list[str] = []
    for event in degradation_events:
        original_tool_name = str(event.original_tool_name or "").strip()
        fallback_tool_name = str(event.fallback_tool_name or "").strip()
        reason = str(event.reason or "").strip()
        if original_tool_name:
            from_tools.append(original_tool_name)
        if fallback_tool_name:
            to_tools.append(fallback_tool_name)
        if reason:
            reasons.append(reason)
    return (
        _dedupe_preserve_order(from_tools),
        _dedupe_preserve_order(to_tools),
        _dedupe_preserve_order(reasons),
    )


def _action_primary_tool_name(action: RecentAction) -> str:
    return _primary_tool_name(action.attempted_tool_names or action.tool_names)


def _classify_execution_result(execution_result: ExecutionResult) -> str:
    if execution_result.success and not execution_result.failed_reasons:
        return "success"
    if execution_result.changed_ids:
        return "partial"
    return "failed"


def _get_requirement_status(feedback: Feedback, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for item in feedback.requirement_status:
        if item.id == requirement_id:
            return item.status
    return ""


def _get_requirement_failure_mode(feedback: Feedback, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for item in feedback.requirement_status:
        if item.id == requirement_id:
            return str(getattr(item, "failure_mode", "") or "").strip()
    return ""


def _resolve_unsatisfied_dependency_focus_requirement_id(
    *,
    feedback: Feedback,
    requirements_by_id: dict[str, Requirement],
    pending_requirement_ids: set[str],
    focus_requirement_id: str,
    blocked_requirement_ids: set[str],
) -> str:
    if not focus_requirement_id or focus_requirement_id not in pending_requirement_ids:
        return ""
    failure_mode = _get_requirement_failure_mode(feedback, focus_requirement_id)
    if failure_mode not in {"missing_subject", "missing_object"}:
        return ""
    focus_requirement = requirements_by_id.get(focus_requirement_id)
    if focus_requirement is None or _get_constraint_kind(focus_requirement) != "placement":
        return ""
    target_role = _get_requirement_subject_role(focus_requirement) if failure_mode == "missing_subject" else _get_requirement_object_role(focus_requirement)
    dependency_ids = list(getattr(focus_requirement, "depends_on_requirement_ids", []) or [])
    prioritized_ids = []
    for dependency_id in dependency_ids:
        dependency_requirement = requirements_by_id.get(dependency_id)
        if dependency_requirement is None:
            continue
        dependency_role = _get_requirement_subject_role(dependency_requirement)
        if target_role and dependency_role == target_role:
            prioritized_ids.append(dependency_id)
    prioritized_ids.extend(dependency_ids)
    for dependency_id in prioritized_ids:
        if dependency_id not in pending_requirement_ids or dependency_id in blocked_requirement_ids:
            continue
        dependency_requirement = requirements_by_id.get(dependency_id)
        if _is_requirement_focus_eligible(
            requirement=dependency_requirement,
            requirements_by_id=requirements_by_id,
            pending_requirement_ids=pending_requirement_ids,
        ):
            return dependency_id
    return ""


def _is_requirement_focus_eligible(
    *,
    requirement: Requirement | None,
    requirements_by_id: dict[str, Requirement],
    pending_requirement_ids: set[str],
) -> bool:
    if requirement is None:
        return False
    if requirement.type == "edit":
        return not any(
            requirements_by_id.get(req_id) is not None
            and requirements_by_id[req_id].type == "hard"
            for req_id in pending_requirement_ids
        )
    if requirement.type != "hard":
        return True
    constraint_kind = _get_constraint_kind(requirement)
    if constraint_kind == "entity":
        return True
    if constraint_kind == "placement":
        dependency_ids = list(getattr(requirement, "depends_on_requirement_ids", []) or [])
        return all(
            dependency_id not in pending_requirement_ids
            for dependency_id in dependency_ids
            if dependency_id in requirements_by_id
        )
    if constraint_kind == "layout":
        return not any(
            req_id in pending_requirement_ids
            and _get_constraint_kind(requirements_by_id.get(req_id)) in {"entity", "placement"}
            and req_id != requirement.id
            for req_id in requirements_by_id
        )
    return True


def _get_constraint_kind(requirement: Requirement | None) -> str:
    if requirement is None:
        return ""
    if requirement.type == "edit":
        return "edit"
    if requirement.type != "hard":
        return ""
    explicit = str(getattr(requirement, "constraint_kind", "") or "").strip().lower()
    if explicit in {"entity", "placement", "layout", "edit"}:
        return explicit
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    if verifier_constraint is None:
        return "layout"
    predicate = str(getattr(verifier_constraint, "predicate", "") or "").strip().lower()
    if predicate in {"count", "exists"}:
        return "entity"
    if predicate:
        return "placement"
    return "layout"


def _get_requirement_subject_role(requirement: Requirement | None) -> str:
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    subject = getattr(verifier_constraint, "subject", None)
    return str(getattr(subject, "role", "") or "").strip()


def _get_requirement_object_role(requirement: Requirement | None) -> str:
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    object_ref = getattr(verifier_constraint, "object", None)
    return str(getattr(object_ref, "role", "") or "").strip()


def _get_object_id(obj: dict[str, Any]) -> str:
    return get_object_instance_id(obj)


def _get_object_description(obj: dict[str, Any]) -> str:
    for key in ("desc", "object_description", "name", "category"):
        value = obj.get(key)
        if isinstance(value, str) and value:
            return value.lower()
    return ""


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered
