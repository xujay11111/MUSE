from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal

from utils.scene_ids import ensure_scene_object_uids, iter_scene_objects

from .object_types import infer_canonical_type, infer_semantic_type
from .schemas import (
    DesignBrief,
    Feedback,
    FeedbackIssue,
    Requirement,
    RequirementStatus,
    VERIFIER_SUPPORTED_PREDICATES,
)
from .spatial_constraints import (
    SpatialObjectView,
    SpatialRoomContext,
    aabb_overlap_ratio_xz,
    build_room_context,
    center_distance,
    collect_scene_object_views,
    direction_relation_holds,
    match_objects,
    minimal_angle_difference_degrees,
    min_distance_to_walls,
    normalize_tokens,
)


VerificationStatus = Literal["satisfied", "unsatisfied", "unknown"]

_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_ROLE_DIRECTION_TOLERANCE = 0.05
_UNSAFE_RAW_TEXT_LABEL_PATTERNS = (
    r"\bcenter(?:ed|ing)?\b",
    r"\balong the\b",
    r"\bback of the\b",
    r"\bfacing\b",
    r"\babove\b",
    r"\bbelow\b",
    r"\bunder\b",
    r"\binside\b",
    r"\bnext to\b",
    r"\bcorner\b",
    r"\bfoot of the\b",
    r"\bnear the\b",
    r"\bby the\b",
    r"\bside of the room\b",
    r"\blean(?:ing|s)?\b",
)
_UNSAFE_RAW_TEXT_LABEL_WORDS = {"area", "layout", "section", "space", "zone"}
_PRIMARY_REQUIREMENT_TYPES = {"hard", "edit"}
_ROLE_CANONICAL_FALLBACK_ALLOWLIST = {
    "bed_anchor",
    "left_nightstand",
    "right_nightstand",
    "desk_bookshelf",
}

@dataclass(slots=True)
class HardRequirementVerifierConfig:
    near_ratio: float = 0.35
    far_ratio: float = 0.45
    center_ratio: float = 0.25
    against_wall_distance_max: float = 0.18
    direction_tolerance: float = 0.10
    on_top_vertical_tolerance: float = 0.12
    on_top_overlap_ratio_min: float = 0.20
    under_support_vertical_clearance_min: float = 0.05
    under_support_overlap_ratio_min: float = 0.20
    under_support_center_below_tolerance: float = 0.02
    parallel_tolerance_degrees: float = 15.0


@dataclass(slots=True)
class ParsedHardRequirement:
    predicate: str
    raw_text: str
    subject_label: str = ""
    object_label: str = ""
    subject_semantic_type: str = ""
    object_semantic_type: str = ""
    subject_canonical_type: str = ""
    object_canonical_type: str = ""
    subject_role: str = ""
    object_role: str = ""
    count: int | None = None


@dataclass(slots=True)
class HardRequirementVerificationResult:
    requirement_id: str
    status: VerificationStatus
    reason: str
    predicate: str = ""
    failure_mode: str = ""
    matched_subject_ids: list[str] = field(default_factory=list)
    matched_object_ids: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    repair_hint: str = ""


def is_requirement_rule_verifiable(requirement: Requirement) -> bool:
    if requirement.type == "edit":
        return _is_edit_requirement_rule_verifiable(requirement)
    if requirement.type != "hard":
        return False
    return _parse_requirement(requirement) is not None


def get_requirement_verification_mode(requirement: Requirement) -> str:
    if requirement.type not in _PRIMARY_REQUIREMENT_TYPES:
        return ""
    return "rule_based" if is_requirement_rule_verifiable(requirement) else "model_judged"


class APIRuleBasedHardRequirementVerifier:
    """Verify a subset of hard requirements using deterministic geometry rules."""

    def __init__(self, config: HardRequirementVerifierConfig | None = None):
        self.config = config or HardRequirementVerifierConfig()

    def verify_requirement(
        self,
        requirement: Requirement,
        scene: dict[str, Any],
    ) -> HardRequirementVerificationResult:
        if requirement.type == "edit":
            return _verify_edit_requirement(requirement, scene)
        if requirement.type != "hard":
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unknown",
                reason="requirement is not hard",
            )

        parsed = _parse_requirement(requirement)
        if parsed is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unknown",
                reason="no verifier rule matches this hard requirement yet",
            )

        scene = ensure_scene_object_uids(deepcopy(scene))
        objects = collect_scene_object_views(scene)
        room = build_room_context(scene)
        return _verify_parsed_requirement(
            requirement=requirement,
            parsed=parsed,
            objects=objects,
            room=room,
            config=self.config,
        )

    def verify_requirements(
        self,
        design_brief: DesignBrief,
        scene: dict[str, Any],
    ) -> list[HardRequirementVerificationResult]:
        return [
            self.verify_requirement(requirement, scene)
            for requirement in design_brief.requirements
            if requirement.type in _PRIMARY_REQUIREMENT_TYPES
        ]

    def reconcile_feedback(
        self,
        design_brief: DesignBrief,
        scene: dict[str, Any],
        feedback: Feedback,
    ) -> Feedback:
        verification_results = {
            item.requirement_id: item
            for item in self.verify_requirements(design_brief, scene)
            if item.status != "unknown"
        }
        if not verification_results:
            return feedback

        primary_ids = {
            requirement.id
            for requirement in design_brief.requirements
            if requirement.type in _PRIMARY_REQUIREMENT_TYPES
        }
        rule_verifiable_ids = {
            requirement.id
            for requirement in design_brief.requirements
            if requirement.type in _PRIMARY_REQUIREMENT_TYPES and is_requirement_rule_verifiable(requirement)
        }
        status_by_id = {item.id: item for item in feedback.requirement_status}
        reconciled_statuses: list[RequirementStatus] = []
        seen_ids: set[str] = set()

        for requirement in design_brief.requirements:
            existing = status_by_id.get(requirement.id)
            verification = verification_results.get(requirement.id)
            reconciled_status: RequirementStatus | None = None
            if verification is not None:
                reconciled_status = RequirementStatus(
                    id=requirement.id,
                    status="satisfied" if verification.status == "satisfied" else "unsatisfied",
                    reason=verification.reason,
                    failure_mode=verification.failure_mode,
                )
            elif existing is not None:
                reconciled_status = existing
            elif requirement.id in primary_ids and requirement.id in rule_verifiable_ids:
                reconciled_status = RequirementStatus(
                    id=requirement.id,
                    status="unsatisfied",
                    reason="requirement has no verifier-supported evidence of satisfaction",
                )
            if reconciled_status is None:
                continue
            reconciled_statuses.append(reconciled_status)
            seen_ids.add(requirement.id)

        for item in feedback.requirement_status:
            if item.id in seen_ids:
                continue
            reconciled_statuses.append(item)

        verifier_issues = [
            _verification_result_to_issue(result)
            for result in verification_results.values()
            if result.status == "unsatisfied"
        ]
        merged_issues = list(feedback.issues)
        merged_issues.extend(verifier_issues)

        return Feedback(
            requirement_status=reconciled_statuses,
            issues=merged_issues,
            suggested_next_focus_requirement_id=feedback.suggested_next_focus_requirement_id,
            should_terminate=feedback.should_terminate,
            terminate_reason=feedback.terminate_reason,
        )


def _is_edit_requirement_rule_verifiable(requirement: Requirement) -> bool:
    edit_constraint = getattr(requirement, "edit_constraint", None)
    if edit_constraint is None:
        return False
    operation = str(getattr(edit_constraint, "operation", "") or "").strip().lower()
    params = dict(getattr(edit_constraint, "params", {}) or {})
    if operation == "remove":
        return True
    if operation == "scale":
        return bool(params.get("baseline_size"))
    if operation == "replace":
        return bool(params.get("new_description"))
    if operation == "move":
        return (
            str(params.get("mode") or "").strip().lower() == "relation"
            and str(params.get("relation") or "").strip().lower() in {"near", "left_of", "right_of", "front_of", "behind"}
            and bool(params.get("reference_description") or params.get("reference_uid"))
        )
    if operation == "rotate":
        mode = str(params.get("mode") or "").strip().lower()
        if mode == "delta_degrees":
            return bool(params.get("baseline_yaw") is not None and params.get("delta_degrees") is not None)
        if mode in {"face_object", "parallel_to_object"}:
            return bool(params.get("reference_description") or params.get("reference_uid"))
    return False


def _verify_edit_requirement(
    requirement: Requirement,
    scene: dict[str, Any],
) -> HardRequirementVerificationResult:
    edit_constraint = getattr(requirement, "edit_constraint", None)
    if edit_constraint is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement.id,
            status="unknown",
            reason="requirement has no edit constraint",
        )

    scene = ensure_scene_object_uids(deepcopy(scene))
    objects = collect_scene_object_views(scene)
    operation = str(getattr(edit_constraint, "operation", "") or "").strip().lower()
    target = getattr(edit_constraint, "target", None)
    target_uid = str(getattr(target, "uid", "") or "").strip()
    target_label = (
        str(getattr(target, "description", "") or "").strip()
        or str(getattr(target, "canonical_type", "") or "").strip().replace("_", " ")
        or str(getattr(target, "semantic_type", "") or "").strip().replace("_", " ")
    )
    target_semantic_type = str(getattr(target, "semantic_type", "") or "").strip()
    target_canonical_type = str(getattr(target, "canonical_type", "") or "").strip()
    target_role = str(getattr(target, "role", "") or "").strip()
    params = dict(getattr(edit_constraint, "params", {}) or {})
    current_target = _resolve_edit_target_object(
        objects,
        target_uid,
        target_label,
        semantic_type=target_semantic_type,
        canonical_type=target_canonical_type,
        role=target_role,
    )

    if operation == "remove":
        current_target = _resolve_remove_target_object(
            objects,
            target_uid,
            target_label,
            semantic_type=target_semantic_type,
            canonical_type=target_canonical_type,
            role=target_role,
        )
        if current_target is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="satisfied",
                reason=f"{target_label or 'target object'} does not exist in the current scene",
                predicate="remove",
                matched_subject_ids=[],
            )
        return HardRequirementVerificationResult(
            requirement_id=requirement.id,
            status="unsatisfied",
            reason=f"{current_target.desc!r} is still present in the current scene",
            predicate="remove",
            failure_mode="wrong_count",
            matched_subject_ids=[current_target.uid],
            repair_hint=f"remove {current_target.uid}",
        )

    if operation == "scale":
        if current_target is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unsatisfied",
                reason=f"{target_label or 'target object'} is missing from the current scene",
                predicate="scale",
                failure_mode="missing_subject",
            )
        baseline_size = _normalize_size_triplet(params.get("baseline_size"))
        if baseline_size is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unknown",
                reason="scale requirement has no baseline size",
                predicate="scale",
            )
        current_size = [current_target.size_x, current_target.size_y, current_target.size_z]
        axes = _normalize_scale_axes(params.get("axes"))
        axis_index = {"x": 0, "y": 1, "z": 2}
        ratios = {
            axis: (current_size[axis_index[axis]] / max(baseline_size[axis_index[axis]], 1e-6))
            for axis in axes
        }
        size_change = str(params.get("size_change") or "enlarge").strip().lower()
        ratio_target = _coerce_float(params.get("scale_ratio_target"))
        ratio_tolerance = _coerce_float(params.get("scale_ratio_tolerance")) or 0.0
        ratio_min = _coerce_float(params.get("scale_ratio_min"))
        ratio_max = _coerce_float(params.get("scale_ratio_max"))
        if size_change == "shrink":
            if ratio_max is None:
                ratio_max = ratio_target + ratio_tolerance if ratio_target is not None else 0.95
            if ratio_min is None and ratio_target is not None and ratio_tolerance > 0:
                ratio_min = max(0.0, ratio_target - ratio_tolerance)
            satisfied = all(
                ratio <= ratio_max and (ratio_min is None or ratio >= ratio_min)
                for ratio in ratios.values()
            )
        else:
            if ratio_min is None:
                ratio_min = ratio_target if ratio_target is not None else 1.1
            if ratio_max is None and ratio_target is not None and ratio_tolerance > 0:
                ratio_max = ratio_target + ratio_tolerance
            satisfied = all(
                ratio >= ratio_min and (ratio_max is None or ratio <= ratio_max)
                for ratio in ratios.values()
            )
        metrics = {
            "axis_ratios": {axis: round(value, 4) for axis, value in ratios.items()},
        }
        if ratio_target is not None:
            metrics["scale_ratio_target"] = round(ratio_target, 4)
        if ratio_min is not None:
            metrics["scale_ratio_min"] = round(ratio_min, 4)
        if ratio_max is not None:
            metrics["scale_ratio_max"] = round(ratio_max, 4)
        if satisfied:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="satisfied",
                reason=f"{current_target.desc!r} satisfies the requested scale change",
                predicate="scale",
                matched_subject_ids=[current_target.uid],
                metrics=metrics,
            )
        failure_mode = "wrong_size"
        if ratio_max is not None and any(ratio > ratio_max for ratio in ratios.values()):
            failure_mode = "overscaled"
        return HardRequirementVerificationResult(
            requirement_id=requirement.id,
            status="unsatisfied",
            reason=f"{current_target.desc!r} does not yet satisfy the requested scale change",
            predicate="scale",
            matched_subject_ids=[current_target.uid],
            metrics=metrics,
            repair_hint=f"scale {current_target.uid}",
            failure_mode=failure_mode,
        )

    if operation == "replace":
        new_description = str(params.get("new_description") or "").strip()
        baseline_new_match_count = int(params.get("baseline_new_match_count") or 0)
        replacement_matches = match_objects(new_description, objects) if new_description else []
        replacement_count = len(replacement_matches)
        current_target_raw = _find_scene_object_by_uid(scene, current_target.uid) if current_target is not None else None
        if current_target is not None and _replace_target_has_become_new_object(
            current_target=current_target,
            current_target_raw=current_target_raw,
            target_label=target_label,
            target_semantic_type=target_semantic_type,
            target_canonical_type=target_canonical_type,
            params=params,
        ):
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="satisfied",
                reason=f"target {current_target.uid!r} now matches the requested replacement object",
                predicate="replace",
                matched_subject_ids=[current_target.uid],
                matched_object_ids=[item.uid for item in replacement_matches if item.uid != current_target.uid],
            )
        if current_target is None and replacement_count > baseline_new_match_count:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="satisfied",
                reason=f"replacement object matching {new_description!r} is present and the old target is absent",
                predicate="replace",
                matched_subject_ids=[item.uid for item in replacement_matches],
            )
        return HardRequirementVerificationResult(
            requirement_id=requirement.id,
            status="unsatisfied",
            reason="replacement target has not been fully applied yet",
            predicate="replace",
            matched_subject_ids=[current_target.uid] if current_target is not None else [],
            matched_object_ids=[item.uid for item in replacement_matches],
            repair_hint="replace the target object with the requested new object",
        )

    if operation == "move":
        if current_target is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unsatisfied",
                reason=f"{target_label or 'target object'} is missing from the current scene",
                predicate="move",
                failure_mode="missing_subject",
            )
        move_result = _verify_move_edit_requirement(
            requirement_id=requirement.id,
            current_target=current_target,
            objects=objects,
            scene=scene,
            params=params,
        )
        if move_result is not None:
            return move_result

    if operation == "rotate":
        if current_target is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement.id,
                status="unsatisfied",
                reason=f"{target_label or 'target object'} is missing from the current scene",
                predicate="rotate",
                failure_mode="missing_subject",
            )
        rotate_result = _verify_rotate_edit_requirement(
            requirement_id=requirement.id,
            current_target=current_target,
            objects=objects,
            params=params,
        )
        if rotate_result is not None:
            return rotate_result

    return HardRequirementVerificationResult(
        requirement_id=requirement.id,
        status="unknown",
        reason="no verifier rule matches this edit requirement yet",
        predicate=operation,
    )


def _verify_move_edit_requirement(
    *,
    requirement_id: str,
    current_target: SpatialObjectView,
    objects: list[SpatialObjectView],
    scene: dict[str, Any],
    params: dict[str, Any],
) -> HardRequirementVerificationResult | None:
    mode = str(params.get("mode") or "").strip().lower()
    relation = str(params.get("relation") or "").strip().lower()
    if mode != "relation" or relation not in {"near", "left_of", "right_of", "front_of", "behind"}:
        return None
    reference_object = _resolve_edit_reference_object(objects, params)
    if reference_object is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="reference object for move edit is missing from the current scene",
            predicate="move",
            failure_mode="missing_object",
        )
    if relation == "near":
        room = build_room_context(scene)
        if room is None:
            return HardRequirementVerificationResult(
                requirement_id=requirement_id,
                status="unknown",
                reason="room geometry is unavailable for move relation verification",
                predicate="move",
            )
        threshold = room.scale * HardRequirementVerifierConfig().near_ratio
        distance = center_distance(current_target, reference_object)
        satisfied = distance <= threshold
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="satisfied" if satisfied else "unsatisfied",
            reason=(
                f"{current_target.desc!r} is near {reference_object.desc!r}"
                if satisfied
                else f"{current_target.desc!r} is not yet near {reference_object.desc!r}"
            ),
            predicate="move",
            failure_mode="" if satisfied else "wrong_relation",
            matched_subject_ids=[current_target.uid],
            matched_object_ids=[reference_object.uid],
            metrics={"distance_m": round(distance, 4), "threshold_m": round(threshold, 4)},
            repair_hint="" if satisfied else f"reposition {current_target.uid} near {reference_object.uid}",
        )
    satisfied = direction_relation_holds(relation, current_target, reference_object, HardRequirementVerifierConfig().direction_tolerance)
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="satisfied" if satisfied else "unsatisfied",
        reason=(
            f"{current_target.desc!r} satisfies {relation!r} relative to {reference_object.desc!r}"
            if satisfied
            else f"{current_target.desc!r} does not yet satisfy {relation!r} relative to {reference_object.desc!r}"
        ),
        predicate="move",
        failure_mode="" if satisfied else "wrong_relation",
        matched_subject_ids=[current_target.uid],
        matched_object_ids=[reference_object.uid],
        repair_hint="" if satisfied else f"reposition {current_target.uid} {relation} {reference_object.uid}",
    )


def _verify_rotate_edit_requirement(
    *,
    requirement_id: str,
    current_target: SpatialObjectView,
    objects: list[SpatialObjectView],
    params: dict[str, Any],
) -> HardRequirementVerificationResult | None:
    mode = str(params.get("mode") or "").strip().lower()
    tolerance_degrees = float(params.get("tolerance_degrees") or 15.0)
    if mode == "delta_degrees":
        baseline_yaw = _coerce_optional_float(params.get("baseline_yaw"))
        delta_degrees = _coerce_optional_float(params.get("delta_degrees"))
        if baseline_yaw is None or delta_degrees is None:
            return None
        current_delta_signed = _signed_angle_difference_degrees(current_target.yaw, baseline_yaw)
        current_delta_abs = abs(current_delta_signed)
        if delta_degrees < 0:
            satisfied = abs(current_delta_signed - delta_degrees) <= tolerance_degrees
        elif delta_degrees > 0:
            satisfied = abs(current_delta_abs - abs(delta_degrees)) <= tolerance_degrees
        else:
            satisfied = abs(current_delta_signed) <= tolerance_degrees
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="satisfied" if satisfied else "unsatisfied",
            reason=(
                f"{current_target.desc!r} satisfies the requested rotation change"
                if satisfied
                else f"{current_target.desc!r} does not yet satisfy the requested rotation change"
            ),
            predicate="rotate",
            failure_mode="" if satisfied else "wrong_relation",
            matched_subject_ids=[current_target.uid],
            metrics={
                "current_delta_deg": round(current_delta_signed, 4),
                "target_delta_deg": round(delta_degrees, 4),
                "tolerance_deg": round(tolerance_degrees, 4),
            },
            repair_hint="" if satisfied else f"rotate {current_target.uid}",
        )
    reference_object = _resolve_edit_reference_object(objects, params)
    if reference_object is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="reference object for rotate edit is missing from the current scene",
            predicate="rotate",
            failure_mode="missing_object",
        )
    if mode == "parallel_to_object":
        yaw_diff = minimal_angle_difference_degrees(current_target.yaw, reference_object.yaw)
        satisfied = yaw_diff <= tolerance_degrees
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="satisfied" if satisfied else "unsatisfied",
            reason=(
                f"{current_target.desc!r} is parallel to {reference_object.desc!r}"
                if satisfied
                else f"{current_target.desc!r} is not yet parallel to {reference_object.desc!r}"
            ),
            predicate="rotate",
            failure_mode="" if satisfied else "wrong_relation",
            matched_subject_ids=[current_target.uid],
            matched_object_ids=[reference_object.uid],
            metrics={"yaw_diff_deg": round(yaw_diff, 4), "tolerance_deg": round(tolerance_degrees, 4)},
            repair_hint="" if satisfied else f"rotate {current_target.uid} parallel to {reference_object.uid}",
        )
    if mode == "face_object":
        desired_yaw = math.atan2(
            reference_object.center_x - current_target.center_x,
            reference_object.center_z - current_target.center_z,
        )
        yaw_diff = minimal_angle_difference_degrees(current_target.yaw, desired_yaw)
        satisfied = yaw_diff <= tolerance_degrees
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="satisfied" if satisfied else "unsatisfied",
            reason=(
                f"{current_target.desc!r} is facing {reference_object.desc!r}"
                if satisfied
                else f"{current_target.desc!r} is not yet facing {reference_object.desc!r}"
            ),
            predicate="rotate",
            failure_mode="" if satisfied else "wrong_relation",
            matched_subject_ids=[current_target.uid],
            matched_object_ids=[reference_object.uid],
            metrics={"yaw_diff_deg": round(yaw_diff, 4), "tolerance_deg": round(tolerance_degrees, 4)},
            repair_hint="" if satisfied else f"rotate {current_target.uid} to face {reference_object.uid}",
        )
    return None


def _resolve_edit_target_object(
    objects: list[SpatialObjectView],
    target_uid: str,
    target_label: str,
    *,
    semantic_type: str = "",
    canonical_type: str = "",
    role: str = "",
) -> SpatialObjectView | None:
    match_candidates = _find_edit_target_candidates(
        objects,
        target_label,
        semantic_type=semantic_type,
        canonical_type=canonical_type,
        role=role,
    )
    normalized_uid = str(target_uid or "").strip()
    if normalized_uid:
        for item in objects:
            if item.uid == normalized_uid:
                return item
    matches = match_candidates
    return matches[0] if matches else None


def _resolve_remove_target_object(
    objects: list[SpatialObjectView],
    target_uid: str,
    target_label: str,
    *,
    semantic_type: str = "",
    canonical_type: str = "",
    role: str = "",
) -> SpatialObjectView | None:
    normalized_uid = str(target_uid or "").strip()
    if normalized_uid:
        for item in objects:
            if item.uid != normalized_uid:
                continue
            if _edit_target_candidate_still_matches(
                item,
                target_label,
                semantic_type=semantic_type,
                canonical_type=canonical_type,
                role=role,
            ):
                return item
            break
    matches = _find_edit_target_candidates(
        objects,
        target_label,
        semantic_type=semantic_type,
        canonical_type=canonical_type,
        role=role,
    )
    return matches[0] if matches else None


def _find_edit_target_candidates(
    objects: list[SpatialObjectView],
    target_label: str,
    *,
    semantic_type: str = "",
    canonical_type: str = "",
    role: str = "",
) -> list[SpatialObjectView]:
    normalized_label = _normalize_match_label(target_label)
    normalized_semantic_type = _normalize_symbol(semantic_type)
    normalized_canonical_type = _normalize_match_label(canonical_type)
    normalized_role = _normalize_role_name(role)

    semantic_matches = (
        [item for item in objects if normalized_semantic_type and item.semantic_type == normalized_semantic_type]
        if normalized_semantic_type
        else []
    )
    if normalized_semantic_type:
        preferred_matches = list(semantic_matches)
    else:
        preferred_matches = _merge_match_lists(
            [
                match_objects(normalized_label, objects) if normalized_label else [],
            ]
        )
    if normalized_role in {"bed_anchor", "left_nightstand", "right_nightstand"}:
        preferred_matches = _match_requirement_objects(
            normalized_label,
            objects,
            semantic_type=normalized_semantic_type,
            canonical_type=normalized_canonical_type,
            role=normalized_role,
        )
    elif not preferred_matches and not normalized_label and not normalized_semantic_type and normalized_canonical_type:
        preferred_matches = _match_requirement_objects(
            normalized_canonical_type,
            objects,
            canonical_type=normalized_canonical_type,
        )
    return preferred_matches


def _edit_target_candidate_still_matches(
    candidate: SpatialObjectView,
    target_label: str,
    *,
    semantic_type: str = "",
    canonical_type: str = "",
    role: str = "",
) -> bool:
    singleton = [candidate]
    normalized_label = _normalize_match_label(target_label)
    normalized_semantic_type = _normalize_symbol(semantic_type)
    normalized_canonical_type = _normalize_match_label(canonical_type)
    normalized_role = _normalize_role_name(role)

    if normalized_semantic_type:
        return candidate.semantic_type == normalized_semantic_type
    if normalized_label and match_objects(normalized_label, singleton):
        return True
    if normalized_role in {"bed_anchor", "left_nightstand", "right_nightstand"}:
        return bool(
            _match_requirement_objects(
                normalized_label,
                singleton,
                semantic_type=normalized_semantic_type,
                canonical_type=normalized_canonical_type,
                role=normalized_role,
            )
        )
    if (
        normalized_canonical_type
        and _should_allow_canonical_fallback(
            normalized_label=normalized_label,
            normalized_semantic_type=normalized_semantic_type,
            normalized_canonical_type=normalized_canonical_type,
            normalized_role=normalized_role,
        )
        and match_objects(normalized_canonical_type, singleton)
    ):
        return True
    return False


def _resolve_edit_reference_object(
    objects: list[SpatialObjectView],
    params: dict[str, Any],
) -> SpatialObjectView | None:
    return _resolve_edit_target_object(
        objects,
        str(params.get("reference_uid") or "").strip(),
        str(params.get("reference_description") or "").strip(),
        semantic_type=str(params.get("reference_semantic_type") or "").strip(),
        canonical_type=str(params.get("reference_canonical_type") or "").strip(),
        role=str(params.get("reference_role") or "").strip(),
    )


def _normalize_size_triplet(raw_value: Any) -> list[float] | None:
    if not isinstance(raw_value, list) or len(raw_value) < 3:
        return None
    normalized: list[float] = []
    for item in raw_value[:3]:
        try:
            normalized.append(max(float(item), 0.0))
        except Exception:
            return None
    return normalized if len(normalized) == 3 else None


def _find_scene_object_by_uid(scene: dict[str, Any], uid: str) -> dict[str, Any] | None:
    normalized_uid = str(uid or "").strip()
    if not normalized_uid:
        return None
    for obj in iter_scene_objects(scene):
        object_uid = str(obj.get("uid") or obj.get("id") or "").strip()
        if object_uid == normalized_uid:
            return obj
    return None


def _replace_target_has_become_new_object(
    *,
    current_target: SpatialObjectView,
    current_target_raw: dict[str, Any] | None,
    target_label: str,
    target_semantic_type: str,
    target_canonical_type: str,
    params: dict[str, Any],
) -> bool:
    new_description = str(params.get("new_description") or "").strip()
    baseline_description = str(params.get("baseline_target_description") or "").strip() or target_label
    baseline_semantic_type = str(params.get("baseline_target_semantic_type") or "").strip() or target_semantic_type
    baseline_canonical_type = str(params.get("baseline_target_canonical_type") or "").strip() or target_canonical_type
    baseline_size = _normalize_size_triplet(params.get("baseline_target_size"))
    baseline_jid = str(params.get("baseline_target_jid") or "").strip()
    current_jid = str((current_target_raw or {}).get("jid") or "").strip()

    changed_signals = 0
    if baseline_jid and current_jid and current_jid != baseline_jid:
        changed_signals += 1
    if baseline_description and _normalize_replace_text(current_target.desc) != _normalize_replace_text(baseline_description):
        changed_signals += 1
    if baseline_semantic_type and current_target.semantic_type != baseline_semantic_type:
        changed_signals += 1
    if baseline_canonical_type and current_target.canonical_type != baseline_canonical_type:
        changed_signals += 1
    if baseline_size is not None:
        current_size = [current_target.size_x, current_target.size_y, current_target.size_z]
        size_changed = any(
            abs(current_size[index] - baseline_size[index]) > max(0.05, baseline_size[index] * 0.1)
            for index in range(3)
        )
        if size_changed:
            changed_signals += 1

    new_semantic_type = str(params.get("new_semantic_type") or "").strip()
    new_canonical_type = str(params.get("new_canonical_type") or "").strip()
    matches_new_type = False
    if new_semantic_type and current_target.semantic_type == new_semantic_type:
        matches_new_type = True
    if _is_informative_replace_type_token(new_canonical_type) and current_target.canonical_type == new_canonical_type:
        matches_new_type = True

    new_score = _replace_description_match_score(current_target.desc, new_description)
    baseline_score = _replace_description_match_score(current_target.desc, baseline_description)
    looks_more_like_new_object = (
        new_score >= 0.45
        or (new_score >= 0.25 and new_score > baseline_score)
    )

    no_longer_matches_old_type = False
    if baseline_semantic_type and current_target.semantic_type != baseline_semantic_type:
        no_longer_matches_old_type = True
    if baseline_canonical_type and current_target.canonical_type != baseline_canonical_type:
        no_longer_matches_old_type = True

    return changed_signals > 0 and (matches_new_type or looks_more_like_new_object) and (
        no_longer_matches_old_type or new_score > baseline_score
    )


def _normalize_replace_text(text: str) -> str:
    return " ".join(sorted(normalize_tokens(text)))


def _replace_description_match_score(current_description: str, target_description: str) -> float:
    current_tokens = normalize_tokens(current_description)
    target_tokens = normalize_tokens(target_description)
    if not current_tokens or not target_tokens:
        return 0.0
    overlap = current_tokens & target_tokens
    return len(overlap) / max(len(target_tokens), 1)


def _is_informative_replace_type_token(token: str) -> bool:
    normalized = str(token or "").strip().lower()
    if not normalized:
        return False
    return normalized not in {
        "high",
        "tall",
        "wide",
        "small",
        "large",
        "big",
        "narrow",
        "long",
        "short",
        "low",
    }


def _normalize_scale_axes(raw_value: Any) -> list[str]:
    valid_axes = {"x", "y", "z"}
    if isinstance(raw_value, str):
        candidates = [axis.strip().lower() for axis in re.split(r"[\s,|/]+", raw_value) if axis.strip()]
    elif isinstance(raw_value, list):
        candidates = [str(axis or "").strip().lower() for axis in raw_value]
    else:
        candidates = []
    normalized = [axis for axis in candidates if axis in valid_axes]
    return normalized or ["x", "y", "z"]


def _coerce_optional_float(raw_value: Any) -> float | None:
    if isinstance(raw_value, bool):
        return float(raw_value)
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _signed_angle_difference_degrees(angle_a: float, angle_b: float) -> float:
    delta = (math.degrees(angle_a - angle_b) + 180.0) % 360.0 - 180.0
    return round(delta, 6)


def _parse_requirement(requirement: Requirement) -> ParsedHardRequirement | None:
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    parsed_from_verifier_constraint = _parse_verifier_constraint(verifier_constraint)
    if parsed_from_verifier_constraint is not None:
        return parsed_from_verifier_constraint
    return _parse_hard_requirement(requirement.text)


def _parse_verifier_constraint(verifier_constraint: Any) -> ParsedHardRequirement | None:
    if verifier_constraint is None:
        return None

    predicate = _constraint_value(verifier_constraint, "predicate")
    if predicate not in VERIFIER_SUPPORTED_PREDICATES:
        return None

    subject = _constraint_member(verifier_constraint, "subject")
    subject_label, subject_semantic_type, subject_canonical_type, subject_role = _constraint_object_parts(subject)
    if not subject_label:
        return None

    qualifiers = _constraint_member(verifier_constraint, "qualifiers")
    qualifiers = qualifiers if isinstance(qualifiers, dict) else {}

    if predicate == "count":
        expected_count = _coerce_optional_int(qualifiers.get("expected_count"))
        if expected_count is None:
            return None
        return _build_parsed_requirement(
            predicate="count",
            raw_text=subject_label,
            subject_label=subject_label,
            subject_semantic_type=subject_semantic_type,
            subject_canonical_type=subject_canonical_type,
            subject_role=subject_role,
            count=expected_count,
        )
    if predicate == "exists":
        return _build_parsed_requirement(
            predicate="exists",
            raw_text=subject_label,
            subject_label=subject_label,
            subject_semantic_type=subject_semantic_type,
            subject_canonical_type=subject_canonical_type,
            subject_role=subject_role,
        )
    if predicate == "against_wall":
        return _build_parsed_requirement(
            predicate="against_wall",
            raw_text=f"{subject_label} against wall",
            subject_label=subject_label,
            subject_semantic_type=subject_semantic_type,
            subject_canonical_type=subject_canonical_type,
            subject_role=subject_role,
        )

    object_ref = _constraint_member(verifier_constraint, "object")
    object_label, object_semantic_type, object_canonical_type, object_role = _constraint_object_parts(object_ref)
    if not object_label:
        return None
    return _build_parsed_requirement(
        predicate=predicate,
        raw_text=f"{subject_label} {predicate} {object_label}",
        subject_label=subject_label,
        object_label=object_label,
        subject_semantic_type=subject_semantic_type,
        object_semantic_type=object_semantic_type,
        subject_canonical_type=subject_canonical_type,
        object_canonical_type=object_canonical_type,
        subject_role=subject_role,
        object_role=object_role,
    )


def _constraint_member(container: Any, key: str) -> Any:
    if isinstance(container, dict):
        return container.get(key)
    return getattr(container, key, None)


def _constraint_value(container: Any, key: str) -> str:
    value = _constraint_member(container, key)
    return str(value or "").strip()


def _constraint_object_parts(raw_value: Any) -> tuple[str, str, str, str]:
    if raw_value is None:
        return "", "", "", ""
    if isinstance(raw_value, dict):
        description = _normalize_match_label(raw_value.get("description", ""))
        semantic_type = _normalize_symbol(raw_value.get("semantic_type", ""))
        canonical_type = _normalize_match_label(raw_value.get("canonical_type", ""))
        role = _normalize_role_name(raw_value.get("role", ""))
    else:
        description = _normalize_match_label(getattr(raw_value, "description", ""))
        semantic_type = _normalize_symbol(getattr(raw_value, "semantic_type", ""))
        canonical_type = _normalize_match_label(getattr(raw_value, "canonical_type", ""))
        role = _normalize_role_name(getattr(raw_value, "role", ""))
    label = description or semantic_type.replace("_", " ") or canonical_type or role.replace("_", " ")
    return label, semantic_type, canonical_type, role


def _constraint_object_label(raw_value: Any) -> str:
    label, _semantic_type, _canonical_type, _role = _constraint_object_parts(raw_value)
    return label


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


def _coerce_optional_int(raw_value: Any) -> int | None:
    if isinstance(raw_value, bool):
        return int(raw_value)
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, str) and raw_value.strip().isdigit():
        return int(raw_value.strip())
    return None


def _verify_parsed_requirement(
    requirement: Requirement,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    room: SpatialRoomContext | None,
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    if parsed.predicate == "exists":
        return _verify_exists(requirement.id, parsed, objects)
    if parsed.predicate == "count":
        return _verify_count(requirement.id, parsed, objects)
    if parsed.predicate == "near":
        return _verify_pair_distance(requirement.id, parsed, objects, room, config, expect_near=True)
    if parsed.predicate == "far":
        return _verify_pair_distance(requirement.id, parsed, objects, room, config, expect_near=False)
    if parsed.predicate == "on_top_of":
        return _verify_on_top_of(requirement.id, parsed, objects, config)
    if parsed.predicate == "under_support":
        return _verify_under_support(requirement.id, parsed, objects, config)
    if parsed.predicate == "near_center":
        return _verify_near_center(requirement.id, parsed, objects, room, config)
    if parsed.predicate == "against_wall":
        return _verify_against_wall(requirement.id, parsed, objects, room, config)
    if parsed.predicate in {"left_of", "right_of", "front_of", "behind"}:
        return _verify_directional(requirement.id, parsed, objects, config)
    if parsed.predicate == "parallel_to":
        return _verify_parallel_to(requirement.id, parsed, objects, config)
    return HardRequirementVerificationResult(
        requirement_id=requirement.id,
        status="unknown",
        reason="verifier rule is not implemented",
        predicate=parsed.predicate,
    )


def _verify_exists(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
) -> HardRequirementVerificationResult:
    matched = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    if matched:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="satisfied",
            reason=f"found {len(matched)} object(s) matching '{parsed.subject_label}'",
            predicate=parsed.predicate,
            matched_subject_ids=[item.uid for item in matched],
        )
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=f"no object matches '{parsed.subject_label}'",
        predicate=parsed.predicate,
        failure_mode="missing_subject",
        failed_checks=[f"missing object matching '{parsed.subject_label}'"],
        repair_hint=f"add an object matching '{parsed.subject_label}'",
    )


def _verify_count(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
) -> HardRequirementVerificationResult:
    target_count = int(parsed.count or 0)
    matched = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    actual_count = len(matched)
    status = "satisfied" if actual_count == target_count else "unsatisfied"
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status=status,
        reason=(
            f"found exactly {target_count} object(s) matching '{parsed.subject_label}'"
            if status == "satisfied"
            else f"expected {target_count} object(s) matching '{parsed.subject_label}', found {actual_count}"
        ),
        predicate=parsed.predicate,
        failure_mode="" if status == "satisfied" else "wrong_count",
        matched_subject_ids=[item.uid for item in matched],
        failed_checks=(
            []
            if status == "satisfied"
            else [f"expected {target_count} match(es), found {actual_count}"]
        ),
        metrics={
            "expected_count": target_count,
            "actual_count": actual_count,
        },
        repair_hint=(
            ""
            if status == "satisfied"
            else f"adjust the scene to contain exactly {target_count} object(s) matching '{parsed.subject_label}'"
        ),
    )


def _verify_pair_distance(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    room: SpatialRoomContext | None,
    config: HardRequirementVerifierConfig,
    expect_near: bool,
) -> HardRequirementVerificationResult:
    if room is None:
        return _unknown_room_result(requirement_id, parsed)
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    object_matches = _match_requirement_objects(
        parsed.object_label,
        objects,
        semantic_type=parsed.object_semantic_type,
        canonical_type=parsed.object_canonical_type,
        role=parsed.object_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    if not object_matches:
        return _missing_object_result(requirement_id, parsed)

    threshold = room.scale * (config.near_ratio if expect_near else config.far_ratio)
    best_pair: tuple[SpatialObjectView, SpatialObjectView] | None = None
    best_distance: float | None = None
    for subject in subject_matches:
        for target in object_matches:
            if subject.uid == target.uid:
                continue
            distance = center_distance(subject, target)
            if best_distance is None or (
                expect_near and distance < best_distance
            ) or (not expect_near and distance > best_distance):
                best_distance = distance
                best_pair = (subject, target)

    if best_pair is None or best_distance is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="no valid object pair was found for the relation check",
            predicate=parsed.predicate,
            failure_mode="wrong_relation",
        )

    satisfied = best_distance <= threshold if expect_near else best_distance >= threshold
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="satisfied" if satisfied else "unsatisfied",
        reason=(
            f"'{best_pair[0].desc}' is {'near' if expect_near else 'far from'} '{best_pair[1].desc}' "
            f"({best_distance:.2f}m, threshold {threshold:.2f}m)"
            if satisfied
            else f"'{best_pair[0].desc}' is not {'near' if expect_near else 'far from'} '{best_pair[1].desc}' "
            f"({best_distance:.2f}m, threshold {threshold:.2f}m)"
        ),
        predicate=parsed.predicate,
        failure_mode="" if satisfied else "wrong_relation",
        matched_subject_ids=[best_pair[0].uid],
        matched_object_ids=[best_pair[1].uid],
        failed_checks=(
            []
            if satisfied
            else [f"distance {best_distance:.2f}m violates the {parsed.predicate} threshold"]
        ),
        metrics={
            "distance_m": round(best_distance, 3),
            "threshold_m": round(threshold, 3),
        },
        repair_hint=(
            ""
            if satisfied
            else (
                f"move '{best_pair[0].desc}' closer to '{best_pair[1].desc}'"
                if expect_near
                else f"move '{best_pair[0].desc}' farther from '{best_pair[1].desc}'"
            )
        ),
    )


def _verify_on_top_of(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    object_matches = _match_requirement_objects(
        parsed.object_label,
        objects,
        semantic_type=parsed.object_semantic_type,
        canonical_type=parsed.object_canonical_type,
        role=parsed.object_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    if not object_matches:
        return _missing_object_result(requirement_id, parsed)

    best_pair: tuple[SpatialObjectView, SpatialObjectView] | None = None
    best_score = -1.0
    for subject in subject_matches:
        for target in object_matches:
            if subject.uid == target.uid:
                continue
            vertical_gap = abs(subject.bottom_y - target.top_y)
            overlap_ratio = aabb_overlap_ratio_xz(subject, target)
            if vertical_gap <= config.on_top_vertical_tolerance and overlap_ratio >= config.on_top_overlap_ratio_min:
                return HardRequirementVerificationResult(
                    requirement_id=requirement_id,
                    status="satisfied",
                    reason=(
                        f"'{subject.desc}' is on top of '{target.desc}' "
                        f"(gap {vertical_gap:.2f}m, overlap {overlap_ratio:.2f})"
                    ),
                    predicate=parsed.predicate,
                    matched_subject_ids=[subject.uid],
                    matched_object_ids=[target.uid],
                    metrics={
                        "vertical_gap_m": round(vertical_gap, 3),
                        "overlap_ratio": round(overlap_ratio, 3),
                        "vertical_gap_threshold_m": config.on_top_vertical_tolerance,
                        "overlap_threshold": config.on_top_overlap_ratio_min,
                    },
                )
            score = overlap_ratio - vertical_gap
            if score > best_score:
                best_score = score
                best_pair = (subject, target)

    if best_pair is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="no valid subject/object pair was found for on-top-of verification",
            predicate=parsed.predicate,
            failure_mode="wrong_placement",
        )
    vertical_gap = abs(best_pair[0].bottom_y - best_pair[1].top_y)
    overlap_ratio = aabb_overlap_ratio_xz(best_pair[0], best_pair[1])
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=(
            f"'{best_pair[0].desc}' is not on top of '{best_pair[1].desc}' "
            f"(gap {vertical_gap:.2f}m, overlap {overlap_ratio:.2f})"
        ),
        predicate=parsed.predicate,
        failure_mode="wrong_placement",
        matched_subject_ids=[best_pair[0].uid],
        matched_object_ids=[best_pair[1].uid],
        failed_checks=[
            *(["vertical gap too large"] if vertical_gap > config.on_top_vertical_tolerance else []),
            *(["xz overlap too small"] if overlap_ratio < config.on_top_overlap_ratio_min else []),
        ] or ["subject is not stably placed on the target top surface"],
        metrics={
            "vertical_gap_m": round(vertical_gap, 3),
            "overlap_ratio": round(overlap_ratio, 3),
            "vertical_gap_threshold_m": config.on_top_vertical_tolerance,
            "overlap_threshold": config.on_top_overlap_ratio_min,
        },
        repair_hint=f"move '{best_pair[0].desc}' onto the top surface of '{best_pair[1].desc}'",
    )


def _verify_under_support(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    object_matches = _match_requirement_objects(
        parsed.object_label,
        objects,
        semantic_type=parsed.object_semantic_type,
        canonical_type=parsed.object_canonical_type,
        role=parsed.object_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    if not object_matches:
        return _missing_object_result(requirement_id, parsed)

    best_pair: tuple[SpatialObjectView, SpatialObjectView] | None = None
    best_score = float("-inf")
    for subject in subject_matches:
        for target in object_matches:
            if subject.uid == target.uid:
                continue
            overlap_ratio = aabb_overlap_ratio_xz(subject, target)
            top_clearance = target.top_y - subject.top_y
            center_offset = target.center_y - subject.center_y
            if (
                overlap_ratio >= config.under_support_overlap_ratio_min
                and top_clearance >= config.under_support_vertical_clearance_min
                and center_offset >= config.under_support_center_below_tolerance
            ):
                return HardRequirementVerificationResult(
                    requirement_id=requirement_id,
                    status="satisfied",
                    reason=(
                        f"'{subject.desc}' is under '{target.desc}' "
                        f"(clearance {top_clearance:.2f}m, overlap {overlap_ratio:.2f})"
                    ),
                    predicate=parsed.predicate,
                    matched_subject_ids=[subject.uid],
                    matched_object_ids=[target.uid],
                    metrics={
                        "top_clearance_m": round(top_clearance, 3),
                        "overlap_ratio": round(overlap_ratio, 3),
                        "center_offset_m": round(center_offset, 3),
                        "top_clearance_threshold_m": config.under_support_vertical_clearance_min,
                        "overlap_threshold": config.under_support_overlap_ratio_min,
                        "center_below_threshold_m": config.under_support_center_below_tolerance,
                    },
                )
            score = overlap_ratio + min(top_clearance, config.under_support_vertical_clearance_min) + min(
                center_offset,
                config.under_support_center_below_tolerance,
            )
            if score > best_score:
                best_score = score
                best_pair = (subject, target)

    if best_pair is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="no valid subject/object pair was found for under-support verification",
            predicate=parsed.predicate,
            failure_mode="wrong_placement",
        )
    overlap_ratio = aabb_overlap_ratio_xz(best_pair[0], best_pair[1])
    top_clearance = best_pair[1].top_y - best_pair[0].top_y
    center_offset = best_pair[1].center_y - best_pair[0].center_y
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=(
            f"'{best_pair[0].desc}' is not under '{best_pair[1].desc}' "
            f"(clearance {top_clearance:.2f}m, overlap {overlap_ratio:.2f})"
        ),
        predicate=parsed.predicate,
        failure_mode="wrong_placement",
        matched_subject_ids=[best_pair[0].uid],
        matched_object_ids=[best_pair[1].uid],
        failed_checks=[
            *(
                ["xz overlap too small"]
                if overlap_ratio < config.under_support_overlap_ratio_min
                else []
            ),
            *(
                ["top clearance too small"]
                if top_clearance < config.under_support_vertical_clearance_min
                else []
            ),
            *(
                ["subject is not vertically below the support"]
                if center_offset < config.under_support_center_below_tolerance
                else []
            ),
        ] or ["subject is not positioned under the support"],
        metrics={
            "top_clearance_m": round(top_clearance, 3),
            "overlap_ratio": round(overlap_ratio, 3),
            "center_offset_m": round(center_offset, 3),
            "top_clearance_threshold_m": config.under_support_vertical_clearance_min,
            "overlap_threshold": config.under_support_overlap_ratio_min,
            "center_below_threshold_m": config.under_support_center_below_tolerance,
        },
        repair_hint=f"move '{best_pair[0].desc}' under '{best_pair[1].desc}'",
    )


def _verify_near_center(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    room: SpatialRoomContext | None,
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    if room is None:
        return _unknown_room_result(requirement_id, parsed)
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    threshold = room.scale * config.center_ratio
    best_subject = min(
        subject_matches,
        key=lambda item: math.dist((item.center_x, item.center_z), (room.center_x, room.center_z)),
    )
    distance = math.dist((best_subject.center_x, best_subject.center_z), (room.center_x, room.center_z))
    satisfied = distance <= threshold
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="satisfied" if satisfied else "unsatisfied",
        reason=(
            f"'{best_subject.desc}' is near the room center ({distance:.2f}m, threshold {threshold:.2f}m)"
            if satisfied
            else f"'{best_subject.desc}' is not near the room center ({distance:.2f}m, threshold {threshold:.2f}m)"
        ),
        predicate=parsed.predicate,
        failure_mode="" if satisfied else "wrong_placement",
        matched_subject_ids=[best_subject.uid],
        failed_checks=(
            []
            if satisfied
            else [f"distance to room center {distance:.2f}m exceeds threshold {threshold:.2f}m"]
        ),
        metrics={
            "distance_to_center_m": round(distance, 3),
            "threshold_m": round(threshold, 3),
        },
        repair_hint=("" if satisfied else f"move '{best_subject.desc}' closer to the room center"),
    )


def _verify_against_wall(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    room: SpatialRoomContext | None,
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    if room is None:
        return _unknown_room_result(requirement_id, parsed)
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)

    best_subject = None
    best_distance = None
    for subject in subject_matches:
        distance = min_distance_to_walls(subject, room.walls)
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_subject = subject

    if best_subject is None or best_distance is None:
        return HardRequirementVerificationResult(
            requirement_id=requirement_id,
            status="unsatisfied",
            reason="room wall geometry is unavailable for wall-distance verification",
            predicate=parsed.predicate,
            failure_mode="wrong_placement",
        )

    satisfied = best_distance <= config.against_wall_distance_max
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="satisfied" if satisfied else "unsatisfied",
        reason=(
            f"'{best_subject.desc}' is against a wall ({best_distance:.2f}m from nearest wall)"
            if satisfied
            else f"'{best_subject.desc}' is not against a wall ({best_distance:.2f}m from nearest wall)"
        ),
        predicate=parsed.predicate,
        failure_mode="" if satisfied else "wrong_placement",
        matched_subject_ids=[best_subject.uid],
        failed_checks=(
            []
            if satisfied
            else [f"nearest wall distance {best_distance:.2f}m exceeds threshold {config.against_wall_distance_max:.2f}m"]
        ),
        metrics={
            "nearest_wall_distance_m": round(best_distance, 3),
            "threshold_m": config.against_wall_distance_max,
        },
        repair_hint=("" if satisfied else f"move '{best_subject.desc}' closer to a wall"),
    )


def _verify_directional(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    object_matches = _match_requirement_objects(
        parsed.object_label,
        objects,
        semantic_type=parsed.object_semantic_type,
        canonical_type=parsed.object_canonical_type,
        role=parsed.object_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    if not object_matches:
        return _missing_object_result(requirement_id, parsed)

    for subject in subject_matches:
        for target in object_matches:
            if subject.uid == target.uid:
                continue
            if direction_relation_holds(parsed.predicate, subject, target, config.direction_tolerance):
                return HardRequirementVerificationResult(
                    requirement_id=requirement_id,
                    status="satisfied",
                    reason=f"'{subject.desc}' satisfies '{parsed.predicate}' relative to '{target.desc}'",
                    predicate=parsed.predicate,
                    matched_subject_ids=[subject.uid],
                    matched_object_ids=[target.uid],
                )

    subject = subject_matches[0]
    target = object_matches[0]
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=f"'{subject.desc}' does not satisfy '{parsed.predicate}' relative to '{target.desc}'",
        predicate=parsed.predicate,
        failure_mode="wrong_relation",
        matched_subject_ids=[subject.uid],
        matched_object_ids=[target.uid],
        failed_checks=[f"'{parsed.predicate}' relation is not satisfied"],
        metrics={
            "subject_center_x": round(subject.center_x, 3),
            "subject_center_z": round(subject.center_z, 3),
            "object_center_x": round(target.center_x, 3),
            "object_center_z": round(target.center_z, 3),
            "tolerance_m": config.direction_tolerance,
        },
        repair_hint=f"reposition '{subject.desc}' so it is {parsed.predicate.replace('_', ' ')} '{target.desc}'",
    )


def _verify_parallel_to(
    requirement_id: str,
    parsed: ParsedHardRequirement,
    objects: list[SpatialObjectView],
    config: HardRequirementVerifierConfig,
) -> HardRequirementVerificationResult:
    subject_matches = _match_requirement_objects(
        parsed.subject_label,
        objects,
        semantic_type=parsed.subject_semantic_type,
        canonical_type=parsed.subject_canonical_type,
        role=parsed.subject_role,
    )
    object_matches = _match_requirement_objects(
        parsed.object_label,
        objects,
        semantic_type=parsed.object_semantic_type,
        canonical_type=parsed.object_canonical_type,
        role=parsed.object_role,
    )
    if not subject_matches:
        return _missing_subject_result(requirement_id, parsed)
    if not object_matches:
        return _missing_object_result(requirement_id, parsed)

    for subject in subject_matches:
        for target in object_matches:
            if subject.uid == target.uid:
                continue
            yaw_diff = minimal_angle_difference_degrees(subject.yaw, target.yaw)
            if yaw_diff <= config.parallel_tolerance_degrees:
                return HardRequirementVerificationResult(
                    requirement_id=requirement_id,
                    status="satisfied",
                    reason=f"'{subject.desc}' is parallel to '{target.desc}' (yaw diff {yaw_diff:.1f} deg)",
                    predicate=parsed.predicate,
                    matched_subject_ids=[subject.uid],
                    matched_object_ids=[target.uid],
                    metrics={
                        "yaw_diff_deg": round(yaw_diff, 2),
                        "threshold_deg": config.parallel_tolerance_degrees,
                    },
                )

    subject = subject_matches[0]
    target = object_matches[0]
    yaw_diff = minimal_angle_difference_degrees(subject.yaw, target.yaw)
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=f"'{subject.desc}' is not parallel to '{target.desc}' (yaw diff {yaw_diff:.1f} deg)",
        predicate=parsed.predicate,
        failure_mode="wrong_relation",
        matched_subject_ids=[subject.uid],
        matched_object_ids=[target.uid],
        failed_checks=[f"yaw difference {yaw_diff:.1f} deg exceeds threshold {config.parallel_tolerance_degrees:.1f} deg"],
        metrics={
            "yaw_diff_deg": round(yaw_diff, 2),
            "threshold_deg": config.parallel_tolerance_degrees,
        },
        repair_hint=f"rotate '{subject.desc}' to align parallel with '{target.desc}'",
    )


def _unknown_room_result(requirement_id: str, parsed: ParsedHardRequirement) -> HardRequirementVerificationResult:
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unknown",
        reason="room geometry is unavailable for this verifier rule",
        predicate=parsed.predicate,
    )


def _missing_subject_result(requirement_id: str, parsed: ParsedHardRequirement) -> HardRequirementVerificationResult:
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=f"no object matches '{parsed.subject_label}'",
        predicate=parsed.predicate,
        failure_mode="missing_subject",
        failed_checks=[f"missing object matching '{parsed.subject_label}'"],
        repair_hint=f"add an object matching '{parsed.subject_label}'",
    )


def _missing_object_result(requirement_id: str, parsed: ParsedHardRequirement) -> HardRequirementVerificationResult:
    return HardRequirementVerificationResult(
        requirement_id=requirement_id,
        status="unsatisfied",
        reason=f"no object matches '{parsed.object_label}'",
        predicate=parsed.predicate,
        failure_mode="missing_object",
        failed_checks=[f"missing object matching '{parsed.object_label}'"],
        repair_hint=f"add an object matching '{parsed.object_label}'",
    )


def _parse_hard_requirement(text: str) -> ParsedHardRequirement | None:
    normalized = _normalize_requirement_text(text)

    near_center_match = re.match(
        r"^(?P<subject>.+?)\s+(?:in the center of the room|near the center(?: of the room)?)$",
        normalized,
    )
    if near_center_match:
        parsed = _build_parsed_requirement(
            predicate="near_center",
            raw_text=text,
            subject_label=_normalize_entity_label(near_center_match.group("subject")),
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    against_wall_match = re.match(r"^(?P<subject>.+?)\s+against\s+(?:(?:the|a)\s+)?wall$", normalized)
    if against_wall_match:
        parsed = _build_parsed_requirement(
            predicate="against_wall",
            raw_text=text,
            subject_label=_normalize_entity_label(against_wall_match.group("subject")),
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    parallel_match = re.match(r"^(?P<subject>.+?)\s+parallel to\s+(?P<object>.+?)$", normalized)
    if parallel_match:
        parsed = _build_parsed_requirement(
            predicate="parallel_to",
            raw_text=text,
            subject_label=_normalize_entity_label(parallel_match.group("subject")),
            object_label=_normalize_entity_label(parallel_match.group("object")),
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    under_support_match = re.match(r"^(?P<subject>.+?)\s+(?:under|below|beneath)\s+(?P<object>.+?)$", normalized)
    if under_support_match:
        parsed = _build_parsed_requirement(
            predicate="under_support",
            raw_text=text,
            subject_label=_normalize_entity_label(under_support_match.group("subject")),
            object_label=_normalize_entity_label(under_support_match.group("object")),
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    on_top_match = re.match(r"^(?P<subject>.+?)\s+(?:on top of|on)\s+(?P<object>.+?)$", normalized)
    if on_top_match:
        parsed = _build_parsed_requirement(
            predicate="on_top_of",
            raw_text=text,
            subject_label=_normalize_entity_label(on_top_match.group("subject")),
            object_label=_normalize_entity_label(on_top_match.group("object")),
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    directional_patterns = {
        "left_of": r"^(?P<subject>.+?)\s+left of\s+(?P<object>.+?)$",
        "right_of": r"^(?P<subject>.+?)\s+right of\s+(?P<object>.+?)$",
        "front_of": r"^(?P<subject>.+?)\s+in front of\s+(?P<object>.+?)$",
        "behind": r"^(?P<subject>.+?)\s+behind\s+(?P<object>.+?)$",
        "far": r"^(?P<subject>.+?)\s+far from\s+(?P<object>.+?)$",
        "near": r"^(?P<subject>.+?)\s+near\s+(?P<object>.+?)$",
    }
    for predicate, pattern in directional_patterns.items():
        matched = re.match(pattern, normalized)
        if matched:
            parsed = _build_parsed_requirement(
                predicate=predicate,
                raw_text=text,
                subject_label=_normalize_entity_label(matched.group("subject")),
                object_label=_normalize_entity_label(matched.group("object")),
            )
            return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None

    count_match = re.match(
        r"^(?P<verb>include|add|place)\s+(?:(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s+)?(?P<subject>.+?)$",
        normalized,
    )
    if count_match:
        count = _parse_count_word(count_match.group("count"))
        predicate = "count" if count is not None and count_match.group("count") not in {"a", "an", None} else "exists"
        parsed = _build_parsed_requirement(
            predicate=predicate,
            raw_text=text,
            subject_label=_normalize_entity_label(count_match.group("subject")),
            count=count,
        )
        return parsed if _is_safe_raw_text_parsed_requirement(parsed) else None
    return None


def _normalize_requirement_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
    return normalized.rstrip(".")


def _normalize_match_label(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").replace("_", " ").strip().lower())


def _normalize_symbol(text: Any) -> str:
    normalized = re.sub(r"\s+", "_", str(text or "").strip().lower())
    return normalized.strip("_")


def _normalize_role_name(text: Any) -> str:
    return _normalize_symbol(text)


def _normalize_entity_label(text: str) -> str:
    normalized = _normalize_requirement_text(text)
    normalized = re.sub(r"^(?:include|add|place)\s+", "", normalized)
    normalized = re.sub(r"^(?:a|an|the)\s+", "", normalized)
    return normalized.strip()


def _is_safe_raw_text_parsed_requirement(parsed: ParsedHardRequirement) -> bool:
    if not _is_safe_raw_text_label(parsed.subject_label):
        return False
    if parsed.object_label and not _is_safe_raw_text_label(parsed.object_label):
        return False
    return True


def _is_safe_raw_text_label(label: str) -> bool:
    normalized = _normalize_requirement_text(label)
    if not normalized:
        return False
    for pattern in _UNSAFE_RAW_TEXT_LABEL_PATTERNS:
        if re.search(pattern, normalized):
            return False
    tokens = set(re.findall(r"[a-z0-9]+", normalized))
    if tokens & _UNSAFE_RAW_TEXT_LABEL_WORDS:
        return False
    return True


def _infer_role_name(label: str) -> str:
    normalized = _normalize_requirement_text(label)
    if "left nightstand" in normalized:
        return "left_nightstand"
    if "right nightstand" in normalized:
        return "right_nightstand"
    if normalized == "bed":
        return "bed_anchor"
    return ""


def _build_parsed_requirement(
    predicate: str,
    raw_text: str,
    subject_label: str = "",
    object_label: str = "",
    *,
    subject_semantic_type: str = "",
    object_semantic_type: str = "",
    subject_canonical_type: str = "",
    object_canonical_type: str = "",
    subject_role: str = "",
    object_role: str = "",
    count: int | None = None,
) -> ParsedHardRequirement:
    normalized_subject_label = _normalize_match_label(subject_label)
    normalized_object_label = _normalize_match_label(object_label)
    normalized_subject_semantic_type = _normalize_symbol(subject_semantic_type) or infer_semantic_type(
        normalized_subject_label,
        canonical_hint=subject_canonical_type,
    )
    normalized_object_semantic_type = _normalize_symbol(object_semantic_type) or infer_semantic_type(
        normalized_object_label,
        canonical_hint=object_canonical_type,
    )
    normalized_subject_canonical_type = _normalize_match_label(subject_canonical_type) or infer_canonical_type(
        normalized_subject_label
    )
    normalized_object_canonical_type = _normalize_match_label(object_canonical_type) or infer_canonical_type(
        normalized_object_label
    )
    normalized_subject_role = _normalize_role_name(subject_role) or _infer_role_name(normalized_subject_label)
    normalized_object_role = _normalize_role_name(object_role) or _infer_role_name(normalized_object_label)
    return ParsedHardRequirement(
        predicate=predicate,
        raw_text=raw_text,
        subject_label=normalized_subject_label,
        object_label=normalized_object_label,
        subject_semantic_type=normalized_subject_semantic_type,
        object_semantic_type=normalized_object_semantic_type,
        subject_canonical_type=normalized_subject_canonical_type,
        object_canonical_type=normalized_object_canonical_type,
        subject_role=normalized_subject_role,
        object_role=normalized_object_role,
        count=count,
    )


def _match_requirement_objects(
    label: str,
    objects: list[SpatialObjectView],
    *,
    semantic_type: str = "",
    canonical_type: str = "",
    role: str = "",
) -> list[SpatialObjectView]:
    normalized_label = _normalize_match_label(label)
    normalized_semantic_type = _normalize_symbol(semantic_type) or infer_semantic_type(
        normalized_label,
        canonical_hint=canonical_type,
    )
    normalized_canonical_type = _normalize_match_label(canonical_type) or infer_canonical_type(normalized_label)
    normalized_role = _normalize_role_name(role) or _infer_role_name(normalized_label)

    semantic_matches = [
        item for item in objects if normalized_semantic_type and item.semantic_type == normalized_semantic_type
    ]
    if normalized_semantic_type:
        # When the brief already resolved a concrete semantic type such as
        # "accent_chair" or "office_chair", keep verification strict and avoid
        # broad text matches that would collapse everything back to generic
        # "chair" candidates.
        primary_matches = list(semantic_matches)
    else:
        primary_matches = _merge_match_lists(
            [
                match_objects(normalized_label, objects) if normalized_label else [],
            ]
        )
    fallback_queries: list[str] = []
    if normalized_role == "bed_anchor":
        fallback_queries.append("bed")
    if normalized_role in {"left_nightstand", "right_nightstand"}:
        fallback_queries.append("nightstand")
    if normalized_semantic_type and not semantic_matches:
        fallback_queries.append(normalized_semantic_type)
    if normalized_canonical_type and (normalized_role or not primary_matches):
        if _should_allow_canonical_fallback(
            normalized_label=normalized_label,
            normalized_semantic_type=normalized_semantic_type,
            normalized_canonical_type=normalized_canonical_type,
            normalized_role=normalized_role,
        ):
            fallback_queries.append(normalized_canonical_type)

    fallback_matches = _merge_match_lists(
        match_objects(query, objects)
        for query in fallback_queries
        if query and query != normalized_label
    )
    base_matches = _merge_match_lists([primary_matches, fallback_matches])
    if normalized_role == "bed_anchor":
        return base_matches
    if normalized_role in {"left_nightstand", "right_nightstand"}:
        if not base_matches:
            return []
        bed_matches = _merge_match_lists([match_objects("bed", objects)])
        if not bed_matches:
            return []
        return _nightstand_matches_for_role(base_matches, bed_matches, normalized_role)
    return base_matches


def _should_allow_canonical_fallback(
    *,
    normalized_label: str,
    normalized_semantic_type: str,
    normalized_canonical_type: str,
    normalized_role: str,
) -> bool:
    if not normalized_canonical_type:
        return False
    if normalized_role:
        return normalized_role in _ROLE_CANONICAL_FALLBACK_ALLOWLIST
    if not normalized_label:
        return True
    label_tokens = normalize_tokens(normalized_label)
    if not label_tokens:
        return True
    canonical_tokens = normalize_tokens(normalized_canonical_type.replace("_", " "))
    if not canonical_tokens:
        return False
    if label_tokens == canonical_tokens:
        return True
    if normalized_semantic_type:
        semantic_tokens = normalize_tokens(normalized_semantic_type.replace("_", " "))
        if semantic_tokens and label_tokens == semantic_tokens:
            return False
    if canonical_tokens < label_tokens:
        return False
    return False


def _merge_match_lists(match_lists: Any) -> list[SpatialObjectView]:
    merged: list[SpatialObjectView] = []
    seen_ids: set[str] = set()
    for items in match_lists:
        for item in items:
            if item.uid in seen_ids:
                continue
            merged.append(item)
            seen_ids.add(item.uid)
    return merged


def _nightstand_matches_for_role(
    candidates: list[SpatialObjectView],
    bed_matches: list[SpatialObjectView],
    role: str,
) -> list[SpatialObjectView]:
    ranked: list[tuple[float, SpatialObjectView]] = []
    for candidate in candidates:
        best_distance = None
        for bed in bed_matches:
            delta_x = candidate.center_x - bed.center_x
            if role == "left_nightstand" and delta_x >= -_ROLE_DIRECTION_TOLERANCE:
                continue
            if role == "right_nightstand" and delta_x <= _ROLE_DIRECTION_TOLERANCE:
                continue
            distance = abs(delta_x) + abs(candidate.center_z - bed.center_z)
            if best_distance is None or distance < best_distance:
                best_distance = distance
        if best_distance is not None:
            ranked.append((best_distance, candidate))
    ranked.sort(key=lambda pair: (pair[0], pair[1].uid))
    return [candidate for _distance, candidate in ranked]


def _parse_count_word(raw_value: str | None) -> int | None:
    if not raw_value:
        return None
    value = raw_value.strip().lower()
    if value in {"a", "an"}:
        return 1
    if value.isdigit():
        return int(value)
    return _NUMBER_WORDS.get(value)

def _verification_result_to_issue(result: HardRequirementVerificationResult) -> FeedbackIssue:
    severity = "high" if result.status == "unsatisfied" else "low"
    return FeedbackIssue(
        id=f"issue_{result.requirement_id}",
        source="requirement_verifier",
        category=result.predicate or "generic",
        severity=severity,
        requirement_id=result.requirement_id,
        is_blocking=result.status == "unsatisfied",
        subject_ids=list(result.matched_subject_ids),
        object_ids=list(result.matched_object_ids),
        message=result.reason,
        failed_checks=list(result.failed_checks),
        metrics=dict(result.metrics),
        repair_hint=result.repair_hint,
        failure_mode=result.failure_mode,
    )
