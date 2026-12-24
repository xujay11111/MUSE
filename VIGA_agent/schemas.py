from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


RequirementType = Literal["hard", "style", "forbid", "preserve", "edit"]
RequirementStatusValue = Literal["satisfied", "unsatisfied"]
ActionResult = Literal["success", "partial", "failed"]
AssetSource = Literal["3d-future", "objaverse", "auto", "unified"]
IssueSeverity = Literal["high", "medium", "low"]
ConstraintKind = Literal["", "entity", "placement", "layout", "edit"]
FailureMode = Literal[
    "",
    "missing_subject",
    "missing_object",
    "wrong_count",
    "wrong_relation",
    "wrong_placement",
    "unsupported_layout",
    "physics_blocked",
]
VerifierConstraintPredicate = Literal[
    "exists",
    "count",
    "on_top_of",
    "under_support",
    "near",
    "far",
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "against_wall",
    "parallel_to",
]
EditOperation = Literal["remove", "replace", "scale", "move", "rotate"]
VERIFIER_SUPPORTED_PREDICATES = (
    "exists",
    "count",
    "on_top_of",
    "under_support",
    "near",
    "far",
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "against_wall",
    "parallel_to",
)


@dataclass(slots=True)
class VerifierObjectRef:
    description: str = ""
    semantic_type: str = ""
    canonical_type: str = ""
    role: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.description:
            data["description"] = self.description
        if self.semantic_type:
            data["semantic_type"] = self.semantic_type
        if self.canonical_type:
            data["canonical_type"] = self.canonical_type
        if self.role:
            data["role"] = self.role
        return data


@dataclass(slots=True)
class VerifierConstraint:
    predicate: VerifierConstraintPredicate
    subject: VerifierObjectRef
    object: VerifierObjectRef | None = None
    qualifiers: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "predicate": self.predicate,
            "subject": self.subject.to_dict(),
        }
        data["object"] = self.object.to_dict() if self.object is not None else None
        if self.qualifiers:
            data["qualifiers"] = dict(self.qualifiers)
        return data


@dataclass(slots=True)
class EditTarget:
    uid: str = ""
    description: str = ""
    semantic_type: str = ""
    canonical_type: str = ""
    role: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {}
        if self.uid:
            data["uid"] = self.uid
        if self.description:
            data["description"] = self.description
        if self.semantic_type:
            data["semantic_type"] = self.semantic_type
        if self.canonical_type:
            data["canonical_type"] = self.canonical_type
        if self.role:
            data["role"] = self.role
        return data


@dataclass(slots=True)
class EditConstraint:
    operation: EditOperation
    target: EditTarget
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "operation": self.operation,
            "target": self.target.to_dict(),
        }
        if self.params:
            data["params"] = dict(self.params)
        return data


@dataclass(slots=True)
class Requirement:
    id: str
    type: RequirementType
    text: str
    priority: int | None = None
    verifier_constraint: VerifierConstraint | None = None
    edit_constraint: EditConstraint | None = None
    constraint_kind: ConstraintKind = ""
    depends_on_requirement_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "type": self.type,
            "text": self.text,
        }
        if self.type in {"hard", "edit"} and self.priority is not None:
            data["priority"] = self.priority
        if self.verifier_constraint is not None:
            data["verifier_constraint"] = self.verifier_constraint.to_dict()
        if self.edit_constraint is not None:
            data["edit_constraint"] = self.edit_constraint.to_dict()
        if self.constraint_kind:
            data["constraint_kind"] = self.constraint_kind
        if self.depends_on_requirement_ids:
            data["depends_on_requirement_ids"] = list(self.depends_on_requirement_ids)
        return data


@dataclass(slots=True)
class DesignBrief:
    original_request: str
    room_type: str
    requirements: list[Requirement] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_request": self.original_request,
            "room_type": self.room_type,
            "requirements": [requirement.to_dict() for requirement in self.requirements],
        }


@dataclass(slots=True)
class RecentAction:
    turn_index: int
    action: str
    changed_ids: list[str] = field(default_factory=list)
    result: ActionResult = "success"
    tool_names: list[str] = field(default_factory=list)
    attempted_tool_names: list[str] = field(default_factory=list)
    blocked_tool_names: list[str] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    degraded_from_tools: list[str] = field(default_factory=list)
    degraded_to_tools: list[str] = field(default_factory=list)
    focus_requirement_id: str = ""
    focus_status_after: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SceneSummary:
    anchor_objects: list[str] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WorkingMemory:
    turn_index: int = 0
    current_focus_requirement_id: str = ""
    completed_requirement_ids: list[str] = field(default_factory=list)
    pending_requirement_ids: list[str] = field(default_factory=list)
    role_bindings: dict[str, str] = field(default_factory=dict)
    target_ids: list[str] = field(default_factory=list)
    protected_ids: list[str] = field(default_factory=list)
    transform_protected_ids: list[str] = field(default_factory=list)
    position_protected_ids: list[str] = field(default_factory=list)
    recent_actions: list[RecentAction] = field(default_factory=list)
    scene_summary: SceneSummary = field(default_factory=SceneSummary)
    active_issues: list[FeedbackIssue | str | dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        normalized_active_issues: list[FeedbackIssue] = []
        for index, issue in enumerate(self.active_issues):
            normalized = _normalize_feedback_issue(issue, issue_id=f"active_issue_{index + 1}")
            if normalized is not None:
                normalized_active_issues.append(normalized)
        self.active_issues = _dedupe_feedback_issues(normalized_active_issues)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class RequirementStatus:
    id: str
    status: RequirementStatusValue
    reason: str
    failure_mode: FailureMode = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not self.failure_mode:
            data.pop("failure_mode", None)
        return data


@dataclass(slots=True)
class FeedbackIssue:
    id: str = ""
    source: str = "feedback_model"
    category: str = "generic"
    severity: IssueSeverity = "medium"
    requirement_id: str = ""
    is_blocking: bool = False
    subject_ids: list[str] = field(default_factory=list)
    object_ids: list[str] = field(default_factory=list)
    message: str = ""
    failed_checks: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    repair_hint: str = ""
    failure_mode: FailureMode = ""

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "source": self.source,
            "category": self.category,
            "severity": self.severity,
            "requirement_id": self.requirement_id,
            "is_blocking": self.is_blocking,
            "subject_ids": list(self.subject_ids),
            "object_ids": list(self.object_ids),
            "message": self.message,
            "failed_checks": list(self.failed_checks),
            "metrics": dict(self.metrics),
            "repair_hint": self.repair_hint,
        }
        if self.failure_mode:
            data["failure_mode"] = self.failure_mode
        return data


@dataclass(slots=True)
class Feedback:
    requirement_status: list[RequirementStatus] = field(default_factory=list)
    issues: list[FeedbackIssue | str | dict[str, Any]] = field(default_factory=list)
    suggested_next_focus_requirement_id: str = ""
    should_terminate: bool = False
    terminate_reason: str = ""

    def __post_init__(self) -> None:
        normalized_issues: list[FeedbackIssue] = []
        for index, issue in enumerate(self.issues):
            normalized = _normalize_feedback_issue(issue, issue_id=f"issue_{index + 1}")
            if normalized is not None:
                normalized_issues.append(normalized)

        self.issues = _dedupe_feedback_issues(normalized_issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirement_status": [item.to_dict() for item in self.requirement_status],
            "issues": [item.to_dict() for item in self.issues],
            "suggested_next_focus_requirement_id": self.suggested_next_focus_requirement_id,
            "should_terminate": self.should_terminate,
            "terminate_reason": self.terminate_reason,
        }

    def issue_messages(self, *, include_physics: bool = True) -> list[str]:
        return [
            issue.message
            for issue in self.issues
            if issue.message and (include_physics or issue.source != "physics")
        ]

    def physics_issue_messages(self) -> list[str]:
        return [issue.message for issue in self.issues if issue.message and issue.source == "physics"]

    def primary_issue_message(self, *, include_physics: bool = False) -> str:
        messages = self.issue_messages(include_physics=include_physics)
        return messages[0] if messages else ""


def _normalize_feedback_issue(
    raw_issue: FeedbackIssue | str | dict[str, Any],
    issue_id: str,
) -> FeedbackIssue | None:
    if isinstance(raw_issue, FeedbackIssue):
        if raw_issue.id:
            return raw_issue
        return FeedbackIssue(
            id=issue_id,
            source=raw_issue.source,
            category=raw_issue.category,
            severity=raw_issue.severity,
            requirement_id=raw_issue.requirement_id,
            is_blocking=raw_issue.is_blocking,
            subject_ids=list(raw_issue.subject_ids),
            object_ids=list(raw_issue.object_ids),
            message=raw_issue.message,
            failed_checks=list(raw_issue.failed_checks),
            metrics=dict(raw_issue.metrics),
            repair_hint=raw_issue.repair_hint,
            failure_mode=raw_issue.failure_mode,
        )
    if isinstance(raw_issue, str):
        message = raw_issue.strip()
        if not message:
            return None
        return FeedbackIssue(
            id=issue_id,
            source="physics" if message.startswith("[Physics]") else "feedback_model",
            category="physics" if message.startswith("[Physics]") else "generic",
            severity="high" if message.startswith("[Physics]") else "medium",
            is_blocking=True,
            message=message,
        )
    if isinstance(raw_issue, dict):
        message = str(raw_issue.get("message") or "").strip()
        if not message:
            return None
        severity = str(raw_issue.get("severity") or "medium").strip().lower()
        if severity not in {"high", "medium", "low"}:
            severity = "medium"
        return FeedbackIssue(
            id=str(raw_issue.get("id") or issue_id),
            source=str(raw_issue.get("source") or "feedback_model").strip() or "feedback_model",
            category=str(raw_issue.get("category") or "generic").strip() or "generic",
            severity=severity,
            requirement_id=str(raw_issue.get("requirement_id") or "").strip(),
            is_blocking=bool(raw_issue.get("is_blocking", False)),
            subject_ids=_normalize_string_list(raw_issue.get("subject_ids")),
            object_ids=_normalize_string_list(raw_issue.get("object_ids")),
            message=message,
            failed_checks=_normalize_string_list(raw_issue.get("failed_checks")),
            metrics=dict(raw_issue.get("metrics", {})) if isinstance(raw_issue.get("metrics"), dict) else {},
            repair_hint=str(raw_issue.get("repair_hint") or "").strip(),
            failure_mode=_normalize_failure_mode(raw_issue.get("failure_mode")),
        )
    return None


def _normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_failure_mode(value: Any) -> FailureMode:
    text = str(value or "").strip().lower().replace("-", "_")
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
        return text  # type: ignore[return-value]
    return ""


def _dedupe_feedback_issues(issues: list[FeedbackIssue]) -> list[FeedbackIssue]:
    deduped: list[FeedbackIssue] = []
    seen_keys: set[tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]] = set()
    for issue in issues:
        if not issue.message:
            continue
        dedupe_key = (
            issue.source,
            issue.category,
            issue.requirement_id,
            issue.message,
            tuple(issue.subject_ids),
            tuple(issue.object_ids),
        )
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        deduped.append(issue)
    return deduped


@dataclass(slots=True)
class PhysicsCollision:
    obj_a_id: str
    obj_a_desc: str
    obj_b_id: str
    obj_b_desc: str
    depth: float = 0.0
    depth_cm: float = 0.0
    category: str = "object_overlap"
    severity: str = "severe"
    should_repair: bool = True
    overlap_ratio_xy: float = 0.0
    vertical_gap_cm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PhysicsOutOfBounds:
    obj_id: str
    desc: str
    oob_ratio: float = 0.0
    oob_percent: float = 0.0
    wall_directions: list[str] = field(default_factory=list)
    max_penetration_cm: float = 0.0
    height_violation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class PhysicsEvaluation:
    collision_pairs: list[PhysicsCollision] = field(default_factory=list)
    oob_objects: list[PhysicsOutOfBounds] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    collision_rate: float = 0.0
    out_of_bounds_rate: float = 0.0
    num_colliding_pairs: int = 0
    num_oob_objects: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "collision_pairs": [item.to_dict() for item in self.collision_pairs],
            "oob_objects": [item.to_dict() for item in self.oob_objects],
            "issues": list(self.issues),
            "collision_rate": self.collision_rate,
            "out_of_bounds_rate": self.out_of_bounds_rate,
            "num_colliding_pairs": self.num_colliding_pairs,
            "num_oob_objects": self.num_oob_objects,
        }

    def has_issues(self) -> bool:
        return bool(any(item.should_repair for item in self.collision_pairs) or self.oob_objects or self.issues)


@dataclass(slots=True)
class PhysicsOptimizationResult:
    optimized_scene: dict[str, Any]
    changed_ids: list[str] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)
    moved_ids: list[str] = field(default_factory=list)
    issues_before: list[str] = field(default_factory=list)
    issues_after: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "optimized_scene": self.optimized_scene,
            "changed_ids": list(self.changed_ids),
            "removed_ids": list(self.removed_ids),
            "moved_ids": list(self.moved_ids),
            "issues_before": list(self.issues_before),
            "issues_after": list(self.issues_after),
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class ExecutionResult:
    success: bool
    changed_ids: list[str] = field(default_factory=list)
    failed_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class UnresolvedAsset:
    object_path: str
    description: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AssetSelectionResult:
    resolved_scene: dict[str, Any]
    asset_source: AssetSource
    attempted_count: int = 0
    resolved_count: int = 0
    unresolved_assets: list[UnresolvedAsset] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolved_scene": self.resolved_scene,
            "asset_source": self.asset_source,
            "attempted_count": self.attempted_count,
            "resolved_count": self.resolved_count,
            "unresolved_assets": [item.to_dict() for item in self.unresolved_assets],
            "errors": list(self.errors),
        }


@dataclass(slots=True)
class BlockedToolCall:
    tool_call: dict[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ToolDegradation:
    original_tool_name: str
    fallback_tool_name: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ExecutorRunResult:
    semantic_scene: dict[str, Any]
    resolved_scene: dict[str, Any]
    executed_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    blocked_tool_calls: list[BlockedToolCall] = field(default_factory=list)
    degradation_events: list[ToolDegradation] = field(default_factory=list)
    terminate_requested: bool = False
    execution_result: ExecutionResult = field(
        default_factory=lambda: ExecutionResult(success=True)
    )
    asset_selection_result: AssetSelectionResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "semantic_scene": self.semantic_scene,
            "resolved_scene": self.resolved_scene,
            "executed_tool_calls": list(self.executed_tool_calls),
            "blocked_tool_calls": [item.to_dict() for item in self.blocked_tool_calls],
            "degradation_events": [item.to_dict() for item in self.degradation_events],
            "terminate_requested": self.terminate_requested,
            "execution_result": self.execution_result.to_dict(),
            "asset_selection_result": (
                self.asset_selection_result.to_dict()
                if self.asset_selection_result is not None
                else None
            ),
        }


@dataclass(slots=True)
class RenderArtifact:
    render_ok: bool
    merged_image_path: str
    output_dir: str
    top_image_path: str = ""
    diag_image_path: str = ""
    glb_path: str = ""
    is_placeholder: bool = False
    error_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
