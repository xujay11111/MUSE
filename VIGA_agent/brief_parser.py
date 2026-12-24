from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .object_types import infer_canonical_type, infer_semantic_type
from .prompts import (
    BRIEF_PARSER_SYSTEM_PROMPT,
    build_brief_parser_messages,
    get_default_brief_parser_examples,
)
from .schemas import DesignBrief
from .schemas import EditConstraint
from .schemas import EditTarget
from .schemas import Requirement
from .schemas import VERIFIER_SUPPORTED_PREDICATES
from .schemas import VerifierConstraint
from .schemas import VerifierObjectRef


_ROOM_TYPE_ALIASES = {
    "bedroom": "bedroom",
    "卧室": "bedroom",
    "livingroom": "livingroom",
    "living room": "livingroom",
    "客厅": "livingroom",
    "diningroom": "diningroom",
    "dining room": "diningroom",
    "餐厅": "diningroom",
    "studyroom": "studyroom",
    "study room": "studyroom",
    "书房": "studyroom",
    "office": "office",
    "办公室": "office",
    "gym": "gym",
    "健身房": "gym",
    "entertainmentroom": "entertainmentroom",
    "entertainment room": "entertainmentroom",
    "娱乐室": "entertainmentroom",
}
_STYLE_HINTS = (
    "style",
    "modern",
    "minimalist",
    "warm",
    "cozy",
    "industrial",
    "scandinavian",
    "现代",
    "简约",
    "温暖",
    "风格",
    "色调",
    "氛围",
    "北欧",
    "工业风",
)
_PRESERVE_HINTS = (
    "keep",
    "preserve",
    "retain",
    "avoid moving",
    "do not move",
    "don't move",
    "leave",
    "保留",
    "保持",
    "不要移动",
    "别动",
    "不要改动",
    "尽量不要移动",
)
_FORBID_HINTS = (
    "do not add",
    "don't add",
    "do not place",
    "no ",
    "without",
    "不要放",
    "不要添加",
    "不要出现",
    "别加",
    "禁止",
    "不能有",
)
_EDIT_NUMBER_WORDS = {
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
    "fifteen": 15,
    "twenty": 20,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
}
_VALID_REQUIREMENT_TYPES = {"hard", "style", "forbid", "preserve", "edit"}
_RELATION_PATTERNS = (
    ("on_top_of", r"^(?P<subject>.+?)\s+(?:on top of|on)\s+(?P<object>.+?)$"),
    ("under_support", r"^(?P<subject>.+?)\s+(?:under|below|beneath)\s+(?P<object>.+?)$"),
    ("left_of", r"^(?P<subject>.+?)\s+left of\s+(?P<object>.+?)$"),
    ("right_of", r"^(?P<subject>.+?)\s+right of\s+(?P<object>.+?)$"),
    ("front_of", r"^(?P<subject>.+?)\s+in front of\s+(?P<object>.+?)$"),
    ("behind", r"^(?P<subject>.+?)\s+behind\s+(?P<object>.+?)$"),
    ("near", r"^(?P<subject>.+?)\s+near\s+(?P<object>.+?)$"),
    ("far", r"^(?P<subject>.+?)\s+far from\s+(?P<object>.+?)$"),
    ("parallel_to", r"^(?P<subject>.+?)\s+parallel to\s+(?P<object>.+?)$"),
)
_MATCH_TOKEN_STOPWORDS = {
    "a",
    "an",
    "and",
    "for",
    "in",
    "of",
    "on",
    "the",
    "to",
    "with",
}


@dataclass(slots=True)
class BriefParserConfig:
    model: str = ""
    system_prompt: str = BRIEF_PARSER_SYSTEM_PROMPT
    few_shot_examples: list[dict[str, Any]] = field(
        default_factory=get_default_brief_parser_examples
    )
    completion_fn: Callable[[list[dict[str, str]], "BriefParserConfig"], str] | None = None


@dataclass(slots=True)
class _RequirementDraft:
    text: str
    req_type: str
    priority: int | None = None
    verifier_constraint: VerifierConstraint | None = None
    edit_constraint: EditConstraint | None = None


@dataclass(slots=True)
class _EntityRequirementEntry:
    requirement_id: str
    ref: VerifierObjectRef
    description: str
    semantic_type: str
    canonical_type: str
    role: str
    match_tokens: frozenset[str] = field(default_factory=frozenset)


class APIDesignBriefParser:
    """Build prompt messages and normalize model output into DesignBrief."""

    def __init__(self, config: BriefParserConfig | None = None):
        self.config = config or BriefParserConfig()

    def build_messages(self, user_request: str) -> list[dict[str, str]]:
        return build_brief_parser_messages(
            user_request=user_request,
            system_prompt=self.config.system_prompt,
            few_shot_examples=self.config.few_shot_examples,
        )

    def parse_response(self, response_text: str, user_request: str) -> DesignBrief:
        payload = _extract_json_payload(response_text)
        return _normalize_design_brief_payload(payload, user_request)

    def parse_design_brief(self, user_request: str) -> DesignBrief:
        if self.config.completion_fn is None:
            raise NotImplementedError(
                "No completion_fn configured. Use build_messages(...) with your API client "
                "or provide BriefParserConfig.completion_fn."
            )
        response_text = self.config.completion_fn(self.build_messages(user_request), self.config)
        return self.parse_response(response_text, user_request)


def _extract_json_payload(response_text: str) -> dict[str, Any]:
    text = response_text.strip()
    if not text:
        raise ValueError("Brief parser response is empty.")

    try:
        payload = json.loads(text)
        return payload["design_brief"] if isinstance(payload, dict) and "design_brief" in payload else payload
    except json.JSONDecodeError:
        pass

    fenced_match = re.search(r"```json\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced_match:
        return json.loads(fenced_match.group(1))

    brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace_match:
        payload = json.loads(brace_match.group(1))
        return payload["design_brief"] if isinstance(payload, dict) and "design_brief" in payload else payload

    raise ValueError("Failed to extract JSON object from brief parser response.")


def _normalize_design_brief_payload(
    payload: dict[str, Any], user_request: str
) -> DesignBrief:
    if not isinstance(payload, dict):
        raise ValueError("Brief parser payload must be a JSON object.")

    original_request = str(payload.get("original_request") or user_request).strip()
    room_type = _normalize_room_type(payload.get("room_type"), original_request)
    requirements = _normalize_requirements(payload.get("requirements"), original_request)
    return DesignBrief(
        original_request=original_request,
        room_type=room_type,
        requirements=requirements,
    )


def _normalize_room_type(raw_room_type: Any, original_request: str) -> str:
    room_type_text = str(raw_room_type or "").strip().lower()
    if room_type_text in _ROOM_TYPE_ALIASES:
        return _ROOM_TYPE_ALIASES[room_type_text]

    lowered_request = original_request.lower()
    for alias, normalized in _ROOM_TYPE_ALIASES.items():
        if alias in lowered_request:
            return normalized
    return "unknown"


def _normalize_requirements(
    raw_requirements: Any, original_request: str
) -> list[Requirement]:
    normalized: list[Requirement] = []
    seen_keys: set[tuple[str, str]] = set()

    if not isinstance(raw_requirements, list):
        raw_requirements = []

    for item in raw_requirements:
        if isinstance(item, str):
            text = item.strip()
            req_type = _infer_requirement_type(text)
            priority = _normalize_priority(None, req_type, text, original_request)
            verifier_constraint = None
            edit_constraint = _build_edit_constraint_from_text(text) if req_type == "edit" else None
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("requirement") or "").strip()
            req_type = _normalize_requirement_type(item.get("type"), text)
            priority = _normalize_priority(
                item.get("priority"), req_type, text, original_request
            )
            verifier_constraint = _normalize_verifier_constraint(item.get("verifier_constraint"))
            edit_constraint = _normalize_edit_constraint(item.get("edit_constraint"))
            if req_type == "edit" and edit_constraint is None:
                edit_constraint = _build_edit_constraint_from_text(text)
            if edit_constraint is not None:
                req_type = "edit"
                verifier_constraint = None
        else:
            continue

        for draft in _expand_requirement_drafts(
            req_type=req_type,
            text=text,
            priority=priority,
            verifier_constraint=verifier_constraint,
            edit_constraint=edit_constraint,
        ):
            if not draft.text:
                continue

            canonical_key = _canonicalize_requirement_key(draft.req_type, draft.text)
            dedupe_key = (draft.req_type, canonical_key)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)

            normalized.append(
                Requirement(
                    id=f"req_{len(normalized) + 1}",
                    type=draft.req_type,
                    text=draft.text,
                    priority=draft.priority,
                    verifier_constraint=(
                        draft.verifier_constraint if draft.req_type == "hard" else None
                    ),
                    edit_constraint=(
                        draft.edit_constraint if draft.req_type == "edit" else None
                    ),
                )
            )
    if normalized:
        return _enrich_requirements(normalized)

    fallback_text = original_request.strip()
    if not fallback_text:
        return []
    return _enrich_requirements([
        Requirement(
            id="req_1",
            type="hard",
            text=fallback_text,
            priority=_normalize_priority(None, "hard", fallback_text, original_request),
            verifier_constraint=None,
        )
    ])


def _enrich_requirements(requirements: list[Requirement]) -> list[Requirement]:
    enriched = _inject_implicit_subject_entity_requirements(requirements)
    _renumber_requirements(enriched)
    _annotate_requirement_metadata(enriched)
    return enriched


def _inject_implicit_subject_entity_requirements(requirements: list[Requirement]) -> list[Requirement]:
    enriched: list[Requirement] = []
    entity_entries = _build_entity_requirement_entries(requirements)
    implicit_index = 0

    for requirement in requirements:
        if requirement.type == "hard" and _infer_constraint_kind(requirement) == "placement":
            verifier_constraint = requirement.verifier_constraint
            subject = getattr(verifier_constraint, "subject", None) if verifier_constraint is not None else None
            if subject is not None:
                dependency_id = _find_entity_requirement_id_for_ref(subject, entity_entries)
                if not dependency_id:
                    implicit_index += 1
                    implicit_requirement = _build_implicit_entity_requirement(
                        subject,
                        priority=requirement.priority,
                        fallback_id=f"req_implicit_{implicit_index}",
                    )
                    if implicit_requirement is not None:
                        enriched.append(implicit_requirement)
                        entity_entries.extend(_build_entity_requirement_entries([implicit_requirement]))
        enriched.append(requirement)
    return enriched


def _build_entity_requirement_entries(
    requirements: list[Requirement],
) -> list[_EntityRequirementEntry]:
    entries: list[_EntityRequirementEntry] = []
    for requirement in requirements:
        if requirement.type != "hard" or _infer_constraint_kind(requirement) != "entity":
            continue
        verifier_constraint = requirement.verifier_constraint
        if verifier_constraint is None:
            continue
        subject = verifier_constraint.subject
        if subject is None:
            continue
        description = _normalize_requirement_text(getattr(subject, "description", ""))
        semantic_type = _normalize_symbol(getattr(subject, "semantic_type", ""))
        canonical_type = _normalize_symbol(getattr(subject, "canonical_type", ""))
        role = _normalize_symbol(getattr(subject, "role", ""))
        entries.append(
            _EntityRequirementEntry(
                requirement_id=requirement.id,
                ref=subject,
                description=description,
                semantic_type=semantic_type,
                canonical_type=canonical_type,
                role=role,
                match_tokens=_match_tokens_for_ref(subject),
            )
        )
    return entries


def _build_implicit_entity_requirement(
    ref: VerifierObjectRef,
    *,
    priority: int | None,
    fallback_id: str,
) -> Requirement | None:
    label = (
        str(getattr(ref, "description", "") or "").strip()
        or str(getattr(ref, "semantic_type", "") or "").strip().replace("_", " ")
        or str(getattr(ref, "canonical_type", "") or "").strip().replace("_", " ")
        or str(getattr(ref, "role", "") or "").strip().replace("_", " ")
    )
    count_constraint = _build_count_constraint(label, expected_count=1)
    if count_constraint is None:
        return None
    return Requirement(
        id=fallback_id,
        type="hard",
        text=f"include one {label}",
        priority=priority,
        verifier_constraint=count_constraint,
    )


def _renumber_requirements(requirements: list[Requirement]) -> None:
    for index, requirement in enumerate(requirements, start=1):
        requirement.id = f"req_{index}"


def _annotate_requirement_metadata(requirements: list[Requirement]) -> None:
    entity_entries = _build_entity_requirement_entries(requirements)
    non_layout_hard_pending = [
        requirement.id
        for requirement in requirements
        if requirement.type == "hard" and _infer_constraint_kind(requirement) in {"entity", "placement"}
    ]

    for requirement in requirements:
        requirement.constraint_kind = _infer_constraint_kind(requirement)
        requirement.depends_on_requirement_ids = []
        if requirement.type != "hard":
            continue
        if requirement.constraint_kind == "placement":
            verifier_constraint = requirement.verifier_constraint
            refs = []
            if verifier_constraint is not None:
                refs.append(getattr(verifier_constraint, "subject", None))
                refs.append(getattr(verifier_constraint, "object", None))
            dependency_ids: list[str] = []
            for ref in refs:
                dependency_id = _find_entity_requirement_id_for_ref(ref, entity_entries)
                if dependency_id and dependency_id != requirement.id:
                    dependency_ids.append(dependency_id)
            requirement.depends_on_requirement_ids = _dedupe_preserve_order(dependency_ids)
        elif requirement.constraint_kind == "layout":
            requirement.depends_on_requirement_ids = [
                requirement_id
                for requirement_id in non_layout_hard_pending
                if requirement_id != requirement.id
            ]

def _find_entity_requirement_id_for_ref(
    ref: VerifierObjectRef | None,
    entity_entries: list[_EntityRequirementEntry],
) -> str:
    if ref is None:
        return ""

    role = _normalize_symbol(getattr(ref, "role", ""))
    description = _normalize_requirement_text(getattr(ref, "description", ""))
    semantic_type = _normalize_symbol(getattr(ref, "semantic_type", ""))
    canonical_type = _normalize_symbol(getattr(ref, "canonical_type", ""))

    role_match = _unique_requirement_id_for_entries(
        entry for entry in entity_entries if role and entry.role == role
    )
    if role_match:
        return role_match

    description_match = _unique_requirement_id_for_entries(
        entry for entry in entity_entries if description and entry.description == description
    )
    if description_match:
        return description_match

    semantic_match = _unique_requirement_id_for_entries(
        entry for entry in entity_entries if semantic_type and entry.semantic_type == semantic_type
    )
    if semantic_match:
        return semantic_match

    ref_tokens = _match_tokens_for_ref(ref)
    if semantic_type and description:
        overlap_candidates = [
            (
                _match_token_overlap_score(ref_tokens, entry.match_tokens),
                entry.requirement_id,
            )
            for entry in entity_entries
            if entry.semantic_type == semantic_type
        ]
        overlap_candidates = [
            (score, requirement_id)
            for score, requirement_id in overlap_candidates
            if score > 0
        ]
        if overlap_candidates:
            best_score = max(score for score, _requirement_id in overlap_candidates)
            best_ids = sorted(
                {
                    requirement_id
                    for score, requirement_id in overlap_candidates
                    if score == best_score
                }
            )
            if len(best_ids) == 1:
                return best_ids[0]

    if canonical_type and description:
        overlap_candidates = [
            (
                _match_token_overlap_score(ref_tokens, entry.match_tokens),
                entry.requirement_id,
            )
            for entry in entity_entries
            if entry.canonical_type == canonical_type
        ]
        overlap_candidates = [
            (score, requirement_id)
            for score, requirement_id in overlap_candidates
            if score > 0
        ]
        if overlap_candidates:
            best_score = max(score for score, _requirement_id in overlap_candidates)
            best_ids = sorted(
                {
                    requirement_id
                    for score, requirement_id in overlap_candidates
                    if score == best_score
                }
            )
            if len(best_ids) == 1:
                return best_ids[0]

    if semantic_type and not ref_tokens:
        semantic_match = _unique_requirement_id_for_entries(
            entry for entry in entity_entries if entry.semantic_type == semantic_type
        )
        if semantic_match:
            return semantic_match

    if canonical_type and not ref_tokens:
        canonical_match = _unique_requirement_id_for_entries(
            entry for entry in entity_entries if entry.canonical_type == canonical_type
        )
        if canonical_match:
            return canonical_match
    return ""

def _infer_constraint_kind(requirement: Requirement) -> str:
    if requirement.type == "edit":
        return "edit"
    if requirement.type != "hard":
        return ""
    verifier_constraint = requirement.verifier_constraint
    if verifier_constraint is None:
        return "layout"
    predicate = str(getattr(verifier_constraint, "predicate", "") or "").strip().lower()
    if predicate in {"count", "exists"}:
        return "entity"
    if predicate in VERIFIER_SUPPORTED_PREDICATES:
        return "placement"
    return "layout"


def _expand_requirement_drafts(
    req_type: str,
    text: str,
    priority: int | None,
    verifier_constraint: VerifierConstraint | None,
    edit_constraint: EditConstraint | None,
) -> list[_RequirementDraft]:
    if not text:
        return []

    if req_type != "hard":
        return [
            _RequirementDraft(
                text=text,
                req_type=req_type,
                priority=priority,
                verifier_constraint=None,
                edit_constraint=edit_constraint if req_type == "edit" else None,
            )
        ]

    if verifier_constraint is None:
        recovered = _recover_hard_requirement_drafts(text=text, priority=priority)
        if recovered:
            return recovered

    return [
        _RequirementDraft(
            text=text,
            req_type=req_type,
            priority=priority,
            verifier_constraint=verifier_constraint,
            edit_constraint=None,
        )
    ]


def _recover_hard_requirement_drafts(
    text: str,
    priority: int | None,
) -> list[_RequirementDraft]:
    for handler in (
        _recover_pair_with_drafts,
        _recover_support_clause_drafts,
        _recover_against_wall_drafts,
        _recover_relation_drafts,
        _recover_exists_plus_residual_drafts,
    ):
        recovered = handler(text, priority)
        if recovered:
            return recovered
    return []


def _recover_pair_with_drafts(text: str, priority: int | None) -> list[_RequirementDraft]:
    normalized = _normalize_requirement_text(text)
    matched = re.match(r"^pair\s+(?:the\s+)?(?P<anchor>.+?)\s+with\s+(?P<object>.+?)$", normalized)
    if not matched:
        return []

    anchor_label = _normalize_entity_label(matched.group("anchor"))
    object_label = _normalize_entity_label(matched.group("object"))
    if not anchor_label or not object_label or _is_spatial_region_phrase(anchor_label):
        return []

    object_constraint = _build_count_constraint(object_label, expected_count=1)
    relation_constraint = _build_relation_constraint(
        predicate="near",
        subject_label=object_label,
        object_label=anchor_label,
    )
    if object_constraint is None or relation_constraint is None:
        return []

    return [
        _draft_from_constraint(
            text=f"include one {object_label}",
            priority=priority,
            verifier_constraint=object_constraint,
        ),
        _draft_from_constraint(
            text=f"place the {object_label} near the {anchor_label}",
            priority=priority,
            verifier_constraint=relation_constraint,
        ),
    ]


def _recover_support_clause_drafts(text: str, priority: int | None) -> list[_RequirementDraft]:
    normalized = _normalize_requirement_text(text)
    matched = re.match(r"^(?:the\s+)?(?P<anchor>.+?)\s+should support\s+(?P<items>.+?)$", normalized)
    if not matched:
        return []

    anchor_label = _normalize_entity_label(matched.group("anchor"))
    raw_items = [part.strip() for part in re.split(r"\s+and\s+", matched.group("items")) if part.strip()]
    if not anchor_label or not raw_items:
        return []

    recovered: list[_RequirementDraft] = []
    for raw_item in raw_items:
        predicate = "on_top_of"
        subject_label = raw_item
        if raw_item.endswith(" beside it"):
            predicate = "near"
            subject_label = raw_item[: -len(" beside it")].strip()
        elif raw_item.endswith(" next to it"):
            predicate = "near"
            subject_label = raw_item[: -len(" next to it")].strip()
        subject_label = _normalize_entity_label(subject_label)
        if not subject_label:
            return []
        verifier_constraint = _build_relation_constraint(
            predicate=predicate,
            subject_label=subject_label,
            object_label=anchor_label,
        )
        if verifier_constraint is None:
            return []
        relation_text = (
            f"place the {subject_label} on the {anchor_label}"
            if predicate == "on_top_of"
            else f"place the {subject_label} near the {anchor_label}"
        )
        recovered.append(
            _draft_from_constraint(
                text=relation_text,
                priority=priority,
                verifier_constraint=verifier_constraint,
            )
        )
    return recovered


def _recover_against_wall_drafts(text: str, priority: int | None) -> list[_RequirementDraft]:
    normalized = _normalize_requirement_text(text)
    matched = re.match(r"^(?P<subject>.+?)\s+along\s+(?:(?:the|a)\s+)?wall$", normalized)
    if not matched:
        return []

    subject_label = _normalize_entity_label(matched.group("subject"))
    if not subject_label or _has_unresolved_subject_tail(subject_label):
        return []
    verifier_constraint = _build_against_wall_constraint(subject_label)
    if verifier_constraint is None:
        return []
    return [
        _draft_from_constraint(
            text=f"place the {subject_label} against the wall",
            priority=priority,
            verifier_constraint=verifier_constraint,
        )
    ]


def _recover_relation_drafts(text: str, priority: int | None) -> list[_RequirementDraft]:
    normalized = _normalize_requirement_text(text)
    relation_patterns = (
        (
            "left_of",
            r"^(?P<subject>.+?)\s+(?:(?:to the\s+)?left of|on the left side of)\s+(?P<object>.+?)$",
        ),
        (
            "right_of",
            r"^(?P<subject>.+?)\s+(?:(?:to the\s+)?right of|on the right side of)\s+(?P<object>.+?)$",
        ),
        ("front_of", r"^(?P<subject>.+?)\s+in front of\s+(?P<object>.+?)$"),
        ("behind", r"^(?P<subject>.+?)\s+behind\s+(?P<object>.+?)$"),
        ("near", r"^(?P<subject>.+?)\s+(?:near|next to|beside|adjacent to)\s+(?P<object>.+?)$"),
        ("far", r"^(?P<subject>.+?)\s+far from\s+(?P<object>.+?)$"),
        ("parallel_to", r"^(?P<subject>.+?)\s+parallel to\s+(?P<object>.+?)$"),
        ("under_support", r"^(?P<subject>.+?)\s+(?:under|below|beneath)\s+(?P<object>.+?)$"),
        ("on_top_of", r"^(?P<subject>.+?)\s+(?:on top of|on)\s+(?P<object>.+?)$"),
    )
    for predicate, pattern in relation_patterns:
        matched = re.match(pattern, normalized)
        if not matched:
            continue
        subject_label = _normalize_entity_label(matched.group("subject"))
        object_label = _normalize_entity_label(matched.group("object"))
        if not subject_label or not object_label:
            return []
        if (
            _is_spatial_region_phrase(object_label)
            or _is_non_object_anchor_label(object_label)
            or _has_unresolved_subject_tail(subject_label)
        ):
            return []
        verifier_constraint = _build_relation_constraint(
            predicate=predicate,
            subject_label=subject_label,
            object_label=object_label,
        )
        if verifier_constraint is None:
            return []
        return [
            _draft_from_constraint(
                text=_relation_text_from_labels(predicate, subject_label, object_label),
                priority=priority,
                verifier_constraint=verifier_constraint,
            )
        ]
    return []


def _recover_exists_plus_residual_drafts(
    text: str,
    priority: int | None,
) -> list[_RequirementDraft]:
    normalized = _normalize_requirement_text(text)
    subject = ""
    suffix = ""
    for pattern in (
        r"^(?:include|add|place|create|make)\s+(?P<subject>.+?)\s+(?P<suffix>facing\s+.+)$",
        r"^(?:include|add|place|create|make)\s+(?P<subject>.+?)\s+(?P<suffix>above\s+.+)$",
        r"^(?:include|add|place|create|make)\s+(?P<subject>.+?)\s+(?P<suffix>in the near\s+.+)$",
        r"^(?:include|add|place|create|make)\s+(?P<subject>.+?)\s+(?P<suffix>on the (?:left|right) side of the room.*)$",
    ):
        matched = re.match(pattern, normalized)
        if matched:
            subject = _normalize_entity_label(matched.group("subject"))
            suffix = str(matched.group("suffix") or "").strip()
            break
    if not subject or not suffix or not _is_specific_identity_subject(subject):
        return []

    exists_constraint = _build_count_constraint(subject, expected_count=1)
    if exists_constraint is None:
        return []
    residual_text = f"place the {subject} {suffix}".strip()
    return [
        _draft_from_constraint(
            text=f"include one {subject}",
            priority=priority,
            verifier_constraint=exists_constraint,
        ),
        _RequirementDraft(
            text=residual_text,
            req_type="hard",
            priority=priority,
            verifier_constraint=None,
        ),
    ]


def _draft_from_constraint(
    text: str,
    priority: int | None,
    verifier_constraint: VerifierConstraint | None,
) -> _RequirementDraft:
    return _RequirementDraft(
        text=text,
        req_type="hard",
        priority=priority,
        verifier_constraint=verifier_constraint,
    )


def _build_count_constraint(subject_label: str, expected_count: int) -> VerifierConstraint | None:
    if not subject_label or expected_count <= 0:
        return None
    subject = _build_verifier_object_ref(subject_label)
    if subject is None:
        return None
    return VerifierConstraint(
        predicate="count",
        subject=subject,
        object=None,
        qualifiers={"expected_count": expected_count},
    )


def _build_relation_constraint(
    predicate: str,
    subject_label: str,
    object_label: str,
) -> VerifierConstraint | None:
    if predicate not in VERIFIER_SUPPORTED_PREDICATES or predicate in {"count", "exists", "against_wall"}:
        return None
    subject = _build_verifier_object_ref(subject_label)
    object_ref = _build_verifier_object_ref(object_label)
    if subject is None or object_ref is None:
        return None
    return VerifierConstraint(
        predicate=predicate,
        subject=subject,
        object=object_ref,
        qualifiers={},
    )


def _build_against_wall_constraint(subject_label: str) -> VerifierConstraint | None:
    subject = _build_verifier_object_ref(subject_label)
    if subject is None:
        return None
    return VerifierConstraint(
        predicate="against_wall",
        subject=subject,
        object=None,
        qualifiers={},
    )


def _build_verifier_object_ref(label: str) -> VerifierObjectRef | None:
    normalized = _normalize_entity_label(label)
    if not normalized or _is_spatial_region_phrase(normalized):
        return None
    semantic_type = infer_semantic_type(normalized)
    return VerifierObjectRef(
        description=normalized,
        semantic_type=semantic_type,
        canonical_type=infer_canonical_type(normalized),
        role=_infer_role_name(normalized),
    )


def _relation_text_from_labels(predicate: str, subject_label: str, object_label: str) -> str:
    if predicate == "on_top_of":
        return f"place the {subject_label} on the {object_label}"
    if predicate == "under_support":
        return f"place the {subject_label} under the {object_label}"
    if predicate == "left_of":
        return f"place the {subject_label} to the left of the {object_label}"
    if predicate == "right_of":
        return f"place the {subject_label} to the right of the {object_label}"
    if predicate == "front_of":
        return f"place the {subject_label} in front of the {object_label}"
    if predicate == "behind":
        return f"place the {subject_label} behind the {object_label}"
    if predicate == "near":
        return f"place the {subject_label} near the {object_label}"
    if predicate == "far":
        return f"place the {subject_label} far from the {object_label}"
    if predicate == "parallel_to":
        return f"place the {subject_label} parallel to the {object_label}"
    return f"place the {subject_label} near the {object_label}"


def _is_spatial_region_phrase(label: str) -> bool:
    normalized = _normalize_requirement_text(label)
    return any(
        marker in normalized
        for marker in (
            "corner of",
            "side of the room",
            "back of the room",
            "back of the space",
            "center of the room",
            "center of the space",
            "room center",
            "foot of the bed",
            "head of the bed",
        )
    )


def _has_unresolved_subject_tail(label: str) -> bool:
    normalized = _normalize_requirement_text(label)
    return bool(re.search(r"(?:to|in|on|at)\s+the$", normalized)) or "leaning slightly back" in normalized


def _is_specific_identity_subject(label: str) -> bool:
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", label.lower())
        if token not in {"a", "an", "the", "left", "right", "room", "space"}
    ]
    return len(tokens) >= 2


def _is_non_object_anchor_label(label: str) -> bool:
    return _normalize_requirement_text(label) in {
        "room",
        "space",
        "bedroom",
        "living room",
        "livingroom",
        "dining room",
        "diningroom",
        "study room",
        "studyroom",
        "office",
        "gym",
        "entertainment room",
        "entertainmentroom",
    }


def _normalize_requirement_type(raw_type: Any, text: str) -> str:
    requirement_type = str(raw_type or "").strip().lower().replace("-", "_")
    if requirement_type in _VALID_REQUIREMENT_TYPES:
        return requirement_type
    return _infer_requirement_type(text)


def _infer_requirement_type(text: str) -> str:
    lowered = text.lower()
    if _infer_edit_operation_from_text(text):
        return "edit"
    if any(hint in lowered or hint in text for hint in _PRESERVE_HINTS):
        return "preserve"
    if any(hint in lowered or hint in text for hint in _FORBID_HINTS):
        return "forbid"
    if any(hint in lowered or hint in text for hint in _STYLE_HINTS):
        return "style"
    return "hard"


def _normalize_priority(
    raw_priority: Any, requirement_type: str, text: str, original_request: str
) -> int | None:
    if requirement_type not in {"hard", "edit"}:
        return None

    if isinstance(raw_priority, bool):
        raw_priority = int(raw_priority)
    if isinstance(raw_priority, int):
        return min(max(raw_priority, 0), 2)
    if isinstance(raw_priority, str) and raw_priority.strip().isdigit():
        return min(max(int(raw_priority.strip()), 0), 2)

    room_type = _normalize_room_type("", original_request)
    if requirement_type == "edit":
        return 1
    return _infer_hard_priority(text, room_type)


def _canonicalize_requirement_key(requirement_type: str, text: str) -> str:
    normalized_text = re.sub(r"[^\w\s]", " ", text.lower())

    common_stopwords = {
        "a",
        "an",
        "the",
        "it",
        "its",
        "there",
        "should",
        "must",
        "be",
        "have",
        "has",
        "with",
        "and",
        "that",
        "this",
        "one",
        "any",
        "once",
        "placed",
    }
    type_stopwords = {
        "hard": {
            "include",
            "includes",
            "including",
            "create",
            "make",
            "add",
            "place",
            "put",
        },
        "style": {
            "design",
            "create",
            "overall",
            "style",
            "feel",
            "look",
            "room",
            "space",
            "bedroom",
            "livingroom",
            "living",
            "diningroom",
            "dining",
            "studyroom",
            "study",
            "office",
            "gym",
            "entertainmentroom",
            "entertainment",
        },
        "forbid": {
            "do",
            "not",
            "dont",
            "don't",
            "avoid",
            "add",
            "place",
            "put",
            "appear",
        },
        "preserve": {
            "do",
            "not",
            "dont",
            "don't",
            "avoid",
            "move",
            "moving",
            "keep",
            "preserve",
            "retain",
            "leave",
        },
    }
    stopwords = common_stopwords | type_stopwords.get(requirement_type, set())
    tokens = [token for token in normalized_text.split() if token not in stopwords]
    if tokens:
        return " ".join(tokens)
    return normalized_text.strip()


def _infer_edit_operation_from_text(text: str) -> str:
    normalized = _normalize_requirement_text(text)
    if not normalized:
        return ""
    if re.match(r"^(?:remove|delete)\s+", normalized):
        return "remove"
    if re.match(r"^replace\s+", normalized) and " with " in normalized:
        return "replace"
    if re.match(r"^(?:make|scale|resize|enlarge|increase)\s+", normalized) and any(
        token in normalized for token in (" larger", " smaller", " wider", " taller", " deeper")
    ):
        return "scale"
    if re.match(r"^(?:move|shift|reposition)\s+", normalized):
        return "move"
    if re.match(r"^(?:rotate|turn)\s+", normalized):
        return "rotate"
    return ""


def _build_edit_constraint_from_text(text: str) -> EditConstraint | None:
    operation = _infer_edit_operation_from_text(text)
    if not operation:
        return None
    normalized = _normalize_requirement_text(text)

    if operation == "remove":
        matched = re.match(r"^(?:remove|delete)\s+(?:the\s+)?(?P<target>.+?)$", normalized)
        if not matched:
            return None
        target = _build_edit_target(matched.group("target"))
        if target is None:
            return None
        return EditConstraint(
            operation="remove",
            target=target,
            params={"expected_count": 0},
        )

    if operation == "replace":
        matched = re.match(
            r"^replace\s+(?:the\s+)?(?P<target>.+?)\s+with\s+(?:a|an|the\s+)?(?P<new_object>.+?)$",
            normalized,
        )
        if not matched:
            return None
        target = _build_edit_target(matched.group("target"))
        new_object = _normalize_entity_label(matched.group("new_object"))
        if target is None or not new_object:
            return None
        new_object_for_type = _normalize_replace_new_object_for_type_inference(new_object)
        return EditConstraint(
            operation="replace",
            target=target,
            params={
                "new_description": new_object,
                "new_semantic_type": infer_semantic_type(new_object_for_type),
                "new_canonical_type": infer_canonical_type(new_object_for_type),
            },
        )

    if operation == "scale":
        body = re.sub(r"^(?:make|scale|resize|enlarge|increase)\s+", "", normalized).strip()
        body = re.sub(r"^(?:the\s+)", "", body).strip()
        change_text = _extract_scale_change_suffix(body)
        if not change_text:
            return None
        target_text = body[: -len(change_text)].strip()
        target = _build_edit_target(target_text)
        if target is None:
            return None
        params = _build_scale_edit_params(change_text)
        if not params:
            return None
        return EditConstraint(
            operation="scale",
            target=target,
            params=params,
        )

    if operation == "move":
        target_text, params = _build_move_edit_params(normalized)
        if not target_text or not params:
            return None
        target = _build_edit_target(target_text)
        if target is None:
            return None
        return EditConstraint(
            operation="move",
            target=target,
            params=params,
        )

    if operation == "rotate":
        target_text, params = _build_rotate_edit_params(normalized)
        if not target_text or not params:
            return None
        target = _build_edit_target(target_text)
        if target is None:
            return None
        return EditConstraint(
            operation="rotate",
            target=target,
            params=params,
        )

    return None


def _build_scale_edit_params(change_text: str) -> dict[str, Any]:
    normalized = _normalize_requirement_text(change_text)
    if not normalized:
        return {}
    normalized = re.sub(r"\s+overall$", "", normalized).strip()

    params: dict[str, Any] = {
        "size_change": "enlarge",
        "axes": ["x", "y", "z"],
        "relative_phrase": normalized,
    }
    if "wider" in normalized:
        params["axes"] = ["x", "z"]
    if "taller" in normalized:
        params["axes"] = ["y"]
    if "deeper" in normalized:
        params["axes"] = ["z"]
    if "smaller" in normalized:
        params["size_change"] = "shrink"
        params["scale_ratio_target"] = 0.85
        params["scale_ratio_max"] = 0.95
        return params

    percent_match = re.search(
        r"(?:about\s+)?(?P<value>\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty(?:-five)?|thirty|forty|fifty)\s+percent\s+larger",
        normalized,
    )
    if percent_match:
        percent_value = _parse_edit_number(percent_match.group("value"))
        if percent_value is not None:
            target_ratio = 1.0 + (percent_value / 100.0)
            params["scale_ratio_target"] = round(target_ratio, 4)
            params["scale_ratio_min"] = round(max(1.0, target_ratio - 0.05), 4)
            params["scale_ratio_tolerance"] = 0.05
            return params

    if "noticeably larger" in normalized:
        params["scale_ratio_target"] = 1.2
        params["scale_ratio_min"] = 1.15
        return params
    if "larger" in normalized or "wider" in normalized or "taller" in normalized or "deeper" in normalized:
        params["scale_ratio_target"] = 1.15
        params["scale_ratio_min"] = 1.1
        return params
    return {}


def _build_move_edit_params(text: str) -> tuple[str, dict[str, Any]]:
    normalized = _normalize_requirement_text(text)
    if not normalized:
        return "", {}
    body = re.sub(r"^(?:move|shift|reposition)\s+", "", normalized).strip()
    body = re.sub(r"^(?:the\s+)", "", body).strip()
    relation_patterns = (
        ("front_of", r"(?P<target>.+?)\s+(?:to\s+be\s+|to\s+)?in front of\s+(?:the\s+)?(?P<reference>.+)$"),
        ("behind", r"(?P<target>.+?)\s+(?:to\s+be\s+|to\s+)?behind\s+(?:the\s+)?(?P<reference>.+)$"),
        ("left_of", r"(?P<target>.+?)\s+(?:to\s+be\s+|to\s+)?(?:to\s+the\s+left\s+of|left of)\s+(?:the\s+)?(?P<reference>.+)$"),
        ("right_of", r"(?P<target>.+?)\s+(?:to\s+be\s+|to\s+)?(?:to\s+the\s+right\s+of|right of)\s+(?:the\s+)?(?P<reference>.+)$"),
        ("near", r"(?P<target>.+?)\s+(?:closer to|near|next to|beside|adjacent to)\s+(?:the\s+)?(?P<reference>.+)$"),
    )
    for relation, pattern in relation_patterns:
        matched = re.match(pattern, body)
        if not matched:
            continue
        reference_description = _normalize_entity_label(matched.group("reference"))
        if not reference_description:
            return "", {}
        return matched.group("target"), {
            "mode": "relation",
            "relation": relation,
            "reference_description": reference_description,
            "reference_semantic_type": infer_semantic_type(reference_description),
            "reference_canonical_type": infer_canonical_type(reference_description),
            "reference_role": _infer_role_name(reference_description),
        }
    return "", {}


def _build_rotate_edit_params(text: str) -> tuple[str, dict[str, Any]]:
    normalized = _normalize_requirement_text(text)
    if not normalized:
        return "", {}
    body = re.sub(r"^(?:rotate|turn)\s+", "", normalized).strip()
    body = re.sub(r"^(?:the\s+)", "", body).strip()

    degree_match = re.match(
        r"(?P<target>.+?)\s+(?:by\s+)?(?P<degrees>\d+(?:\.\d+)?)\s+degrees(?:\s+(?P<direction>clockwise|counterclockwise))?$",
        body,
    )
    if degree_match:
        direction = str(degree_match.group("direction") or "").strip().lower()
        delta_degrees = float(degree_match.group("degrees"))
        if direction == "clockwise":
            delta_degrees *= -1.0
        return degree_match.group("target"), {
            "mode": "delta_degrees",
            "delta_degrees": delta_degrees,
            "tolerance_degrees": 15.0,
        }

    face_match = re.match(
        r"(?P<target>.+?)\s+(?:to\s+)?face\s+(?:the\s+)?(?P<reference>.+)$",
        body,
    )
    if face_match:
        reference_description = _normalize_entity_label(face_match.group("reference"))
        if not reference_description:
            return "", {}
        return face_match.group("target"), {
            "mode": "face_object",
            "reference_description": reference_description,
            "reference_semantic_type": infer_semantic_type(reference_description),
            "reference_canonical_type": infer_canonical_type(reference_description),
            "reference_role": _infer_role_name(reference_description),
            "tolerance_degrees": 20.0,
        }

    parallel_match = re.match(
        r"(?P<target>.+?)\s+(?:so\s+it\s+is\s+|to\s+be\s+|to\s+)?parallel to\s+(?:the\s+)?(?P<reference>.+)$",
        body,
    )
    if parallel_match:
        reference_description = _normalize_entity_label(parallel_match.group("reference"))
        if not reference_description:
            return "", {}
        return parallel_match.group("target"), {
            "mode": "parallel_to_object",
            "reference_description": reference_description,
            "reference_semantic_type": infer_semantic_type(reference_description),
            "reference_canonical_type": infer_canonical_type(reference_description),
            "reference_role": _infer_role_name(reference_description),
            "tolerance_degrees": 15.0,
        }

    return "", {}


def _extract_scale_change_suffix(text: str) -> str:
    normalized = _normalize_requirement_text(text)
    if not normalized:
        return ""
    percent_pattern = (
        r"(?:about\s+)?(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"fifteen|twenty(?:-five)?|thirty|forty|fifty)\s+percent\s+larger(?:\s+overall)?$"
    )
    matched = re.search(percent_pattern, normalized)
    if matched:
        return matched.group(0)
    for suffix in (
        "noticeably larger overall",
        "noticeably larger",
        "larger overall",
        "larger",
        "wider overall",
        "wider",
        "taller overall",
        "taller",
        "deeper overall",
        "deeper",
        "smaller overall",
        "smaller",
    ):
        if normalized.endswith(suffix):
            return suffix
    return ""


def _normalize_replace_new_object_for_type_inference(text: str) -> str:
    normalized = _normalize_entity_label(text)
    if not normalized:
        return ""
    size_suffix_patterns = (
        r",?\s*(?:about\s+)?\d+(?:\.\d+)?\s*(?:meters?|metres?|m|centimeters?|centimetres?|cm)\s+(?:high|tall|wide|long|deep)$",
        r",?\s*(?:about\s+)?\d+(?:\.\d+)?\s*(?:meter|metre|m|centimeter|centimetre|cm)-(?:high|tall|wide|long|deep)$",
    )
    cleaned = normalized
    for pattern in size_suffix_patterns:
        cleaned = re.sub(pattern, "", cleaned).strip(" ,")
    return cleaned or normalized


def _build_edit_target(label: str) -> EditTarget | None:
    normalized = _normalize_entity_label(label)
    if not normalized or _is_spatial_region_phrase(normalized):
        return None
    return EditTarget(
        description=normalized,
        semantic_type=infer_semantic_type(normalized),
        canonical_type=infer_canonical_type(normalized),
        role=_infer_role_name(normalized),
    )


def _normalize_edit_constraint(raw_value: Any) -> EditConstraint | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, EditConstraint):
        return EditConstraint(
            operation=raw_value.operation,
            target=EditTarget(**raw_value.target.to_dict()),
            params=dict(raw_value.params),
        )
    if not isinstance(raw_value, dict):
        return None

    operation = str(raw_value.get("operation") or "").strip().lower()
    if operation not in {"remove", "replace", "scale", "move", "rotate"}:
        return None
    target = _normalize_edit_target(raw_value.get("target"))
    if target is None:
        return None
    params = raw_value.get("params", {})
    params = dict(params) if isinstance(params, dict) else {}
    return EditConstraint(
        operation=operation,
        target=target,
        params=params,
    )


def _normalize_edit_target(raw_value: Any) -> EditTarget | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, EditTarget):
        return EditTarget(**raw_value.to_dict())
    if not isinstance(raw_value, dict):
        return None
    description = _normalize_entity_label(raw_value.get("description"))
    uid = _normalize_inline_text(raw_value.get("uid"))
    semantic_type = _normalize_symbol(raw_value.get("semantic_type"))
    canonical_type = _normalize_symbol(raw_value.get("canonical_type"))
    role = _normalize_symbol(raw_value.get("role"))
    if not any((uid, description, semantic_type, canonical_type, role)):
        return None
    if not semantic_type and description:
        semantic_type = infer_semantic_type(description, canonical_hint=canonical_type)
    if not canonical_type and description:
        canonical_type = infer_canonical_type(description)
    return EditTarget(
        uid=uid,
        description=description,
        semantic_type=semantic_type,
        canonical_type=canonical_type,
        role=role,
    )


def _parse_edit_number(raw_value: str) -> int | None:
    normalized = str(raw_value or "").strip().lower()
    if not normalized:
        return None
    if normalized.isdigit():
        return int(normalized)
    return _EDIT_NUMBER_WORDS.get(normalized)


def _normalize_verifier_constraint(raw_value: Any) -> VerifierConstraint | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, VerifierConstraint):
        raw_value = raw_value.to_dict()
    if not isinstance(raw_value, dict):
        return None

    predicate = str(raw_value.get("predicate") or "").strip()
    if predicate not in VERIFIER_SUPPORTED_PREDICATES:
        return None

    subject = _normalize_verifier_object_ref(raw_value.get("subject"))
    if subject is None:
        return None

    object_ref = _normalize_verifier_object_ref(raw_value.get("object"))
    qualifiers = raw_value.get("qualifiers", {})
    qualifiers = dict(qualifiers) if isinstance(qualifiers, dict) else {}

    if predicate == "count":
        expected_count = _coerce_optional_int(qualifiers.get("expected_count"))
        if expected_count is None:
            return None
        qualifiers = {"expected_count": expected_count}
        object_ref = None
    elif predicate in {"exists", "against_wall"}:
        object_ref = None
        qualifiers = {}
    elif object_ref is None:
        return None

    return VerifierConstraint(
        predicate=predicate,
        subject=subject,
        object=object_ref,
        qualifiers=qualifiers,
    )


def _normalize_verifier_object_ref(raw_value: Any) -> VerifierObjectRef | None:
    if raw_value is None:
        return None
    if isinstance(raw_value, VerifierObjectRef):
        raw_value = raw_value.to_dict()
    if not isinstance(raw_value, dict):
        return None

    description = _normalize_inline_text(raw_value.get("description"))
    cleaned_description = _normalize_entity_label(description) if description else ""
    raw_semantic_type = _normalize_symbol(raw_value.get("semantic_type"))
    raw_canonical_type = _normalize_symbol(raw_value.get("canonical_type"))
    role = _normalize_symbol(raw_value.get("role"))
    if not description and not raw_semantic_type and not raw_canonical_type and not role:
        return None
    semantic_type = raw_semantic_type
    if not semantic_type and cleaned_description:
        semantic_type = infer_semantic_type(cleaned_description, canonical_hint=raw_canonical_type)
    if not semantic_type and raw_canonical_type:
        semantic_type = infer_semantic_type(raw_canonical_type, canonical_hint=raw_canonical_type)
    canonical_type = infer_canonical_type(cleaned_description) if cleaned_description else ""
    if not canonical_type:
        canonical_type = raw_canonical_type
    return VerifierObjectRef(
        description=description,
        semantic_type=semantic_type,
        canonical_type=canonical_type,
        role=role,
    )


def _infer_role_name(label: str) -> str:
    normalized = _normalize_requirement_text(label)
    if "left nightstand" in normalized:
        return "left_nightstand"
    if "right nightstand" in normalized:
        return "right_nightstand"
    if "desk" in normalized and "bookshelf" in normalized:
        return "desk_bookshelf"
    if normalized == "bed":
        return "bed_anchor"
    return ""


def _normalize_requirement_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower()).rstrip(".")


def _normalize_inline_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def _normalize_symbol(text: Any) -> str:
    normalized = _normalize_inline_text(text).lower().replace(" ", "_")
    return normalized


def _normalize_entity_label(text: str) -> str:
    normalized = _normalize_requirement_text(text)
    normalized = re.sub(r"^(?:include|add|place|put|display|create|make)\s+", "", normalized)
    normalized = re.sub(r"^(?:a|an|the|another)\s+", "", normalized)
    return normalized.strip()


def _coerce_optional_int(raw_value: Any) -> int | None:
    if isinstance(raw_value, bool):
        return int(raw_value)
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, str) and raw_value.strip().isdigit():
        return int(raw_value.strip())
    return None


def _parse_count_word(raw_value: str | None) -> int | None:
    if not raw_value:
        return None
    value = raw_value.strip().lower()
    if value in {"a", "an"}:
        return 1
    if value.isdigit():
        return int(value)
    number_words = {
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
    return number_words.get(value)


def _infer_hard_priority(text: str, room_type: str) -> int:
    lowered = text.lower()

    room_core_keywords = {
        "bedroom": ("bed",),
        "livingroom": ("main sofa", "sofa", "sectional"),
        "diningroom": ("dining table", "round dining table", "table"),
        "studyroom": ("desk",),
        "office": ("desk",),
        "gym": ("treadmill", "exercise bike", "bench"),
        "entertainmentroom": ("main sofa", "sofa", "pool table", "gaming desk", "tv stand"),
    }
    secondary_keywords = (
        "reading corner",
        "study corner",
        "workspace",
        "work area",
        "seating area",
        "dining chair",
        "office chair",
        "wardrobe",
        "storage cabinet",
    )
    supplementary_keywords = (
        "chair",
        "lamp",
        "nightstand",
        "side table",
        "bookshelf",
        "cabinet",
        "floor lamp",
        "armchair",
        "stool",
        "bench",
    )

    if any(keyword in lowered for keyword in room_core_keywords.get(room_type, ())):
        return 0
    if any(keyword in lowered for keyword in secondary_keywords):
        return 1
    if any(keyword in lowered for keyword in supplementary_keywords):
        return 2
    return 2


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _unique_requirement_id_for_entries(entries: Any) -> str:
    matches = sorted({entry.requirement_id for entry in entries})
    if len(matches) == 1:
        return matches[0]
    return ""


def _match_tokens_for_ref(ref: VerifierObjectRef | None) -> frozenset[str]:
    if ref is None:
        return frozenset()
    description = _normalize_requirement_text(getattr(ref, "description", ""))
    semantic_type = _normalize_symbol(getattr(ref, "semantic_type", ""))
    canonical_type = _normalize_symbol(getattr(ref, "canonical_type", ""))
    return _match_tokens_for_description(description, semantic_type, canonical_type)


def _match_tokens_for_description(
    description: str,
    semantic_type: str = "",
    canonical_type: str = "",
) -> frozenset[str]:
    tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", description)
        if token not in _MATCH_TOKEN_STOPWORDS
    }
    semantic_tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", semantic_type.replace("_", " "))
        if token
    }
    canonical_tokens = {
        token
        for token in re.findall(r"[a-z0-9]+", canonical_type.replace("_", " "))
        if token
    }
    return frozenset((tokens - canonical_tokens) | semantic_tokens)


def _match_token_overlap_score(lhs: frozenset[str], rhs: frozenset[str]) -> int:
    return len(lhs & rhs)
