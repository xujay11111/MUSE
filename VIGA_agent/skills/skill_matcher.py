from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..memory.scene_graph_schema import SceneGraphNode, SceneGraphSnapshot
from ..schemas import Requirement
from .skill_library import build_default_skill_library
from .skill_schema import SkillDefinition, SkillMatchPreview, SkillToolTemplateStep


@dataclass(slots=True)
class _RequirementContext:
    requirement_id: str
    requirement_type: str
    constraint_kind: str
    predicate: str
    subject_description: str
    subject_canonical_type: str
    subject_role: str
    object_description: str
    object_canonical_type: str
    object_role: str


def match_skills_for_requirement(
    requirement: Requirement,
    graph: SceneGraphSnapshot | None,
    *,
    room_type: str = "",
    skill_library: list[SkillDefinition] | None = None,
) -> list[SkillMatchPreview]:
    library = skill_library or build_default_skill_library()
    context = _build_requirement_context(requirement)
    if context.requirement_type != "hard":
        return []

    resolved_room_type = str(room_type or getattr(graph, "room_type", "") or "").strip().lower()
    matches: list[SkillMatchPreview] = []
    for skill in library:
        preview = _match_single_skill(skill, context, graph, resolved_room_type)
        if preview is not None:
            matches.append(preview)
    return matches


def _match_single_skill(
    skill: SkillDefinition,
    context: _RequirementContext,
    graph: SceneGraphSnapshot | None,
    room_type: str,
) -> SkillMatchPreview | None:
    reasons: list[str] = []
    if skill.room_types and room_type and room_type not in {item.lower() for item in skill.room_types}:
        return None
    if skill.requirement_match.requirement_type and context.requirement_type != skill.requirement_match.requirement_type:
        return None
    if skill.requirement_match.constraint_kind and context.constraint_kind != skill.requirement_match.constraint_kind:
        return None
    if skill.requirement_match.predicates and context.predicate not in {item.lower() for item in skill.requirement_match.predicates}:
        return None
    if skill.requirement_match.subject_canonical_types and context.subject_canonical_type not in {
        item.lower() for item in skill.requirement_match.subject_canonical_types
    }:
        return None
    if skill.requirement_match.object_canonical_types and context.object_canonical_type not in {
        item.lower() for item in skill.requirement_match.object_canonical_types
    }:
        return None
    if skill.requirement_match.subject_roles and context.subject_role not in {
        item.lower() for item in skill.requirement_match.subject_roles
    }:
        return None
    if skill.requirement_match.object_roles and context.object_role not in {
        item.lower() for item in skill.requirement_match.object_roles
    }:
        return None

    reasons.append(f"requirement predicate matched: {context.predicate or 'none'}")

    anchor_node = _resolve_anchor_node(skill, context, graph)
    if graph is not None and anchor_node is None:
        return None
    if anchor_node is not None:
        reasons.append(f"anchor matched in scene graph: {anchor_node.id}")

    subject_node = _resolve_requirement_endpoint_node("subject", context, graph)
    object_node = _resolve_requirement_endpoint_node("object", context, graph)

    preview = SkillMatchPreview(
        skill_id=skill.skill_id,
        requirement_id=context.requirement_id,
        requirement_predicate=context.predicate,
        anchor_uid=anchor_node.id if anchor_node is not None else "",
        anchor_label=anchor_node.label if anchor_node is not None else "",
        room_type=room_type,
        matched_subject_uid=subject_node.id if subject_node is not None else "",
        matched_object_uid=object_node.id if object_node is not None else "",
        reasons=reasons,
        tool_preview=[
            _build_tool_preview(
                step=step,
                context=context,
                anchor_node=anchor_node,
                subject_node=subject_node,
                object_node=object_node,
            )
            for step in skill.tool_template
        ],
    )
    return preview


def _build_requirement_context(requirement: Requirement) -> _RequirementContext:
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    subject = getattr(verifier_constraint, "subject", None)
    object_ref = getattr(verifier_constraint, "object", None)
    predicate = str(getattr(verifier_constraint, "predicate", "") or "").strip().lower()
    return _RequirementContext(
        requirement_id=str(getattr(requirement, "id", "") or ""),
        requirement_type=str(getattr(requirement, "type", "") or "").strip().lower(),
        constraint_kind=_derive_constraint_kind(requirement),
        predicate=predicate,
        subject_description=_normalized_object_field(subject, "description"),
        subject_canonical_type=_normalized_object_field(subject, "canonical_type"),
        subject_role=_normalized_object_field(subject, "role"),
        object_description=_normalized_object_field(object_ref, "description"),
        object_canonical_type=_normalized_object_field(object_ref, "canonical_type"),
        object_role=_normalized_object_field(object_ref, "role"),
    )


def _derive_constraint_kind(requirement: Requirement | None) -> str:
    if requirement is None or getattr(requirement, "type", "") != "hard":
        return ""
    explicit = str(getattr(requirement, "constraint_kind", "") or "").strip().lower()
    if explicit in {"entity", "placement", "layout"}:
        return explicit
    verifier_constraint = getattr(requirement, "verifier_constraint", None)
    predicate = str(getattr(verifier_constraint, "predicate", "") or "").strip().lower()
    if predicate in {"count", "exists"}:
        return "entity"
    if predicate:
        return "placement"
    return "layout"


def _normalized_object_field(raw_value: Any, field_name: str) -> str:
    if raw_value is None:
        return ""
    if isinstance(raw_value, dict):
        return str(raw_value.get(field_name, "") or "").strip().lower()
    return str(getattr(raw_value, field_name, "") or "").strip().lower()


def _resolve_anchor_node(
    skill: SkillDefinition,
    context: _RequirementContext,
    graph: SceneGraphSnapshot | None,
) -> SceneGraphNode | None:
    if graph is None:
        return None
    endpoint = skill.graph_match.anchor_from_requirement
    endpoint_node = _resolve_requirement_endpoint_node(endpoint, context, graph)
    if endpoint_node is None:
        return None
    anchor_canonical_types = {item.lower() for item in skill.graph_match.anchor_canonical_types if item}
    if anchor_canonical_types and endpoint_node.canonical_type.strip().lower() not in anchor_canonical_types:
        return None
    anchor_roles = " ".join(skill.graph_match.anchor_roles).strip().lower()
    if anchor_roles and not _node_matches(
        endpoint_node,
        canonical_type="",
        role=anchor_roles,
        description="",
    ):
        return None
    required_patterns = {item.lower() for item in skill.graph_match.required_group_patterns}
    if not required_patterns:
        return endpoint_node
    groups = [
        group
        for group in graph.groups
        if group.pattern.lower() in required_patterns and endpoint_node.id in set(group.members)
    ]
    return endpoint_node if groups else None


def _resolve_requirement_endpoint_node(
    endpoint: str,
    context: _RequirementContext,
    graph: SceneGraphSnapshot | None,
) -> SceneGraphNode | None:
    if graph is None:
        return None
    if endpoint == "subject":
        canonical_type = context.subject_canonical_type
        role = context.subject_role
        description = context.subject_description
    else:
        canonical_type = context.object_canonical_type
        role = context.object_role
        description = context.object_description
    candidates = [
        node
        for node in graph.nodes
        if node.node_type == "object"
        and _node_matches(node, canonical_type=canonical_type, role=role, description=description)
    ]
    return candidates[0] if candidates else None


def _node_matches(
    node: SceneGraphNode,
    *,
    canonical_type: str,
    role: str,
    description: str,
) -> bool:
    if canonical_type and not _canonical_type_matches(node.canonical_type, canonical_type):
        return False
    if role:
        role_tokens = [token for token in role.replace("_", " ").split() if token]
        label_text = f"{node.label} {' '.join(node.role_tags)}".lower()
        if not all(token in label_text for token in role_tokens):
            return False
    if description:
        desc_tokens = [token for token in description.lower().split() if len(token) > 2]
        if desc_tokens:
            label_text = node.label.lower()
            if not any(token in label_text for token in desc_tokens[:2]):
                return False
    return True


def _canonical_type_matches(node_canonical_type: str, required_canonical_type: str) -> bool:
    normalized_node = str(node_canonical_type or "").strip().lower().replace("_", "")
    normalized_required = str(required_canonical_type or "").strip().lower().replace("_", "")
    if not normalized_required:
        return True
    if normalized_node == normalized_required:
        return True
    if normalized_node and (
        normalized_required.endswith(normalized_node) or normalized_node.endswith(normalized_required)
    ):
        return True
    return False


def _build_tool_preview(
    *,
    step: SkillToolTemplateStep,
    context: _RequirementContext,
    anchor_node: SceneGraphNode | None,
    subject_node: SceneGraphNode | None,
    object_node: SceneGraphNode | None,
) -> dict[str, Any]:
    relation = context.predicate if step.relation_from_requirement else step.relation
    reference_node = _resolve_reference_node(step.reference_from, anchor_node, subject_node, object_node)
    target_node = subject_node if step.target_from_requirement == "subject" else object_node
    target_description = (
        context.subject_description if step.target_from_requirement == "subject" else context.object_description
    )

    if step.name == "add_object_with_relation":
        if target_node is not None:
            return {
                "name": "reposition_object_by_relation",
                "arguments": {
                    "uid": target_node.id,
                    "reference_uid": reference_node.id if reference_node is not None else "",
                    "relation": relation,
                },
                "source": "skill_preview",
                "preview_only": True,
            }
        return {
            "name": "add_object_with_relation",
            "arguments": {
                "object_description": target_description,
                "reference_uid": reference_node.id if reference_node is not None else "",
                "relation": relation,
            },
            "source": "skill_preview",
            "preview_only": True,
        }

    if step.name == "place_on_support":
        arguments: dict[str, Any] = {
            "support_uid": reference_node.id if reference_node is not None else "",
        }
        if target_node is not None:
            arguments["uid"] = target_node.id
        else:
            arguments["object_description"] = target_description
        return {
            "name": "place_on_support",
            "arguments": arguments,
            "source": "skill_preview",
            "preview_only": True,
        }

    if step.name == "place_under_support":
        arguments = {
            "support_uid": reference_node.id if reference_node is not None else "",
        }
        if target_node is not None:
            arguments["uid"] = target_node.id
        else:
            arguments["object_description"] = target_description
        return {
            "name": "place_under_support",
            "arguments": arguments,
            "source": "skill_preview",
            "preview_only": True,
        }

    return {
        "name": step.name,
        "arguments": {},
        "source": "skill_preview",
        "preview_only": True,
    }


def _resolve_reference_node(
    source: str,
    anchor_node: SceneGraphNode | None,
    subject_node: SceneGraphNode | None,
    object_node: SceneGraphNode | None,
) -> SceneGraphNode | None:
    if source == "subject":
        return subject_node
    if source == "object":
        return object_node
    return anchor_node
