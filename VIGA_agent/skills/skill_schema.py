from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


RequirementEndpoint = Literal["subject", "object"]
ReferenceSource = Literal["anchor", "subject", "object"]


@dataclass(slots=True)
class SkillRequirementMatch:
    requirement_type: str = "hard"
    constraint_kind: str = ""
    predicates: list[str] = field(default_factory=list)
    subject_canonical_types: list[str] = field(default_factory=list)
    object_canonical_types: list[str] = field(default_factory=list)
    subject_roles: list[str] = field(default_factory=list)
    object_roles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SkillGraphMatch:
    anchor_from_requirement: RequirementEndpoint = "object"
    anchor_canonical_types: list[str] = field(default_factory=list)
    anchor_roles: list[str] = field(default_factory=list)
    required_group_patterns: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SkillToolTemplateStep:
    name: str
    relation: str = ""
    relation_from_requirement: bool = False
    target_from_requirement: RequirementEndpoint = "subject"
    reference_from: ReferenceSource = "anchor"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SkillDefinition:
    skill_id: str
    description: str
    room_types: list[str] = field(default_factory=list)
    requirement_match: SkillRequirementMatch = field(default_factory=SkillRequirementMatch)
    graph_match: SkillGraphMatch = field(default_factory=SkillGraphMatch)
    tool_template: list[SkillToolTemplateStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "description": self.description,
            "room_types": list(self.room_types),
            "requirement_match": self.requirement_match.to_dict(),
            "graph_match": self.graph_match.to_dict(),
            "tool_template": [item.to_dict() for item in self.tool_template],
        }


@dataclass(slots=True)
class SkillMatchPreview:
    skill_id: str
    requirement_id: str
    requirement_predicate: str
    anchor_uid: str = ""
    anchor_label: str = ""
    room_type: str = ""
    matched_subject_uid: str = ""
    matched_object_uid: str = ""
    reasons: list[str] = field(default_factory=list)
    tool_preview: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
