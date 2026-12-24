from __future__ import annotations

from .skill_schema import (
    SkillDefinition,
    SkillGraphMatch,
    SkillRequirementMatch,
    SkillToolTemplateStep,
)


def build_default_skill_library() -> list[SkillDefinition]:
    return [
        SkillDefinition(
            skill_id="desk_chair_pair",
            description="When a hard placement requirement asks for a chair in front of a desk, suggest a local desk-chair edit plan.",
            room_types=["studyroom", "office", "bedroom"],
            requirement_match=SkillRequirementMatch(
                requirement_type="hard",
                constraint_kind="placement",
                predicates=["front_of"],
                subject_canonical_types=["chair"],
                object_canonical_types=["desk"],
            ),
            graph_match=SkillGraphMatch(
                anchor_from_requirement="object",
                anchor_canonical_types=["desk"],
            ),
            tool_template=[
                SkillToolTemplateStep(
                    name="add_object_with_relation",
                    relation="front_of",
                    target_from_requirement="subject",
                    reference_from="anchor",
                )
            ],
        ),
        SkillDefinition(
            skill_id="bedside_nightstand_relation",
            description="When a hard placement requirement asks for a nightstand on one side of a bed, suggest a bedside completion plan.",
            room_types=["bedroom"],
            requirement_match=SkillRequirementMatch(
                requirement_type="hard",
                constraint_kind="placement",
                predicates=["left_of", "right_of"],
                subject_canonical_types=["nightstand"],
                object_canonical_types=["bed"],
            ),
            graph_match=SkillGraphMatch(
                anchor_from_requirement="object",
                anchor_canonical_types=["bed"],
            ),
            tool_template=[
                SkillToolTemplateStep(
                    name="add_object_with_relation",
                    relation_from_requirement=True,
                    target_from_requirement="subject",
                    reference_from="anchor",
                )
            ],
        ),
        SkillDefinition(
            skill_id="place_on_support",
            description="When a hard placement requirement asks for an object on top of a support, suggest the dedicated support-placement tool.",
            room_types=["bedroom", "livingroom", "studyroom", "office", "diningroom"],
            requirement_match=SkillRequirementMatch(
                requirement_type="hard",
                constraint_kind="placement",
                predicates=["on_top_of"],
                object_canonical_types=["nightstand", "desk", "table", "dresser", "shelf", "bench", "cabinet"],
            ),
            graph_match=SkillGraphMatch(
                anchor_from_requirement="object",
            ),
            tool_template=[
                SkillToolTemplateStep(
                    name="place_on_support",
                    target_from_requirement="subject",
                    reference_from="anchor",
                )
            ],
        ),
        SkillDefinition(
            skill_id="place_under_support",
            description="When a hard placement requirement asks for an object under a bench, desk, or similar support, suggest the dedicated under-support tool.",
            room_types=["bedroom", "livingroom", "studyroom", "office", "diningroom"],
            requirement_match=SkillRequirementMatch(
                requirement_type="hard",
                constraint_kind="placement",
                predicates=["under_support"],
                object_canonical_types=["bench", "desk", "table", "console", "rack"],
            ),
            graph_match=SkillGraphMatch(
                anchor_from_requirement="object",
            ),
            tool_template=[
                SkillToolTemplateStep(
                    name="place_under_support",
                    target_from_requirement="subject",
                    reference_from="anchor",
                )
            ],
        ),
    ]
