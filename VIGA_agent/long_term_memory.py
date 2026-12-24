from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .memory import (
    PreferenceMemorySnapshot,
    SceneGraphSnapshot,
    SceneGraphUpdater,
    initialize_preference_memory,
    summarize_preference_memory,
    summarize_scene_graph,
    update_preference_memory,
)
from .schemas import DesignBrief, ExecutionResult, WorkingMemory
from .skills.skill_matcher import match_skills_for_requirement


@dataclass(slots=True)
class LongTermMemoryState:
    enabled: bool = False
    preference_memory: PreferenceMemorySnapshot | None = None
    scene_graph_memory: SceneGraphSnapshot | None = None
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "preference_memory": (
                self.preference_memory.to_dict() if self.preference_memory is not None else None
            ),
            "scene_graph_memory": (
                self.scene_graph_memory.to_dict() if self.scene_graph_memory is not None else None
            ),
            "diagnostics": list(self.diagnostics),
        }


def initialize_long_term_memory(
    *,
    design_brief: DesignBrief,
    current_scene: dict[str, Any],
    enable_long_term_memory: bool,
    enable_preference_memory: bool,
    enable_scene_graph_memory: bool,
    user_id: str = "session_local",
) -> LongTermMemoryState:
    if not enable_long_term_memory:
        return LongTermMemoryState(enabled=False)

    diagnostics: list[str] = []
    preference_memory = None
    scene_graph_memory = None

    if enable_preference_memory:
        preference_memory = initialize_preference_memory(user_id)
        preference_memory = update_preference_memory(
            preference_memory,
            design_brief=design_brief,
            room_type=design_brief.room_type,
            turn_index=0,
        )
        diagnostics.append(
            f"initialized preference memory with {len(preference_memory.entries)} entries"
        )

    if enable_scene_graph_memory:
        scene_graph_memory = SceneGraphUpdater().initialize(
            current_scene,
            room_type=design_brief.room_type,
            scene_id=str(current_scene.get("scene_id") or "scene_graph"),
        )
        diagnostics.append(
            f"initialized scene graph with {len(scene_graph_memory.nodes)} nodes"
        )

    return LongTermMemoryState(
        enabled=True,
        preference_memory=preference_memory,
        scene_graph_memory=scene_graph_memory,
        diagnostics=diagnostics,
    )


def update_long_term_memory(
    state: LongTermMemoryState | None,
    *,
    design_brief: DesignBrief,
    current_scene: dict[str, Any],
    turn_index: int,
    execution_result: ExecutionResult | None = None,
) -> LongTermMemoryState:
    if state is None or not state.enabled:
        return LongTermMemoryState(enabled=False)

    diagnostics = list(state.diagnostics)
    preference_memory = state.preference_memory
    scene_graph_memory = state.scene_graph_memory

    if preference_memory is not None:
        # Current closed-loop runs do not receive new per-turn user utterances, so
        # preference memory remains stable after initialization unless new message
        # plumbing is added later.
        diagnostics.append(
            f"preference memory retained {len(preference_memory.entries)} entries at turn {turn_index}"
        )

    if scene_graph_memory is not None:
        scene_graph_memory = SceneGraphUpdater().update(
            scene_graph_memory,
            current_scene,
            room_type=design_brief.room_type,
            turn_index=turn_index,
            execution_result=execution_result,
        )
        diagnostics.append(
            f"updated scene graph to version {scene_graph_memory.version} at turn {turn_index}"
        )

    return LongTermMemoryState(
        enabled=True,
        preference_memory=preference_memory,
        scene_graph_memory=scene_graph_memory,
        diagnostics=diagnostics,
    )


def build_long_term_memory_summary(
    state: LongTermMemoryState | None,
    *,
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    enable_skill_retrieval_from_graph: bool = False,
    skill_limit: int = 3,
) -> dict[str, Any]:
    if state is None or not state.enabled:
        return {}

    summary: dict[str, Any] = {
        "enabled": True,
        "active_modules": [],
    }

    if state.preference_memory is not None:
        summary["active_modules"].append("preference_memory")
        summary["preference_memory"] = summarize_preference_memory(state.preference_memory)

    if state.scene_graph_memory is not None:
        summary["active_modules"].append("scene_graph_memory")
        summary["scene_graph_memory"] = summarize_scene_graph(state.scene_graph_memory)

    if (
        enable_skill_retrieval_from_graph
        and state.scene_graph_memory is not None
        and working_memory.current_focus_requirement_id
    ):
        requirement = next(
            (
                item
                for item in design_brief.requirements
                if item.id == working_memory.current_focus_requirement_id
            ),
            None,
        )
        if requirement is not None:
            skill_matches = match_skills_for_requirement(
                requirement,
                state.scene_graph_memory,
                room_type=design_brief.room_type,
            )
            if skill_matches:
                summary["active_modules"].append("skill_retrieval_from_graph")
                summary["skill_hints"] = [
                    item.to_dict()
                    for item in skill_matches[: max(int(skill_limit), 0)]
                ]

    summary["active_modules"] = list(dict.fromkeys(summary["active_modules"]))
    return summary
