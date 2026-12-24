from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import re
from typing import Any

from utils.scene_ids import ensure_scene_object_uids, iter_scene_objects

from .interfaces import (
    BriefParser,
    Executor,
    FeedbackAgent,
    HardRequirementVerifier,
    PhysicsEvaluator,
    PhysicsOptimizer,
    Planner,
    Renderer,
    SceneInitializer,
    SurfaceAgent,
)
from .hard_requirement_verifier import APIRuleBasedHardRequirementVerifier
from .surface_agent import APISurfaceAgent
from .memory_updater import (
    bootstrap_working_memory,
    initialize_working_memory,
    update_working_memory,
)
from .long_term_memory import (
    LongTermMemoryState,
    build_long_term_memory_summary,
    initialize_long_term_memory,
    update_long_term_memory,
)
from .schemas import (
    AssetSelectionResult,
    DesignBrief,
    ExecutionResult,
    ExecutorRunResult,
    Feedback,
    FeedbackIssue,
    RenderArtifact,
    WorkingMemory,
)
from .spatial_constraints import collect_scene_object_views, match_objects


@dataclass(slots=True)
class ClosedLoopConfig:
    max_turns: int = 5
    stall_turn_limit: int = 3
    stop_on_planner_terminate: bool = True
    evaluate_initial_scene: bool = True
    initial_full_physics_repair: bool = True
    initial_full_physics_repair_max_steps: int = 100
    per_turn_micro_physics_repair: bool = True
    per_turn_micro_physics_repair_max_steps: int = 5
    micro_repair_scope: str = "changed_ids_only"
    enforce_clean_final_physics: bool = True
    final_physics_cleanup_passes: int = 12
    enable_long_term_memory: bool = False
    enable_preference_memory: bool = False
    enable_scene_graph_memory: bool = False
    enable_skill_retrieval_from_graph: bool = False


@dataclass(slots=True)
class ClosedLoopTurn:
    turn_index: int
    planner_tool_calls: list[dict[str, Any]]
    executor_run_result: ExecutorRunResult
    render_artifact: RenderArtifact
    feedback: Feedback
    working_memory_before: WorkingMemory
    working_memory_after: WorkingMemory
    long_term_memory_summary_before: dict[str, Any] = field(default_factory=dict)
    long_term_memory_summary_after: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "planner_tool_calls": list(self.planner_tool_calls),
            "executor_run_result": self.executor_run_result.to_dict(),
            "render_artifact": self.render_artifact.to_dict(),
            "feedback": self.feedback.to_dict(),
            "working_memory_before": self.working_memory_before.to_dict(),
            "working_memory_after": self.working_memory_after.to_dict(),
            "long_term_memory_summary_before": dict(self.long_term_memory_summary_before),
            "long_term_memory_summary_after": dict(self.long_term_memory_summary_after),
        }


@dataclass(slots=True)
class ClosedLoopRunResult:
    user_request: str
    design_brief: DesignBrief
    initial_scene: dict[str, Any]
    initial_working_memory: WorkingMemory
    initial_feedback: Feedback
    initial_render_artifact: RenderArtifact
    final_scene: dict[str, Any]
    final_working_memory: WorkingMemory
    final_feedback: Feedback
    initial_long_term_memory_summary: dict[str, Any] = field(default_factory=dict)
    final_long_term_memory_summary: dict[str, Any] = field(default_factory=dict)
    turns: list[ClosedLoopTurn] = field(default_factory=list)
    status: str = "stopped"
    stop_reason: str = ""
    initial_asset_selection_result: AssetSelectionResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_request": self.user_request,
            "design_brief": self.design_brief.to_dict(),
            "initial_scene": self.initial_scene,
            "initial_working_memory": self.initial_working_memory.to_dict(),
            "initial_feedback": self.initial_feedback.to_dict(),
            "initial_render_artifact": self.initial_render_artifact.to_dict(),
            "initial_long_term_memory_summary": dict(self.initial_long_term_memory_summary),
            "final_scene": self.final_scene,
            "final_working_memory": self.final_working_memory.to_dict(),
            "final_feedback": self.final_feedback.to_dict(),
            "final_long_term_memory_summary": dict(self.final_long_term_memory_summary),
            "turns": [turn.to_dict() for turn in self.turns],
            "status": self.status,
            "stop_reason": self.stop_reason,
            "initial_asset_selection_result": (
                self.initial_asset_selection_result.to_dict()
                if self.initial_asset_selection_result is not None
                else None
            ),
        }


class APIClosedLoopAgent:
    """Orchestrate the full VIGA closed loop from brief parsing to memory update."""

    def __init__(
        self,
        brief_parser: BriefParser | None,
        planner: Planner,
        executor: Executor,
        renderer: Renderer,
        feedback_agent: FeedbackAgent,
        scene_initializer: SceneInitializer | None = None,
        surface_agent: SurfaceAgent | None = None,
        hard_requirement_verifier: HardRequirementVerifier | None = None,
        physics_evaluator: PhysicsEvaluator | None = None,
        physics_optimizer: PhysicsOptimizer | None = None,
        config: ClosedLoopConfig | None = None,
    ):
        self.brief_parser = brief_parser
        self.planner = planner
        self.executor = executor
        self.renderer = renderer
        self.feedback_agent = feedback_agent
        self.scene_initializer = scene_initializer
        self.surface_agent = surface_agent or APISurfaceAgent()
        self.hard_requirement_verifier = hard_requirement_verifier or APIRuleBasedHardRequirementVerifier()
        self.physics_evaluator = physics_evaluator
        self.physics_optimizer = physics_optimizer
        self.config = config or ClosedLoopConfig()

    def run(
        self,
        user_request: str,
        initial_scene: dict[str, Any] | None = None,
    ) -> ClosedLoopRunResult:
        if self.brief_parser is None:
            raise ValueError("brief_parser is required when calling run(user_request=...)")
        design_brief = self.brief_parser.parse_design_brief(user_request)
        return self.run_with_design_brief(
            design_brief=design_brief,
            initial_scene=initial_scene,
            user_request=user_request,
        )

    def run_with_design_brief(
        self,
        design_brief: DesignBrief,
        initial_scene: dict[str, Any] | None = None,
        user_request: str = "",
    ) -> ClosedLoopRunResult:
        current_scene = self._prepare_initial_scene(
            design_brief=design_brief,
            initial_scene=initial_scene,
            user_request=user_request,
        )
        current_scene = ensure_scene_object_uids(current_scene)
        current_scene = self._apply_surface_postprocess(design_brief, current_scene)
        current_scene, initial_asset_selection_result = self._resolve_initial_scene(current_scene)
        current_scene = ensure_scene_object_uids(current_scene)
        current_scene = self._apply_surface_postprocess(design_brief, current_scene)
        _bind_edit_requirements_to_reference_scene(design_brief, current_scene)
        initial_working_memory = initialize_working_memory(design_brief, current_scene)
        working_memory = initial_working_memory
        long_term_memory = initialize_long_term_memory(
            design_brief=design_brief,
            current_scene=current_scene,
            enable_long_term_memory=self.config.enable_long_term_memory,
            enable_preference_memory=self.config.enable_preference_memory,
            enable_scene_graph_memory=self.config.enable_scene_graph_memory,
        )
        current_scene, _initial_physics_optimization_result = self._maybe_run_initial_full_physics_repair(
            design_brief=design_brief,
            working_memory=working_memory,
            current_scene=current_scene,
        )
        current_scene = ensure_scene_object_uids(current_scene)
        current_scene = self._apply_surface_postprocess(design_brief, current_scene)
        _bind_edit_requirements_to_reference_scene(design_brief, current_scene)
        initial_scene_snapshot = deepcopy(current_scene)
        initial_working_memory = initialize_working_memory(design_brief, current_scene)
        initial_feedback = Feedback()
        initial_render_artifact = _build_empty_render_artifact()
        working_memory = initial_working_memory
        initial_long_term_memory_summary = build_long_term_memory_summary(
            long_term_memory,
            design_brief=design_brief,
            working_memory=working_memory,
            enable_skill_retrieval_from_graph=self.config.enable_skill_retrieval_from_graph,
        )

        if self.config.evaluate_initial_scene:
            current_scene, initial_physics_issues, _ = self._apply_physics_postprocess(
                design_brief=design_brief,
                working_memory=working_memory,
                scene=current_scene,
                allow_repair=False,
            )
            current_scene = self._apply_surface_postprocess(design_brief, current_scene)
            initial_render_artifact = self.renderer.render_scene(
                current_scene,
                turn_index=working_memory.turn_index,
            )
            initial_feedback = self.feedback_agent.generate_feedback(
                design_brief=design_brief,
                working_memory=working_memory,
                last_tool_calls=[],
                current_scene=current_scene,
                execution_result=_build_noop_execution_result(),
                render_artifact=initial_render_artifact,
            )
            initial_feedback = _finalize_feedback(
                initial_feedback,
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                hard_requirement_verifier=self.hard_requirement_verifier,
                physics_issues=initial_physics_issues,
            )
            current_scene, initial_feedback, initial_render_artifact, _ = self._maybe_run_final_physics_repair(
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                feedback=initial_feedback,
                render_artifact=initial_render_artifact,
                last_tool_calls=[],
                execution_result=_build_noop_execution_result(),
                turn_index=working_memory.turn_index,
            )
            working_memory = bootstrap_working_memory(
                design_brief=design_brief,
                initial_working_memory=working_memory,
                current_scene=current_scene,
                feedback=initial_feedback,
            )
            long_term_memory = update_long_term_memory(
                long_term_memory,
                design_brief=design_brief,
                current_scene=current_scene,
                turn_index=working_memory.turn_index,
                execution_result=_build_noop_execution_result(),
            )
            initial_long_term_memory_summary = build_long_term_memory_summary(
                long_term_memory,
                design_brief=design_brief,
                working_memory=working_memory,
                enable_skill_retrieval_from_graph=self.config.enable_skill_retrieval_from_graph,
            )

        turns: list[ClosedLoopTurn] = []
        final_feedback = initial_feedback
        final_long_term_memory_summary = initial_long_term_memory_summary

        if initial_feedback.should_terminate:
            return self._build_terminal_result(
                user_request=user_request or design_brief.original_request,
                design_brief=design_brief,
                initial_scene_snapshot=initial_scene_snapshot,
                initial_working_memory=initial_working_memory,
                initial_feedback=initial_feedback,
                initial_render_artifact=initial_render_artifact,
                initial_long_term_memory_summary=initial_long_term_memory_summary,
                current_scene=current_scene,
                final_working_memory=working_memory,
                final_feedback=initial_feedback,
                long_term_memory_state=long_term_memory,
                final_long_term_memory_summary=final_long_term_memory_summary,
                turns=[],
                status="completed",
                stop_reason="initial_scene_already_satisfies_requirements",
                initial_asset_selection_result=initial_asset_selection_result,
                last_tool_calls=[],
                execution_result=_build_noop_execution_result(),
                render_artifact=initial_render_artifact,
                turn_index=working_memory.turn_index,
            )

        stall_rounds = 0
        stall_rounds_had_scene_changes = False

        for _ in range(self.config.max_turns):
            working_memory_before = deepcopy(working_memory)
            long_term_memory_summary_before = build_long_term_memory_summary(
                long_term_memory,
                design_brief=design_brief,
                working_memory=working_memory_before,
                enable_skill_retrieval_from_graph=self.config.enable_skill_retrieval_from_graph,
            )
            planner_tool_calls = self.planner.plan_tool_calls(
                design_brief=design_brief,
                working_memory=working_memory,
                feedback=final_feedback,
                current_scene=current_scene,
                long_term_memory_summary=long_term_memory_summary_before,
            )

            executor_run_result = self.executor.execute_tool_calls(
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                tool_calls=planner_tool_calls,
            )
            current_scene = deepcopy(executor_run_result.resolved_scene)
            current_scene, micro_physics_optimization_result = self._maybe_run_micro_physics_repair(
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                changed_ids=executor_run_result.execution_result.changed_ids,
            )
            if micro_physics_optimization_result is not None:
                executor_run_result.resolved_scene = deepcopy(current_scene)
                if executor_run_result.asset_selection_result is not None:
                    executor_run_result.asset_selection_result.resolved_scene = deepcopy(current_scene)
                executor_run_result.execution_result.changed_ids = _merge_changed_ids(
                    executor_run_result.execution_result.changed_ids,
                    micro_physics_optimization_result.changed_ids,
                )
            current_scene, physics_issues, physics_optimization_result = self._apply_physics_postprocess(
                design_brief=design_brief,
                working_memory=working_memory,
                scene=current_scene,
                allow_repair=False,
            )
            current_scene = self._apply_surface_postprocess(design_brief, current_scene)

            render_artifact = self.renderer.render_scene(
                current_scene,
                turn_index=working_memory.turn_index + 1,
            )
            feedback = self.feedback_agent.generate_feedback(
                design_brief=design_brief,
                working_memory=working_memory,
                last_tool_calls=planner_tool_calls,
                current_scene=current_scene,
                execution_result=executor_run_result.execution_result,
                render_artifact=render_artifact,
            )
            feedback = _finalize_feedback(
                feedback,
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                hard_requirement_verifier=self.hard_requirement_verifier,
                physics_issues=physics_issues,
            )
            current_scene, feedback, render_artifact, physics_optimization_result = self._maybe_run_final_physics_repair(
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=current_scene,
                feedback=feedback,
                render_artifact=render_artifact,
                last_tool_calls=planner_tool_calls,
                execution_result=executor_run_result.execution_result,
                turn_index=working_memory.turn_index + 1,
            )
            if physics_optimization_result is not None:
                executor_run_result.resolved_scene = deepcopy(current_scene)
                if executor_run_result.asset_selection_result is not None:
                    executor_run_result.asset_selection_result.resolved_scene = deepcopy(current_scene)
                executor_run_result.execution_result.changed_ids = _merge_changed_ids(
                    executor_run_result.execution_result.changed_ids,
                    physics_optimization_result.changed_ids,
                )
            working_memory_after = update_working_memory(
                design_brief=design_brief,
                prev_working_memory=working_memory,
                tool_calls=executor_run_result.executed_tool_calls,
                execution_result=executor_run_result.execution_result,
                current_scene=current_scene,
                feedback=feedback,
                planner_tool_calls=planner_tool_calls,
                blocked_tool_calls=executor_run_result.blocked_tool_calls,
                degradation_events=executor_run_result.degradation_events,
            )
            long_term_memory = update_long_term_memory(
                long_term_memory,
                design_brief=design_brief,
                current_scene=current_scene,
                turn_index=working_memory_after.turn_index,
                execution_result=executor_run_result.execution_result,
            )
            long_term_memory_summary_after = build_long_term_memory_summary(
                long_term_memory,
                design_brief=design_brief,
                working_memory=working_memory_after,
                enable_skill_retrieval_from_graph=self.config.enable_skill_retrieval_from_graph,
            )

            turn = ClosedLoopTurn(
                turn_index=working_memory.turn_index + 1,
                planner_tool_calls=planner_tool_calls,
                executor_run_result=executor_run_result,
                render_artifact=render_artifact,
                feedback=feedback,
                working_memory_before=working_memory_before,
                working_memory_after=working_memory_after,
                long_term_memory_summary_before=long_term_memory_summary_before,
                long_term_memory_summary_after=long_term_memory_summary_after,
            )
            turns.append(turn)

            previous_feedback = final_feedback
            working_memory = working_memory_after
            final_feedback = feedback
            final_long_term_memory_summary = long_term_memory_summary_after

            if feedback.should_terminate:
                return self._build_terminal_result(
                    user_request=user_request or design_brief.original_request,
                    design_brief=design_brief,
                    initial_scene_snapshot=initial_scene_snapshot,
                    initial_working_memory=initial_working_memory,
                    initial_feedback=initial_feedback,
                    initial_render_artifact=initial_render_artifact,
                    initial_long_term_memory_summary=initial_long_term_memory_summary,
                    current_scene=current_scene,
                    final_working_memory=working_memory,
                    final_feedback=final_feedback,
                    long_term_memory_state=long_term_memory,
                    final_long_term_memory_summary=final_long_term_memory_summary,
                    turns=turns,
                    status="completed",
                    stop_reason=feedback.terminate_reason or "feedback_should_terminate",
                    initial_asset_selection_result=initial_asset_selection_result,
                    last_tool_calls=planner_tool_calls,
                    execution_result=executor_run_result.execution_result,
                    render_artifact=render_artifact,
                    turn_index=working_memory.turn_index,
                )

            # Planner terminate is advisory only. The verifier-reconciled feedback above is
            # authoritative, so a contradictory terminate call is treated like a no-op turn.

            turn_made_progress = _feedback_made_progress(
                previous_feedback=previous_feedback,
                current_feedback=feedback,
                current_focus_requirement_id=working_memory_before.current_focus_requirement_id,
                changed_ids=executor_run_result.execution_result.changed_ids,
            )
            if turn_made_progress:
                stall_rounds = 0
                stall_rounds_had_scene_changes = False
            else:
                stall_rounds += 1
                if executor_run_result.execution_result.changed_ids:
                    stall_rounds_had_scene_changes = True

            if stall_rounds >= self.config.stall_turn_limit:
                return self._build_terminal_result(
                    user_request=user_request or design_brief.original_request,
                    design_brief=design_brief,
                    initial_scene_snapshot=initial_scene_snapshot,
                    initial_working_memory=initial_working_memory,
                    initial_feedback=initial_feedback,
                    initial_render_artifact=initial_render_artifact,
                    initial_long_term_memory_summary=initial_long_term_memory_summary,
                    current_scene=current_scene,
                    final_working_memory=working_memory,
                    final_feedback=final_feedback,
                    long_term_memory_state=long_term_memory,
                    final_long_term_memory_summary=final_long_term_memory_summary,
                    turns=turns,
                    status="stopped",
                    stop_reason=_stall_stop_reason(
                        stall_rounds_had_scene_changes=stall_rounds_had_scene_changes
                    ),
                    initial_asset_selection_result=initial_asset_selection_result,
                    last_tool_calls=planner_tool_calls,
                    execution_result=executor_run_result.execution_result,
                    render_artifact=render_artifact,
                    turn_index=working_memory.turn_index,
                )

        return self._build_terminal_result(
            user_request=user_request or design_brief.original_request,
            design_brief=design_brief,
            initial_scene_snapshot=initial_scene_snapshot,
            initial_working_memory=initial_working_memory,
            initial_feedback=initial_feedback,
            initial_render_artifact=initial_render_artifact,
            initial_long_term_memory_summary=initial_long_term_memory_summary,
            current_scene=current_scene,
            final_working_memory=working_memory,
            final_feedback=final_feedback,
            long_term_memory_state=long_term_memory,
            final_long_term_memory_summary=final_long_term_memory_summary,
            turns=turns,
            status="max_turns",
            stop_reason="max_turns_reached",
            initial_asset_selection_result=initial_asset_selection_result,
            last_tool_calls=[],
            execution_result=_build_noop_execution_result(),
            render_artifact=turns[-1].render_artifact if turns else initial_render_artifact,
            turn_index=working_memory.turn_index,
        )

    def _resolve_initial_scene(
        self,
        scene: dict[str, Any],
    ) -> tuple[dict[str, Any], AssetSelectionResult | None]:
        asset_selector = getattr(getattr(self.executor, "config", None), "asset_selector", None)
        asset_source = getattr(getattr(self.executor, "config", None), "asset_source", "3d-future")
        if asset_selector is None:
            return ensure_scene_object_uids(deepcopy(scene)), None
        return_result = asset_selector.resolve_scene_assets(
            scene=scene,
            asset_source=asset_source,
        )
        return ensure_scene_object_uids(deepcopy(return_result.resolved_scene)), return_result

    def _prepare_initial_scene(
        self,
        design_brief: DesignBrief,
        initial_scene: dict[str, Any] | None,
        user_request: str,
    ) -> dict[str, Any]:
        if initial_scene:
            return ensure_scene_object_uids(deepcopy(initial_scene))
        if self.scene_initializer is None:
            return {}
        generated_scene = self.scene_initializer.generate_initial_scene(
            user_request=user_request or design_brief.original_request,
            design_brief=design_brief,
        )
        return ensure_scene_object_uids(deepcopy(generated_scene))

    def _apply_surface_postprocess(
        self,
        design_brief: DesignBrief,
        scene: dict[str, Any],
    ) -> dict[str, Any]:
        current_scene = ensure_scene_object_uids(deepcopy(scene))
        if self.surface_agent is None:
            return current_scene
        try:
            surfaced_scene = self.surface_agent.enrich_scene(
                current_scene,
                design_brief=design_brief,
            )
        except Exception:
            return current_scene
        return ensure_scene_object_uids(deepcopy(surfaced_scene))

    def _apply_physics_postprocess(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        scene: dict[str, Any],
        allow_repair: bool = False,
        optimizer_override: PhysicsOptimizer | None = None,
    ) -> tuple[dict[str, Any], list[str], Any | None]:
        current_scene = deepcopy(scene)
        current_scene = ensure_scene_object_uids(current_scene)
        active_optimizer = optimizer_override or self.physics_optimizer
        if self.physics_evaluator is None and active_optimizer is None:
            return current_scene, [], None

        evaluation = None
        if self.physics_evaluator is not None:
            try:
                evaluation = self.physics_evaluator.evaluate_scene(current_scene)
            except Exception:
                evaluation = None

        optimization_result = None
        if allow_repair and active_optimizer is not None and (evaluation is None or evaluation.has_issues()):
            try:
                optimization_result = active_optimizer.optimize_scene(
                    design_brief=design_brief,
                    working_memory=working_memory,
                    scene=current_scene,
                    evaluation=evaluation,
                )
                current_scene = deepcopy(optimization_result.optimized_scene)
            except Exception:
                optimization_result = None

        if self.physics_evaluator is not None:
            try:
                evaluation = self.physics_evaluator.evaluate_scene(current_scene)
            except Exception:
                evaluation = None
        physics_issues = (
            list(evaluation.issues)
            if evaluation is not None
            else list(optimization_result.issues_after if optimization_result is not None else [])
        )
        return current_scene, physics_issues, optimization_result

    def _maybe_run_initial_full_physics_repair(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
    ) -> tuple[dict[str, Any], Any | None]:
        if not self.config.initial_full_physics_repair or self.physics_optimizer is None:
            return current_scene, None
        optimizer_override = _clone_physics_optimizer_with_max_steps(
            self.physics_optimizer,
            self.config.initial_full_physics_repair_max_steps,
        )
        repaired_scene, _physics_issues, optimization_result = self._apply_physics_postprocess(
            design_brief=design_brief,
            working_memory=working_memory,
            scene=current_scene,
            allow_repair=True,
            optimizer_override=optimizer_override,
        )
        if optimization_result is None:
            return current_scene, None
        return repaired_scene, optimization_result

    def _maybe_run_micro_physics_repair(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        changed_ids: list[str],
    ) -> tuple[dict[str, Any], Any | None]:
        if (
            not self.config.per_turn_micro_physics_repair
            or self.physics_optimizer is None
            or not changed_ids
        ):
            return current_scene, None

        movable_ids = _resolve_micro_repair_movable_ids(
            scene=current_scene,
            changed_ids=changed_ids,
            scope=self.config.micro_repair_scope,
        )
        if not movable_ids:
            return current_scene, None

        if self.physics_evaluator is not None:
            try:
                evaluation = self.physics_evaluator.evaluate_scene(current_scene)
            except Exception:
                evaluation = None
            if evaluation is not None and not _physics_evaluation_has_relevant_issues(
                evaluation=evaluation,
                relevant_ids=movable_ids,
            ):
                return current_scene, None

        restricted_working_memory = _restrict_working_memory_to_object_ids(
            scene=current_scene,
            working_memory=working_memory,
            movable_ids=movable_ids,
        )
        optimizer_override = _clone_physics_optimizer_with_max_steps(
            self.physics_optimizer,
            self.config.per_turn_micro_physics_repair_max_steps,
        )
        repaired_scene, _physics_issues, optimization_result = self._apply_physics_postprocess(
            design_brief=design_brief,
            working_memory=restricted_working_memory,
            scene=current_scene,
            allow_repair=True,
            optimizer_override=optimizer_override,
        )
        if optimization_result is None or not optimization_result.changed_ids:
            return current_scene, None
        return repaired_scene, optimization_result

    def _maybe_run_final_physics_repair(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        feedback: Feedback,
        render_artifact: RenderArtifact,
        last_tool_calls: list[dict[str, Any]],
        execution_result: ExecutionResult,
        turn_index: int,
    ) -> tuple[dict[str, Any], Feedback, RenderArtifact, Any | None]:
        if self.physics_optimizer is None:
            return current_scene, feedback, render_artifact, None
        if not feedback.physics_issue_messages():
            return current_scene, feedback, render_artifact, None
        if not _all_primary_requirements_satisfied(design_brief, feedback):
            return current_scene, feedback, render_artifact, None

        repaired_scene, repaired_physics_issues, optimization_result = self._apply_physics_postprocess(
            design_brief=design_brief,
            working_memory=working_memory,
            scene=current_scene,
            allow_repair=True,
        )
        repaired_scene = self._apply_surface_postprocess(design_brief, repaired_scene)
        if optimization_result is None:
            return current_scene, feedback, render_artifact, None

        repaired_render_artifact = self.renderer.render_scene(
            repaired_scene,
            turn_index=turn_index,
        )
        repaired_feedback = self.feedback_agent.generate_feedback(
            design_brief=design_brief,
            working_memory=working_memory,
            last_tool_calls=last_tool_calls,
            current_scene=repaired_scene,
            execution_result=execution_result,
            render_artifact=repaired_render_artifact,
        )
        repaired_feedback = _finalize_feedback(
            repaired_feedback,
            design_brief=design_brief,
            working_memory=working_memory,
            current_scene=repaired_scene,
            hard_requirement_verifier=self.hard_requirement_verifier,
            physics_issues=repaired_physics_issues,
        )
        return repaired_scene, repaired_feedback, repaired_render_artifact, optimization_result

    def _run_terminal_physics_cleanup(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        feedback: Feedback,
        render_artifact: RenderArtifact,
        last_tool_calls: list[dict[str, Any]],
        execution_result: ExecutionResult,
        turn_index: int,
    ) -> tuple[dict[str, Any], Feedback, RenderArtifact, str]:
        if not self.config.enforce_clean_final_physics:
            return current_scene, feedback, render_artifact, ""
        if not feedback.physics_issue_messages():
            return current_scene, feedback, render_artifact, ""
        if not _all_primary_requirements_satisfied(design_brief, feedback):
            return current_scene, feedback, render_artifact, ""
        if self.physics_optimizer is None:
            return current_scene, feedback, render_artifact, "final_physics_cleanup_unavailable"

        cleanup_scene = deepcopy(current_scene)
        cleanup_feedback = feedback
        cleanup_render_artifact = render_artifact
        last_signature: tuple[str, ...] | None = None
        stagnant_rounds = 0
        cleanup_passes = max(int(self.config.final_physics_cleanup_passes), 1)

        for _ in range(cleanup_passes):
            cleanup_scene, repaired_physics_issues, optimization_result = self._apply_physics_postprocess(
                design_brief=design_brief,
                working_memory=working_memory,
                scene=cleanup_scene,
                allow_repair=True,
            )
            cleanup_scene = self._apply_surface_postprocess(design_brief, cleanup_scene)
            if optimization_result is None:
                return (
                    cleanup_scene,
                    cleanup_feedback,
                    cleanup_render_artifact,
                    "final_physics_cleanup_unavailable",
                )

            cleanup_render_artifact = self.renderer.render_scene(
                cleanup_scene,
                turn_index=turn_index,
            )
            cleanup_feedback = self.feedback_agent.generate_feedback(
                design_brief=design_brief,
                working_memory=working_memory,
                last_tool_calls=last_tool_calls,
                current_scene=cleanup_scene,
                execution_result=execution_result,
                render_artifact=cleanup_render_artifact,
            )
            cleanup_feedback = _finalize_feedback(
                cleanup_feedback,
                design_brief=design_brief,
                working_memory=working_memory,
                current_scene=cleanup_scene,
                hard_requirement_verifier=self.hard_requirement_verifier,
                physics_issues=repaired_physics_issues,
            )
            if not cleanup_feedback.physics_issue_messages():
                return (
                    cleanup_scene,
                    cleanup_feedback,
                    cleanup_render_artifact,
                    "final_physics_cleanup_completed",
                )

            issue_signature = tuple(sorted(cleanup_feedback.physics_issue_messages()))
            if issue_signature == last_signature:
                stagnant_rounds += 1
            else:
                stagnant_rounds = 0
            last_signature = issue_signature

            if not optimization_result.changed_ids or stagnant_rounds >= 1:
                break

        return cleanup_scene, cleanup_feedback, cleanup_render_artifact, "final_physics_cleanup_unresolved"

    def _build_terminal_result(
        self,
        user_request: str,
        design_brief: DesignBrief,
        initial_scene_snapshot: dict[str, Any],
        initial_working_memory: WorkingMemory,
        initial_feedback: Feedback,
        initial_render_artifact: RenderArtifact,
        initial_long_term_memory_summary: dict[str, Any],
        current_scene: dict[str, Any],
        final_working_memory: WorkingMemory,
        final_feedback: Feedback,
        long_term_memory_state: LongTermMemoryState | None,
        final_long_term_memory_summary: dict[str, Any],
        turns: list[ClosedLoopTurn],
        status: str,
        stop_reason: str,
        initial_asset_selection_result: AssetSelectionResult | None,
        last_tool_calls: list[dict[str, Any]],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact,
        turn_index: int,
    ) -> ClosedLoopRunResult:
        final_scene = self._apply_surface_postprocess(design_brief, deepcopy(current_scene))
        cleaned_feedback = final_feedback
        final_status = status
        final_stop_reason = stop_reason
        final_render_artifact = render_artifact
        final_long_term_memory_state = long_term_memory_state

        if cleaned_feedback.physics_issue_messages() and _all_primary_requirements_satisfied(design_brief, cleaned_feedback):
            final_scene, cleaned_feedback, final_render_artifact, cleanup_reason = self._run_terminal_physics_cleanup(
                design_brief=design_brief,
                working_memory=final_working_memory,
                current_scene=final_scene,
                feedback=cleaned_feedback,
                render_artifact=render_artifact,
                last_tool_calls=last_tool_calls,
                execution_result=execution_result,
                turn_index=turn_index,
            )
            if cleanup_reason:
                final_stop_reason = cleanup_reason
            if cleaned_feedback.physics_issue_messages():
                final_status = "failed"
            else:
                final_status = "completed"

        export_scene_glb = getattr(self.renderer, "export_scene_glb", None)
        if callable(export_scene_glb):
            final_glb_path = export_scene_glb(final_scene, scene_name="final_scene")
            if final_glb_path:
                final_render_artifact = replace(final_render_artifact, glb_path=final_glb_path)

        if final_long_term_memory_state is not None and final_long_term_memory_state.enabled:
            final_long_term_memory_state = update_long_term_memory(
                final_long_term_memory_state,
                design_brief=design_brief,
                current_scene=final_scene,
                turn_index=final_working_memory.turn_index,
                execution_result=execution_result,
            )
            final_long_term_memory_summary = build_long_term_memory_summary(
                final_long_term_memory_state,
                design_brief=design_brief,
                working_memory=final_working_memory,
                enable_skill_retrieval_from_graph=self.config.enable_skill_retrieval_from_graph,
            )

        if turns:
            turns[-1] = replace(turns[-1], render_artifact=final_render_artifact)
        else:
            initial_render_artifact = final_render_artifact

        return ClosedLoopRunResult(
            user_request=user_request,
            design_brief=design_brief,
            initial_scene=deepcopy(initial_scene_snapshot),
            initial_working_memory=initial_working_memory,
            initial_feedback=initial_feedback,
            initial_render_artifact=initial_render_artifact,
            initial_long_term_memory_summary=initial_long_term_memory_summary,
            final_scene=final_scene,
            final_working_memory=final_working_memory,
            final_feedback=cleaned_feedback,
            final_long_term_memory_summary=final_long_term_memory_summary,
            turns=turns,
            status=final_status,
            stop_reason=final_stop_reason,
            initial_asset_selection_result=initial_asset_selection_result,
        )


def _finalize_feedback(
    feedback: Feedback,
    design_brief: DesignBrief,
    working_memory: WorkingMemory,
    current_scene: dict[str, Any],
    hard_requirement_verifier: HardRequirementVerifier | None,
    physics_issues: list[str],
) -> Feedback:
    if hard_requirement_verifier is not None:
        feedback = hard_requirement_verifier.reconcile_feedback(
            design_brief=design_brief,
            scene=current_scene,
            feedback=feedback,
        )
    current_focus_requirement_id = working_memory.current_focus_requirement_id
    current_focus_status = _get_requirement_status(feedback, current_focus_requirement_id)
    suggested_next_focus_requirement_id = feedback.suggested_next_focus_requirement_id
    dependency_fallback_requirement_id = _resolve_dependency_focus_requirement_id(
        design_brief=design_brief,
        feedback=feedback,
        current_focus_requirement_id=current_focus_requirement_id,
    )
    if dependency_fallback_requirement_id:
        suggested_next_focus_requirement_id = dependency_fallback_requirement_id
    if (
        current_focus_requirement_id
        and current_focus_status == "unsatisfied"
        and not _is_advisory_requirement(design_brief, current_focus_requirement_id)
        and not dependency_fallback_requirement_id
    ):
        suggested_next_focus_requirement_id = current_focus_requirement_id

    merged_issues = _compose_feedback_issues(
        feedback=feedback,
        design_brief=design_brief,
        current_focus_requirement_id=current_focus_requirement_id,
        physics_issues=physics_issues,
    )
    primary_requirements_satisfied = _all_primary_requirements_satisfied(design_brief, feedback)
    blocking_termination_issue = _select_blocking_termination_issue(
        issues=merged_issues,
        design_brief=design_brief,
        current_focus_requirement_id=current_focus_requirement_id,
    )
    should_terminate = (
        primary_requirements_satisfied
        and not blocking_termination_issue
        and not physics_issues
    )
    if primary_requirements_satisfied and not blocking_termination_issue and not physics_issues:
        suggested_next_focus_requirement_id = ""

    terminate_reason = feedback.terminate_reason
    if not should_terminate:
        if physics_issues:
            terminate_reason = "Scene still has physics issues."
        elif blocking_termination_issue:
            terminate_reason = "A blocking primary requirement issue is still active."
        elif not primary_requirements_satisfied:
            terminate_reason = "A primary requirement is still unsatisfied."
    else:
        if _has_unsatisfied_advisory_requirements(design_brief, feedback):
            terminate_reason = "All primary requirements are satisfied. Remaining style gaps are advisory."
        else:
            terminate_reason = "All primary requirements are satisfied."
    return Feedback(
        requirement_status=list(feedback.requirement_status),
        issues=merged_issues,
        suggested_next_focus_requirement_id=suggested_next_focus_requirement_id,
        should_terminate=should_terminate,
        terminate_reason=terminate_reason,
    )


def _compose_feedback_issues(
    feedback: Feedback,
    design_brief: DesignBrief,
    current_focus_requirement_id: str,
    physics_issues: list[str],
) -> list[FeedbackIssue]:
    merged_issues = [
        _normalize_feedback_issue_for_termination(issue, design_brief)
        for issue in feedback.issues
        if not issue.requirement_id or _get_requirement_status(feedback, issue.requirement_id) != "satisfied"
    ]
    if (
        current_focus_requirement_id
        and _get_requirement_status(feedback, current_focus_requirement_id) == "unsatisfied"
        and not _is_advisory_requirement(design_brief, current_focus_requirement_id)
    ):
        requirement_reason = _get_requirement_reason(feedback, current_focus_requirement_id)
        if requirement_reason and not any(
            issue.requirement_id == current_focus_requirement_id and issue.message == requirement_reason
            for issue in merged_issues
        ):
            merged_issues.insert(
                0,
                FeedbackIssue(
                    id=f"issue_{current_focus_requirement_id}",
                    source="feedback_model",
                    category="requirement_status",
                    severity="high",
                    requirement_id=current_focus_requirement_id,
                    is_blocking=True,
                    message=requirement_reason,
                    failure_mode=_get_requirement_failure_mode(feedback, current_focus_requirement_id),
                ),
            )
    for issue in physics_issues:
        if issue and not any(existing.message == issue and existing.source == "physics" for existing in merged_issues):
            merged_issues.append(_physics_issue_to_issue(issue, len(merged_issues) + 1))
    merged_issues.sort(key=lambda item: _issue_sort_key(item, current_focus_requirement_id))
    return _dedupe_feedback_issue_list(merged_issues)


def _select_blocking_termination_issue(
    issues: list[FeedbackIssue],
    design_brief: DesignBrief,
    current_focus_requirement_id: str,
) -> str:
    if not issues:
        return ""
    for issue in issues:
        if (
            issue.is_blocking
            and issue.requirement_id
            and issue.requirement_id == current_focus_requirement_id
            and not _is_advisory_requirement(design_brief, issue.requirement_id)
        ):
            return issue.message
    for issue in issues:
        if (
            issue.is_blocking
            and issue.source != "physics"
            and not _is_advisory_requirement(design_brief, issue.requirement_id)
        ):
            return issue.message
    return ""


def _issue_sort_key(issue: FeedbackIssue, current_focus_requirement_id: str) -> tuple[int, int, int, str]:
    focus_rank = 0 if issue.requirement_id and issue.requirement_id == current_focus_requirement_id else 1
    blocking_rank = 0 if issue.is_blocking else 1
    severity_rank = {"high": 0, "medium": 1, "low": 2}.get(issue.severity, 1)
    return (focus_rank, blocking_rank, severity_rank, issue.id or issue.message)


def _physics_issue_to_issue(message: str, index: int) -> FeedbackIssue:
    normalized = str(message or "").strip()
    category = "physics"
    severity = "high"
    if "[Minor]" in normalized:
        category = "collision"
        severity = "medium"
    elif "overlaps" in normalized:
        category = "collision"
    elif "wall boundary" in normalized or "outside the room bounds" in normalized:
        category = "oob"
    elif "height bounds" in normalized:
        category = "height_oob"
    return FeedbackIssue(
        id=f"issue_physics_{index}",
        source="physics",
        category=category,
        severity=severity,
        is_blocking=True,
        message=normalized,
    )


def _dedupe_feedback_issue_list(issues: list[FeedbackIssue]) -> list[FeedbackIssue]:
    deduped: list[FeedbackIssue] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for issue in issues:
        key = (issue.source, issue.requirement_id, issue.message)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(issue)
    return deduped


def _bind_edit_requirements_to_reference_scene(
    design_brief: DesignBrief,
    reference_scene: dict[str, Any],
) -> None:
    reference_objects = collect_scene_object_views(reference_scene)
    if not reference_objects:
        return
    for requirement in design_brief.requirements:
        if requirement.type != "edit":
            continue
        edit_constraint = getattr(requirement, "edit_constraint", None)
        if edit_constraint is None:
            continue
        target = getattr(edit_constraint, "target", None)
        if target is None:
            continue
        matched_object = _resolve_reference_edit_target_object(reference_objects, target)
        if matched_object is not None:
            target.uid = matched_object.uid
        params = dict(getattr(edit_constraint, "params", {}) or {})
        operation = str(getattr(edit_constraint, "operation", "") or "").strip().lower()
        if operation == "scale" and matched_object is not None:
            params["baseline_size"] = [
                round(matched_object.size_x, 6),
                round(matched_object.size_y, 6),
                round(matched_object.size_z, 6),
            ]
        if operation == "rotate" and matched_object is not None:
            params["baseline_yaw"] = round(matched_object.yaw, 6)
        if operation == "replace":
            new_description = str(params.get("new_description") or "").strip()
            if new_description:
                params["baseline_new_match_count"] = len(match_objects(new_description, reference_objects))
            if matched_object is not None:
                params["baseline_target_description"] = matched_object.desc
                params["baseline_target_semantic_type"] = matched_object.semantic_type
                params["baseline_target_canonical_type"] = matched_object.canonical_type
                params["baseline_target_size"] = [
                    round(matched_object.size_x, 6),
                    round(matched_object.size_y, 6),
                    round(matched_object.size_z, 6),
                ]
                raw_reference_target = _find_reference_scene_object_by_uid(reference_scene, matched_object.uid)
                if raw_reference_target is not None:
                    baseline_jid = str(raw_reference_target.get("jid") or "").strip()
                    if baseline_jid:
                        params["baseline_target_jid"] = baseline_jid
        reference_object = _resolve_reference_edit_reference_object(reference_objects, params)
        if reference_object is not None:
            params["reference_uid"] = reference_object.uid
        edit_constraint.params = params


def _find_reference_scene_object_by_uid(reference_scene: dict[str, Any], uid: str) -> dict[str, Any] | None:
    normalized_uid = str(uid or "").strip()
    if not normalized_uid:
        return None
    for obj in iter_scene_objects(reference_scene):
        object_uid = str(obj.get("uid") or obj.get("id") or "").strip()
        if object_uid == normalized_uid:
            return obj
    return None


def _resolve_reference_edit_target_object(
    reference_objects: list[Any],
    target: Any,
) -> Any | None:
    target_uid = str(getattr(target, "uid", "") or "").strip()
    if target_uid:
        for item in reference_objects:
            if item.uid == target_uid:
                return item

    candidate_matches = _merge_spatial_matches(
        [
            match_objects(str(getattr(target, "description", "") or "").strip(), reference_objects),
            match_objects(str(getattr(target, "semantic_type", "") or "").strip().replace("_", " "), reference_objects),
            match_objects(str(getattr(target, "canonical_type", "") or "").strip().replace("_", " "), reference_objects),
        ]
    )
    role = str(getattr(target, "role", "") or "").strip().lower()
    if role:
        candidate_matches = _filter_reference_role_matches(candidate_matches, reference_objects, role)
    return candidate_matches[0] if candidate_matches else None


def _merge_spatial_matches(match_lists: list[list[Any]]) -> list[Any]:
    merged: list[Any] = []
    seen_ids: set[str] = set()
    for items in match_lists:
        for item in items:
            item_uid = str(getattr(item, "uid", "") or "").strip()
            if not item_uid or item_uid in seen_ids:
                continue
            merged.append(item)
            seen_ids.add(item_uid)
    return merged


def _filter_reference_role_matches(
    matches: list[Any],
    reference_objects: list[Any],
    role: str,
) -> list[Any]:
    if role == "bed_anchor":
        return matches or match_objects("bed", reference_objects)
    if role not in {"left_nightstand", "right_nightstand"}:
        return matches
    if not matches:
        matches = match_objects("nightstand", reference_objects)
    if not matches:
        return []
    bed_matches = match_objects("bed", reference_objects)
    if not bed_matches:
        return matches
    ranked: list[tuple[float, Any]] = []
    for candidate in matches:
        best_distance = None
        for bed in bed_matches:
            delta_x = candidate.center_x - bed.center_x
            if role == "left_nightstand" and delta_x >= -0.05:
                continue
            if role == "right_nightstand" and delta_x <= 0.05:
                continue
            distance = abs(delta_x) + abs(candidate.center_z - bed.center_z)
            if best_distance is None or distance < best_distance:
                best_distance = distance
        if best_distance is not None:
            ranked.append((best_distance, candidate))
    ranked.sort(key=lambda pair: (pair[0], getattr(pair[1], "uid", "")))
    return [item for _distance, item in ranked] or matches


def _resolve_reference_edit_reference_object(
    reference_objects: list[Any],
    params: dict[str, Any],
) -> Any | None:
    reference_uid = str(params.get("reference_uid") or "").strip()
    if reference_uid:
        for item in reference_objects:
            if item.uid == reference_uid:
                return item
    reference_description = str(params.get("reference_description") or "").strip()
    reference_semantic_type = str(params.get("reference_semantic_type") or "").strip().replace("_", " ")
    reference_canonical_type = str(params.get("reference_canonical_type") or "").strip().replace("_", " ")
    role = str(params.get("reference_role") or "").strip().lower()
    matches = _merge_spatial_matches(
        [
            match_objects(reference_description, reference_objects),
            match_objects(reference_semantic_type, reference_objects),
            match_objects(reference_canonical_type, reference_objects),
        ]
    )
    if role:
        matches = _filter_reference_role_matches(matches, reference_objects, role)
    return matches[0] if matches else None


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


def _resolve_dependency_focus_requirement_id(
    *,
    design_brief: DesignBrief,
    feedback: Feedback,
    current_focus_requirement_id: str,
) -> str:
    if not current_focus_requirement_id:
        return ""
    failure_mode = _get_requirement_failure_mode(feedback, current_focus_requirement_id)
    if failure_mode not in {"missing_subject", "missing_object"}:
        return ""
    requirements_by_id = {requirement.id: requirement for requirement in design_brief.requirements}
    current_requirement = requirements_by_id.get(current_focus_requirement_id)
    if current_requirement is None:
        return ""
    verifier_constraint = getattr(current_requirement, "verifier_constraint", None)
    if verifier_constraint is None:
        return ""
    target_role = ""
    if failure_mode == "missing_subject":
        target_role = str(getattr(getattr(verifier_constraint, "subject", None), "role", "") or "").strip()
    else:
        target_role = str(getattr(getattr(verifier_constraint, "object", None), "role", "") or "").strip()
    dependency_ids = list(getattr(current_requirement, "depends_on_requirement_ids", []) or [])
    prioritized_ids: list[str] = []
    for dependency_id in dependency_ids:
        dependency_requirement = requirements_by_id.get(dependency_id)
        if dependency_requirement is None:
            continue
        dependency_constraint = getattr(dependency_requirement, "verifier_constraint", None)
        dependency_subject = getattr(dependency_constraint, "subject", None)
        dependency_role = str(getattr(dependency_subject, "role", "") or "").strip()
        if target_role and dependency_role == target_role:
            prioritized_ids.append(dependency_id)
    prioritized_ids.extend(dependency_ids)
    for dependency_id in prioritized_ids:
        if _get_requirement_status(feedback, dependency_id) != "satisfied":
            return dependency_id
    return ""


def _get_requirement_reason(feedback: Feedback, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for item in feedback.requirement_status:
        if item.id == requirement_id:
            return item.reason
    return ""


def _get_requirement_type(design_brief: DesignBrief, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for requirement in design_brief.requirements:
        if requirement.id == requirement_id:
            return requirement.type
    return ""


def _is_advisory_requirement(design_brief: DesignBrief, requirement_id: str) -> bool:
    return _get_requirement_type(design_brief, requirement_id) == "style"


def _has_unsatisfied_advisory_requirements(
    design_brief: DesignBrief,
    feedback: Feedback,
) -> bool:
    status_by_id = {item.id: item.status for item in feedback.requirement_status}
    return any(
        requirement.type == "style" and status_by_id.get(requirement.id) != "satisfied"
        for requirement in design_brief.requirements
    )


def _normalize_feedback_issue_for_termination(
    issue: FeedbackIssue,
    design_brief: DesignBrief,
) -> FeedbackIssue:
    if issue.category == "style" or _is_advisory_requirement(design_brief, issue.requirement_id):
        return FeedbackIssue(
            id=issue.id,
            source=issue.source,
            category=issue.category,
            severity=issue.severity,
            requirement_id=issue.requirement_id,
            is_blocking=False,
            subject_ids=list(issue.subject_ids),
            object_ids=list(issue.object_ids),
            message=issue.message,
            failed_checks=list(issue.failed_checks),
            metrics=dict(issue.metrics),
            repair_hint=issue.repair_hint,
        )
    return issue


def _all_primary_requirements_satisfied(
    design_brief: DesignBrief,
    feedback: Feedback,
) -> bool:
    primary_requirement_ids = [
        requirement.id
        for requirement in design_brief.requirements
        if requirement.type in {"hard", "edit"}
    ]
    if not primary_requirement_ids:
        return True
    status_by_id = {item.id: item.status for item in feedback.requirement_status}
    return all(status_by_id.get(requirement_id) == "satisfied" for requirement_id in primary_requirement_ids)


def _merge_changed_ids(existing_ids: list[str], extra_ids: list[str]) -> list[str]:
    return _dedupe_preserve_order([*existing_ids, *extra_ids])


def _clone_physics_optimizer_with_max_steps(
    physics_optimizer: PhysicsOptimizer | None,
    max_steps: int,
) -> PhysicsOptimizer | None:
    if physics_optimizer is None:
        return None
    optimizer_config = getattr(physics_optimizer, "config", None)
    if optimizer_config is None or not hasattr(optimizer_config, "max_steps"):
        return physics_optimizer
    try:
        overridden_config = replace(optimizer_config, max_steps=max(int(max_steps), 1))
        return type(physics_optimizer)(overridden_config)
    except Exception:
        return physics_optimizer


def _scene_object_ids(scene: dict[str, Any]) -> list[str]:
    object_ids: list[str] = []
    for index, obj in enumerate(scene.get("objects", [])):
        object_id = str(obj.get("uid") or "").strip() or f"object_{index}"
        object_ids.append(object_id)
    return object_ids


def _get_support_uid_from_scene_object(obj: dict[str, Any]) -> str:
    placement = obj.get("placement")
    if not isinstance(placement, dict):
        return ""
    if str(placement.get("mode") or "").strip().lower() != "on_top_surface":
        return ""
    return str(placement.get("support_uid") or "").strip()


def _collect_supported_descendant_ids(scene: dict[str, Any], root_ids: set[str]) -> list[str]:
    objects = list(scene.get("objects", []))
    object_ids = _scene_object_ids(scene)
    queue = [object_id for object_id in object_ids if object_id in root_ids]
    seen = set(queue)

    while queue:
        support_id = queue.pop(0)
        for obj, object_id in zip(objects, object_ids):
            if object_id in seen:
                continue
            if _get_support_uid_from_scene_object(obj) != support_id:
                continue
            seen.add(object_id)
            queue.append(object_id)
    return _dedupe_preserve_order(list(seen))


def _resolve_micro_repair_movable_ids(
    *,
    scene: dict[str, Any],
    changed_ids: list[str],
    scope: str,
) -> list[str]:
    normalized_scope = str(scope or "").strip().lower()
    scene_ids = _scene_object_ids(scene)
    if normalized_scope != "changed_ids_only":
        return scene_ids
    root_ids = {object_id for object_id in changed_ids if object_id in scene_ids}
    if not root_ids:
        return []
    return _collect_supported_descendant_ids(scene, root_ids)


def _restrict_working_memory_to_object_ids(
    *,
    scene: dict[str, Any],
    working_memory: WorkingMemory,
    movable_ids: list[str],
) -> WorkingMemory:
    restricted = deepcopy(working_memory)
    movable_id_set = set(movable_ids)
    blocked_ids = [
        object_id
        for object_id in _scene_object_ids(scene)
        if object_id not in movable_id_set
    ]
    restricted.transform_protected_ids = _dedupe_preserve_order(
        [*restricted.transform_protected_ids, *blocked_ids]
    )
    return restricted


def _physics_evaluation_has_relevant_issues(
    *,
    evaluation: Any,
    relevant_ids: list[str],
) -> bool:
    relevant_id_set = set(relevant_ids)
    for collision in getattr(evaluation, "collision_pairs", []):
        if (
            getattr(collision, "obj_a_id", "") in relevant_id_set
            or getattr(collision, "obj_b_id", "") in relevant_id_set
        ) and getattr(collision, "should_repair", True):
            return True
    for oob_object in getattr(evaluation, "oob_objects", []):
        if getattr(oob_object, "obj_id", "") in relevant_id_set:
            return True
    return False


def _stall_stop_reason(*, stall_rounds_had_scene_changes: bool) -> str:
    if stall_rounds_had_scene_changes:
        return "stalled_with_ineffective_scene_changes"
    return "stalled_without_scene_changes"


def _feedback_made_progress(
    *,
    previous_feedback: Feedback,
    current_feedback: Feedback,
    current_focus_requirement_id: str,
    changed_ids: list[str],
) -> bool:
    if not changed_ids:
        return False

    if _count_unsatisfied_requirements(current_feedback) < _count_unsatisfied_requirements(previous_feedback):
        return True
    if _count_blocking_issues(current_feedback) < _count_blocking_issues(previous_feedback):
        return True

    if current_focus_requirement_id:
        previous_focus_status = _get_feedback_requirement_status(previous_feedback, current_focus_requirement_id)
        current_focus_status = _get_feedback_requirement_status(current_feedback, current_focus_requirement_id)
        if previous_focus_status == "unsatisfied" and current_focus_status == "satisfied":
            return True
        if _focus_requirement_reason_improved(
            previous_feedback=previous_feedback,
            current_feedback=current_feedback,
            requirement_id=current_focus_requirement_id,
        ):
            return True
        if _focus_requirement_metrics_improved(
            previous_feedback=previous_feedback,
            current_feedback=current_feedback,
            requirement_id=current_focus_requirement_id,
        ):
            return True

    return False


def _count_unsatisfied_requirements(feedback: Feedback) -> int:
    return sum(
        1
        for requirement_status in feedback.requirement_status
        if requirement_status.status != "satisfied"
    )


def _count_blocking_issues(feedback: Feedback) -> int:
    return sum(1 for issue in feedback.issues if issue.is_blocking)


def _get_feedback_requirement_status(feedback: Feedback, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for requirement_status in feedback.requirement_status:
        if requirement_status.id == requirement_id:
            return requirement_status.status
    return ""


def _get_feedback_requirement_reason(feedback: Feedback, requirement_id: str) -> str:
    if not requirement_id:
        return ""
    for requirement_status in feedback.requirement_status:
        if requirement_status.id == requirement_id:
            return requirement_status.reason
    return ""


def _focus_requirement_reason_improved(
    *,
    previous_feedback: Feedback,
    current_feedback: Feedback,
    requirement_id: str,
) -> bool:
    previous_reason = _get_feedback_requirement_reason(previous_feedback, requirement_id).strip().lower()
    current_reason = _get_feedback_requirement_reason(current_feedback, requirement_id).strip().lower()
    if not previous_reason or not current_reason or previous_reason == current_reason:
        return False
    if _reason_indicates_missing_object(previous_reason) and not _reason_indicates_missing_object(current_reason):
        return True
    if _reason_indicates_count_zero(previous_reason) and not _reason_indicates_count_zero(current_reason):
        return True
    return False


def _reason_indicates_missing_object(reason: str) -> bool:
    normalized = str(reason or "").strip().lower()
    return "no object matches" in normalized or "missing object matching" in normalized


def _reason_indicates_count_zero(reason: str) -> bool:
    normalized = str(reason or "").strip().lower()
    return bool(re.search(r"found\s+0\b", normalized))


def _focus_requirement_metrics_improved(
    *,
    previous_feedback: Feedback,
    current_feedback: Feedback,
    requirement_id: str,
) -> bool:
    previous_issue = _select_requirement_issue(previous_feedback, requirement_id)
    current_issue = _select_requirement_issue(current_feedback, requirement_id)
    if previous_issue is None or current_issue is None:
        return False
    if len(current_issue.failed_checks) < len(previous_issue.failed_checks):
        return True
    previous_metrics = _coerce_numeric_metrics(previous_issue.metrics)
    current_metrics = _coerce_numeric_metrics(current_issue.metrics)
    if not previous_metrics or not current_metrics:
        return False
    for key in sorted(set(previous_metrics) & set(current_metrics)):
        direction = _metric_progress_direction(key)
        if direction == 0:
            continue
        previous_value = previous_metrics[key]
        current_value = current_metrics[key]
        if direction > 0 and current_value > previous_value + 1e-6:
            return True
        if direction < 0 and current_value < previous_value - 1e-6:
            return True
    return False


def _select_requirement_issue(feedback: Feedback, requirement_id: str) -> FeedbackIssue | None:
    if not requirement_id:
        return None
    matching_issues = [issue for issue in feedback.issues if issue.requirement_id == requirement_id]
    if not matching_issues:
        return None
    matching_issues.sort(
        key=lambda issue: (
            0 if issue.source == "requirement_verifier" else 1,
            0 if issue.is_blocking else 1,
            -len(issue.metrics),
            issue.id or issue.message,
        )
    )
    return matching_issues[0]


def _coerce_numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    numeric_metrics: dict[str, float] = {}
    for key, value in metrics.items():
        coerced_value = _coerce_float(value)
        if coerced_value is None:
            continue
        numeric_metrics[str(key)] = coerced_value
    return numeric_metrics


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    matched = re.search(r"-?\d+(?:\.\d+)?", value)
    if not matched:
        return None
    try:
        return float(matched.group(0))
    except ValueError:
        return None


def _metric_progress_direction(key: str) -> int:
    normalized = str(key or "").strip().lower()
    if not normalized or "threshold" in normalized:
        return 0
    if "overlap_ratio" in normalized:
        return 1
    if any(token in normalized for token in ("coverage", "visibility", "support_ratio", "matched_count")):
        return 1
    if any(token in normalized for token in ("gap", "distance", "delta", "error", "oob", "unsupported", "depth")):
        return -1
    return 0


def _dedupe_preserve_order(values: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _build_noop_execution_result() -> ExecutionResult:
    return ExecutionResult(
        success=True,
        changed_ids=[],
        failed_reasons=[],
    )


def _build_empty_render_artifact() -> RenderArtifact:
    return RenderArtifact(
        render_ok=False,
        merged_image_path="",
        output_dir="",
        top_image_path="",
        diag_image_path="",
        glb_path="",
        is_placeholder=True,
        error_message="",
    )
