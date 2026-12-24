from __future__ import annotations

from typing import Any, Protocol

from .schemas import (
    AssetSelectionResult,
    DesignBrief,
    ExecutorRunResult,
    ExecutionResult,
    Feedback,
    PhysicsEvaluation,
    PhysicsOptimizationResult,
    RenderArtifact,
    WorkingMemory,
)


class BriefParser(Protocol):
    def parse_design_brief(self, user_request: str) -> DesignBrief:
        """Parse a user request into a stable design brief."""


class SceneInitializer(Protocol):
    def generate_initial_scene(
        self,
        user_request: str,
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        """Generate a complete initial scene before the editing loop starts."""


class SurfaceAgent(Protocol):
    def enrich_scene(
        self,
        scene: dict[str, Any],
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        """Attach explicit floor and wall surface metadata to the scene."""


class Planner(Protocol):
    def plan_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        feedback: Feedback,
        current_scene: dict[str, Any],
        long_term_memory_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate tool_calls for the next iteration."""


class AssetSelector(Protocol):
    def resolve_scene_assets(
        self,
        scene: dict[str, Any],
        asset_source: str | None = None,
    ) -> AssetSelectionResult:
        """Resolve concrete asset ids for semantic objects that still lack assets."""


class Executor(Protocol):
    def execute_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        tool_calls: list[dict[str, Any]],
    ) -> ExecutorRunResult:
        """Execute validated tool_calls, apply guards, and optionally resolve assets."""


class Renderer(Protocol):
    def render_scene(
        self,
        scene: dict[str, Any],
        turn_index: int,
    ) -> RenderArtifact:
        """Render the current scene into images for the feedback stage."""


class FeedbackAgent(Protocol):
    def generate_feedback(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        last_tool_calls: list[dict[str, Any]],
        current_scene: dict[str, Any],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact | dict[str, Any] | None,
    ) -> Feedback:
        """Evaluate the latest scene and return structured feedback."""


class HardRequirementVerifier(Protocol):
    def reconcile_feedback(
        self,
        design_brief: DesignBrief,
        scene: dict[str, Any],
        feedback: Feedback,
    ) -> Feedback:
        """Reconcile hard requirement status with deterministic verifier results."""


class PhysicsEvaluator(Protocol):
    def evaluate_scene(self, scene: dict[str, Any]) -> PhysicsEvaluation:
        """Evaluate physics issues such as collisions and out-of-bounds placements."""


class PhysicsOptimizer(Protocol):
    def optimize_scene(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        scene: dict[str, Any],
        evaluation: PhysicsEvaluation | None = None,
    ) -> PhysicsOptimizationResult:
        """Resolve or reduce scene physics issues before rendering and feedback."""
