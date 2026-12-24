"""Core module skeleton for the VIGA API scene authoring agent."""

from .asset_selector import APIAssetSelector, AssetSelectorConfig
from .brief_parser import APIDesignBriefParser, BriefParserConfig
from .closed_loop import APIClosedLoopAgent, ClosedLoopConfig, ClosedLoopRunResult, ClosedLoopTurn
from .feedback_agent import APIFeedbackAgent, FeedbackAgentConfig
from .hard_requirement_verifier import (
    APIRuleBasedHardRequirementVerifier,
    HardRequirementVerificationResult,
    HardRequirementVerifierConfig,
)
from .interfaces import (
    AssetSelector,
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
from .memory_updater import bootstrap_working_memory, initialize_working_memory, update_working_memory
from .planner import APIPlanner, PlannerConfig
from .renderer import APIRenderer, RendererConfig
from .scene_initializer import APISceneInitializer, SceneInitializerConfig, build_scene_initializer_config
from .surface_agent import APISurfaceAgent, SurfaceAgentConfig, ensure_room_surfaces
from .schemas import (
    AssetSelectionResult,
    AssetSource,
    BlockedToolCall,
    DesignBrief,
    EditConstraint,
    EditTarget,
    ExecutorRunResult,
    ExecutionResult,
    Feedback,
    FeedbackIssue,
    PhysicsCollision,
    PhysicsEvaluation,
    PhysicsOptimizationResult,
    PhysicsOutOfBounds,
    RecentAction,
    RenderArtifact,
    Requirement,
    RequirementStatus,
    SceneSummary,
    ToolDegradation,
    UnresolvedAsset,
    VerifierConstraint,
    VerifierObjectRef,
    WorkingMemory,
)

_EXECUTOR_EXPORTS: list[str] = []
try:
    from .executor import APIExecutor, ExecutorConfig

    _EXECUTOR_EXPORTS = [
        "APIExecutor",
        "ExecutorConfig",
    ]
except ModuleNotFoundError:
    pass

_PHYSICS_EXPORTS: list[str] = []
try:
    from .physics import (
        APIPhysicsEvaluator,
        PhysicsEvaluatorConfig,
        PhysicsOptimizerConfig,
        RuleBasedPhysicsOptimizer,
    )

    _PHYSICS_EXPORTS = [
        "APIPhysicsEvaluator",
        "PhysicsEvaluatorConfig",
        "PhysicsOptimizerConfig",
        "RuleBasedPhysicsOptimizer",
    ]
except ModuleNotFoundError:
    pass

__all__ = [
    "APIAssetSelector",
    "APIClosedLoopAgent",
    "APIDesignBriefParser",
    "APIFeedbackAgent",
    "APIPlanner",
    "APIRenderer",
    "APISceneInitializer",
    "APISurfaceAgent",
    "AssetSelectionResult",
    "AssetSelector",
    "AssetSelectorConfig",
    "AssetSource",
    "BlockedToolCall",
    "BriefParser",
    "BriefParserConfig",
    "ClosedLoopConfig",
    "ClosedLoopRunResult",
    "ClosedLoopTurn",
    "DesignBrief",
    "EditConstraint",
    "EditTarget",
    "Executor",
    "ExecutorRunResult",
    "ExecutionResult",
    "Feedback",
    "FeedbackIssue",
    "FeedbackAgent",
    "FeedbackAgentConfig",
    "HardRequirementVerificationResult",
    "HardRequirementVerifier",
    "HardRequirementVerifierConfig",
    "PhysicsCollision",
    "PhysicsEvaluation",
    "PhysicsEvaluator",
    "PhysicsOptimizationResult",
    "PhysicsOptimizer",
    "PhysicsOutOfBounds",
    "Planner",
    "PlannerConfig",
    "RecentAction",
    "RenderArtifact",
    "Renderer",
    "RendererConfig",
    "SceneInitializer",
    "SceneInitializerConfig",
    "SurfaceAgent",
    "SurfaceAgentConfig",
    "APIRuleBasedHardRequirementVerifier",
    "build_scene_initializer_config",
    "ensure_room_surfaces",
    "Requirement",
    "RequirementStatus",
    "SceneSummary",
    "ToolDegradation",
    "UnresolvedAsset",
    "VerifierConstraint",
    "VerifierObjectRef",
    "WorkingMemory",
    "bootstrap_working_memory",
    "initialize_working_memory",
    "update_working_memory",
] + _EXECUTOR_EXPORTS + _PHYSICS_EXPORTS

# Default public design brief parser backed by OpenAI-compatible APIs.
DefaultDesignBriefParser = APIDesignBriefParser
