from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from VIGA_agent.debug_artifacts import write_closed_loop_debug_bundle
from VIGA_agent import (
    APIAssetSelector,
    APIClosedLoopAgent,
    APIDesignBriefParser,
    APIFeedbackAgent,
    APIPlanner,
    APIRenderer,
    APISceneInitializer,
    AssetSelectorConfig,
    BriefParserConfig,
    ClosedLoopConfig,
    DesignBrief,
    ExecutionResult,
    Feedback,
    FeedbackAgentConfig,
    PlannerConfig,
    RecentAction,
    RenderArtifact,
    RendererConfig,
    Requirement,
    RequirementStatus,
    SceneSummary,
    WorkingMemory,
    build_scene_initializer_config,
)
try:
    from VIGA_agent import APIExecutor, ExecutorConfig
except ImportError:
    APIExecutor = None
    ExecutorConfig = None
try:
    from VIGA_agent import (
        APIPhysicsEvaluator,
        PhysicsEvaluatorConfig,
        PhysicsOptimizerConfig,
        RuleBasedPhysicsOptimizer,
    )
except ImportError:
    APIPhysicsEvaluator = None
    PhysicsEvaluatorConfig = None
    PhysicsOptimizerConfig = None
    RuleBasedPhysicsOptimizer = None
from utils.path_config import PathConfig


TEST_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "viga_closed_loop"


def build_case_livingroom_keep_sofa_add_coffee_table_no_tv() -> tuple[str, dict[str, Any]]:
    prompt = "Create a warm modern living room with one sofa and one coffee table. Do not add a TV, and keep the sofa fixed."
    scene = {
        "room_type": "livingroom",
        "room_envelope": _room_bounds(3.2, 2.8),
        "objects": [
            {
                "uid": "sofa_1",
                "desc": "modern 3-seat sofa",
                "size": [2.2, 0.9, 0.95],
                "pos": [0.0, 0.0, -0.75],
                "rot": [0.0, 0.0, 0.0, 1.0],
            }
        ],
    }
    return prompt, scene


def build_case_bedroom_keep_bed_add_nightstand_no_tv() -> tuple[str, dict[str, Any]]:
    prompt = "Design a warm bedroom with one double bed and one nightstand. Do not add a TV, and keep the bed fixed."
    scene = {
        "room_type": "bedroom",
        "room_envelope": _room_bounds(2.8, 2.5),
        "objects": [
            {
                "uid": "bed_1",
                "desc": "double bed",
                "size": [2.0, 0.6, 1.6],
                "pos": [0.0, 0.0, -0.7],
                "rot": [0.0, 0.0, 0.0, 1.0],
            }
        ],
    }
    return prompt, scene


def build_case_dining_keep_table_add_sideboard_no_sofa() -> tuple[str, dict[str, Any]]:
    prompt = "Create a dining room with one round dining table and one sideboard. Do not add a sofa, and keep the dining table fixed."
    scene = {
        "room_type": "diningroom",
        "room_envelope": _room_bounds(3.0, 2.7),
        "objects": [
            {
                "uid": "table_1",
                "desc": "round dining table",
                "size": [1.25, 0.76, 1.25],
                "pos": [0.0, 0.0, 0.0],
                "rot": [0.0, 0.0, 0.0, 1.0],
            }
        ],
    }
    return prompt, scene

class LLMDebugRecorder:
    def __init__(self, output_root: Path):
        self.output_root = output_root / "debug" / "llm_calls"
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.total_call_index = 0
        self.stage_counts: dict[str, int] = {}

    def record_success(
        self,
        messages: list[dict[str, Any]],
        response_text: str,
        config: Any,
        request_meta: dict[str, Any],
    ) -> None:
        self._write_record(
            messages=messages,
            config=config,
            request_meta=request_meta,
            response_text=response_text,
            error_text="",
        )

    def record_error(
        self,
        messages: list[dict[str, Any]],
        config: Any,
        request_meta: dict[str, Any],
        error_text: str,
    ) -> None:
        self._write_record(
            messages=messages,
            config=config,
            request_meta=request_meta,
            response_text="",
            error_text=error_text,
        )

    def _write_record(
        self,
        messages: list[dict[str, Any]],
        config: Any,
        request_meta: dict[str, Any],
        response_text: str,
        error_text: str,
    ) -> None:
        stage_name = _infer_stage_name(config)
        self.total_call_index += 1
        stage_index = self.stage_counts.get(stage_name, 0) + 1
        self.stage_counts[stage_name] = stage_index
        record = {
            "stage": stage_name,
            "call_index": self.total_call_index,
            "stage_call_index": stage_index,
            "config_type": type(config).__name__,
            "request_meta": request_meta,
            "messages": _sanitize_for_debug(messages),
            "response_text": response_text,
            "error_text": error_text,
        }
        record_path = self.output_root / f"{self.total_call_index:03d}_{stage_name}_{stage_index:02d}.json"
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def _infer_stage_name(config: Any) -> str:
    mapping = {
        "BriefParserConfig": "brief_parser",
        "PlannerConfig": "planner",
        "FeedbackAgentConfig": "feedback",
        "SceneInitializerConfig": "scene_initializer",
    }
    return mapping.get(type(config).__name__, type(config).__name__.lower())


def _sanitize_for_debug(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            if key == "url" and isinstance(item, str) and item.startswith("data:image/"):
                sanitized[key] = f"<omitted_image_data_url length={len(item)}>"
                continue
            sanitized[key] = _sanitize_for_debug(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_debug(item) for item in value]
    if isinstance(value, str) and value.startswith("data:image/"):
        return f"<omitted_image_data_url length={len(value)}>"
    return value


def build_openai_completion_fn(
    base_url: str,
    api_key: str,
    model: str,
    request_timeout: int,
    request_retries: int,
    feedback_request_retries: int,
    retry_backoff_sec: float,
    debug_recorder: LLMDebugRecorder | None = None,
):
    def completion_fn(messages: list[dict[str, Any]], config: Any) -> str:
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": getattr(config, "temperature", 0),
        }
        max_tokens = getattr(config, "max_completion_tokens", None)
        if isinstance(max_tokens, int) and max_tokens > 0:
            payload["max_tokens"] = max_tokens
        request_meta = {
            "url": url,
            "model": model,
            "temperature": payload["temperature"],
            "max_tokens": payload.get("max_tokens"),
            "timeout_sec": request_timeout,
        }
        stage_name = _infer_stage_name(config)
        allowed_retries = feedback_request_retries if stage_name == "feedback" else request_retries
        last_exc: Exception | None = None
        for attempt in range(allowed_retries + 1):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=request_timeout,
                )
                response.raise_for_status()
                data = response.json()
                response_text = _extract_message_content(data["choices"][0]["message"].get("content"))
                if debug_recorder is not None:
                    debug_recorder.record_success(
                        messages=messages,
                        response_text=response_text,
                        config=config,
                        request_meta={
                            **request_meta,
                            "attempt_count": attempt + 1,
                            "allowed_retries": allowed_retries,
                            "stage": stage_name,
                        },
                    )
                return response_text
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt >= allowed_retries or not _should_retry_request_exception(exc):
                    if debug_recorder is not None:
                        debug_recorder.record_error(
                            messages=messages,
                            config=config,
                            request_meta={
                                **request_meta,
                                "attempt_count": attempt + 1,
                                "allowed_retries": allowed_retries,
                                "stage": stage_name,
                            },
                            error_text=f"{type(exc).__name__}: {exc}",
                        )
                    raise
                time.sleep(retry_backoff_sec * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("completion_fn retry loop exited unexpectedly")

    return completion_fn


def _should_retry_request_exception(exc: Exception) -> bool:
    if isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    if isinstance(exc, requests.exceptions.HTTPError):
        response = exc.response
        if response is None:
            return False
        return response.status_code == 408 or response.status_code == 429 or response.status_code >= 500
    return False


def _extract_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text" and isinstance(item.get("text"), str):
                text_parts.append(item["text"])
        return "\n".join(part for part in text_parts if part)
    return ""


def _room_bounds(x_max: float, z_max: float, wall_height: float = 2.8) -> dict[str, list[list[float]]]:
    return {
        "bounds_bottom": [
            [x_max, 0.0, z_max],
            [x_max, 0.0, -z_max],
            [-x_max, 0.0, -z_max],
            [-x_max, 0.0, z_max],
        ],
        "bounds_top": [
            [x_max, wall_height, z_max],
            [x_max, wall_height, -z_max],
            [-x_max, wall_height, -z_max],
            [-x_max, wall_height, z_max],
        ],
    }


def build_case_study_add_bookshelf() -> tuple[str, dict[str, Any]]:
    prompt = "Create a study with one desk, one office chair, and one bookshelf."
    scene = {
        "room_type": "studyroom",
        "room_envelope": _room_bounds(2.6, 2.2),
        "objects": [
            {
                "uid": "desk_1",
                "desc": "writing desk",
                "size": [1.4, 0.75, 0.7],
                "pos": [0.0, 0.0, -0.55],
                "rot": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "uid": "chair_1",
                "desc": "office chair",
                "size": [0.6, 1.0, 0.6],
                "pos": [0.0, 0.0, -1.05],
                "rot": [0.0, 0.0, 0.0, 1.0],
            },
        ],
    }
    return prompt, scene


CASE_BUILDERS: dict[str, Any] = {
    "study_add_bookshelf": build_case_study_add_bookshelf,
    "livingroom_keep_sofa_add_coffee_table_no_tv": build_case_livingroom_keep_sofa_add_coffee_table_no_tv,
    "bedroom_keep_bed_add_nightstand_no_tv": build_case_bedroom_keep_bed_add_nightstand_no_tv,
    "dining_keep_table_add_sideboard_no_sofa": build_case_dining_keep_table_add_sideboard_no_sofa,
}
CUSTOM_CASE_NAME = "custom_prompt"
CASE_NAMES = list(CASE_BUILDERS.keys())


class MockBriefParser:
    def parse_design_brief(self, user_request: str) -> DesignBrief:
        return DesignBrief(
            original_request=user_request,
            room_type="studyroom",
            requirements=[
                Requirement(id="req_1", type="hard", text="include one desk", priority=0),
                Requirement(id="req_2", type="hard", text="include one office chair", priority=1),
                Requirement(id="req_3", type="hard", text="include one bookshelf", priority=1),
            ],
        )


class MockPlanner:
    def plan_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        feedback: Feedback,
        current_scene: dict[str, Any],
        long_term_memory_summary: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        del design_brief, feedback, current_scene, long_term_memory_summary
        if working_memory.current_focus_requirement_id == "req_3":
            return [
                {
                    "name": "add_object",
                    "arguments": {
                        "object_description": "bookshelf",
                        "position": [1.2, 0.0, 0.25],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                        "size": [0.9, 1.9, 0.35],
                    },
                }
            ]
        return [{"name": "terminate", "arguments": {"reason": "all hard requirements are satisfied"}}]


class MockExecutor:
    def execute_tool_calls(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        current_scene: dict[str, Any],
        tool_calls: list[dict[str, Any]],
    ):
        scene = json.loads(json.dumps(current_scene))
        executed_tool_calls: list[dict[str, Any]] = []
        changed_ids: list[str] = []
        terminate_requested = False

        for tool_call in tool_calls:
            if tool_call.get("name") == "terminate":
                terminate_requested = True
                continue
            if tool_call.get("name") != "add_object":
                continue
            arguments = tool_call.get("arguments", {})
            object_id = f"mock_obj_{len(scene.get('objects', [])) + 1}"
            scene.setdefault("objects", []).append(
                {
                    "uid": object_id,
                    "desc": str(arguments.get("object_description", "")),
                    "pos": list(arguments.get("position", [])),
                    "rot": list(arguments.get("rotation", [])),
                    "size": list(arguments.get("size", [])),
                }
            )
            executed_tool_calls.append(tool_call)
            changed_ids.append(object_id)

        execution_result = ExecutionResult(
            success=True,
            changed_ids=changed_ids,
            failed_reasons=[],
        )
        from VIGA_agent.schemas import ExecutorRunResult, AssetSelectionResult

        return ExecutorRunResult(
            semantic_scene=scene,
            resolved_scene=scene,
            executed_tool_calls=executed_tool_calls,
            blocked_tool_calls=[],
            terminate_requested=terminate_requested,
            execution_result=execution_result,
            asset_selection_result=AssetSelectionResult(
                resolved_scene=scene,
                asset_source="3d-future",
                attempted_count=0,
                resolved_count=0,
                unresolved_assets=[],
                errors=[],
            ),
        )


class MockRenderer:
    def __init__(self, output_root: Path):
        self.output_root = output_root

    def render_scene(self, scene: dict[str, Any], turn_index: int) -> RenderArtifact:
        output_dir = self.output_root / f"turn_{turn_index}"
        output_dir.mkdir(parents=True, exist_ok=True)
        merged_path = output_dir / "placeholder.png"
        merged_path.write_text("mock render", encoding="utf-8")
        return RenderArtifact(
            render_ok=False,
            merged_image_path=str(merged_path),
            output_dir=str(output_dir),
            top_image_path="",
            diag_image_path="",
            is_placeholder=True,
            error_message="mock renderer placeholder",
        )


class MockFeedbackAgent:
    def generate_feedback(
        self,
        design_brief: DesignBrief,
        working_memory: WorkingMemory,
        last_tool_calls: list[dict[str, Any]],
        current_scene: dict[str, Any],
        execution_result: ExecutionResult,
        render_artifact: RenderArtifact | dict[str, Any] | None,
    ) -> Feedback:
        objects = current_scene.get("objects", [])
        descriptions = [str(obj.get("desc", "")).lower() for obj in objects]
        has_desk = any("desk" in desc for desc in descriptions)
        has_chair = any("chair" in desc for desc in descriptions)
        has_bookshelf = any("bookshelf" in desc for desc in descriptions)

        requirement_status = [
            RequirementStatus(
                id="req_1",
                status="satisfied" if has_desk else "unsatisfied",
                reason="desk present" if has_desk else "desk missing",
            ),
            RequirementStatus(
                id="req_2",
                status="satisfied" if has_chair else "unsatisfied",
                reason="chair present" if has_chair else "chair missing",
            ),
            RequirementStatus(
                id="req_3",
                status="satisfied" if has_bookshelf else "unsatisfied",
                reason="bookshelf present" if has_bookshelf else "bookshelf missing",
            ),
        ]

        if has_bookshelf:
            return Feedback(
                requirement_status=requirement_status,
                suggested_next_focus_requirement_id="",
                should_terminate=True,
                terminate_reason="All hard requirements are satisfied.",
            )
        return Feedback(
            requirement_status=requirement_status,
            issues=[
                {
                    "id": "issue_req_3",
                    "source": "feedback_model",
                    "category": "requirement_status",
                    "severity": "high",
                    "requirement_id": "req_3",
                    "is_blocking": True,
                    "message": "bookshelf is still missing",
                }
            ],
            suggested_next_focus_requirement_id="req_3",
            should_terminate=False,
            terminate_reason="",
        )


class MockSceneInitializer:
    def __init__(self, scene_mode: str = "furnished"):
        self.scene_mode = scene_mode

    def generate_initial_scene(
        self,
        user_request: str,
        design_brief: DesignBrief | None = None,
    ) -> dict[str, Any]:
        if self.scene_mode == "empty":
            return {
                "room_type": "studyroom",
                "room_envelope": _room_bounds(2.6, 2.2),
                "objects": [],
            }
        return build_case_study_add_bookshelf()[1]


def _configure_environment(future_assets_path: str | None) -> dict[str, str]:
    cfg = PathConfig.get_instance()

    if cfg.future3d_metadata_json:
        os.environ.setdefault("PTH_ASSETS_METADATA", cfg.future3d_metadata_json)
    if cfg.future3d_metadata_scaled_json:
        os.environ.setdefault("PTH_ASSETS_METADATA_SCALED", cfg.future3d_metadata_scaled_json)
    if cfg.future3d_embeddings_pkl:
        os.environ.setdefault("PTH_ASSETS_EMBED", cfg.future3d_embeddings_pkl)

    siglip_model_path = PROJECT_ROOT / "third_party" / "siglip-so400m-patch14-384"
    os.environ.setdefault("SIGLIP_MODEL_PATH", str(siglip_model_path))

    candidate_paths = [
        future_assets_path,
        os.environ.get("PTH_3DFUTURE_ASSETS", ""),
        cfg.future3d_models_dir,
    ]
    resolved_future_assets = next(
        (path for path in candidate_paths if path and Path(path).exists()),
        None,
    )
    if resolved_future_assets:
        os.environ["PTH_3DFUTURE_ASSETS"] = resolved_future_assets

    return {
        "PTH_ASSETS_METADATA": os.environ.get("PTH_ASSETS_METADATA", ""),
        "PTH_ASSETS_METADATA_SCALED": os.environ.get("PTH_ASSETS_METADATA_SCALED", ""),
        "PTH_ASSETS_EMBED": os.environ.get("PTH_ASSETS_EMBED", ""),
        "SIGLIP_MODEL_PATH": os.environ.get("SIGLIP_MODEL_PATH", ""),
        "PTH_3DFUTURE_ASSETS": os.environ.get("PTH_3DFUTURE_ASSETS", ""),
    }


def _build_retriever() -> tuple[Any, float]:
    from utils.sample import AssetRetrievalModule

    start = time.time()
    retriever = AssetRetrievalModule(
        lambd=0.5,
        sigma=0.05,
        temp=0.2,
        top_p=0.95,
        top_k=20,
        asset_size_threshold=0.5,
        rand_seed=1234,
        do_print=False,
    )
    return retriever, time.time() - start


def _build_unified_retriever() -> tuple[Any, float]:
    from unified_asset_registry.unified_retriever import UnifiedAssetRetriever

    start = time.time()
    retriever = UnifiedAssetRetriever()
    return retriever, time.time() - start


def _build_physics_components(
    *,
    enable_physics: bool,
    enable_physics_optimizer: bool,
    models_base_path: str,
    collision_tolerance: float,
    max_issue_count: int,
    optimizer_max_steps: int,
    optimizer_shift_step: float,
) -> tuple[Any | None, Any | None, dict[str, Any]]:
    if not enable_physics:
        return None, None, {"physics_enabled": False}

    if (
        APIPhysicsEvaluator is None
        or PhysicsEvaluatorConfig is None
        or PhysicsOptimizerConfig is None
        or RuleBasedPhysicsOptimizer is None
    ):
        raise RuntimeError(
            "Physics was enabled, but VIGA physics dependencies are unavailable. "
            "Install trimesh/scipy and related requirements in the active environment."
        )

    evaluator = APIPhysicsEvaluator(
        PhysicsEvaluatorConfig(
            models_base_path=models_base_path,
            collision_tolerance=collision_tolerance,
            max_issue_count=max_issue_count,
        )
    )
    optimizer = None
    if enable_physics_optimizer:
        optimizer = RuleBasedPhysicsOptimizer(
            PhysicsOptimizerConfig(
                models_base_path=models_base_path,
                collision_tolerance=collision_tolerance,
                max_steps=optimizer_max_steps,
                shift_step=optimizer_shift_step,
                max_issue_count=max_issue_count,
            )
        )
    return evaluator, optimizer, {
        "physics_enabled": True,
        "physics_optimizer_enabled": enable_physics_optimizer,
        "physics_models_base_path": models_base_path,
        "physics_collision_tolerance": collision_tolerance,
        "physics_max_issue_count": max_issue_count,
        "physics_optimizer_max_steps": optimizer_max_steps,
        "physics_optimizer_shift_step": optimizer_shift_step,
    }


def _build_real_agent(
    base_url: str,
    api_key: str,
    model: str,
    output_root: Path,
    future_assets_path: str,
    asset_source: str,
    max_turns: int,
    scene_initializer_mode: str | None,
    request_timeout: int,
    request_retries: int,
    feedback_request_retries: int,
    retry_backoff_sec: float,
    enable_physics: bool,
    enable_physics_optimizer: bool,
    physics_models_base_path: str,
    physics_collision_tolerance: float,
    physics_max_issue_count: int,
    physics_optimizer_max_steps: int,
    physics_optimizer_shift_step: float,
    export_final_scene_glb: bool,
    enable_long_term_memory: bool,
    enable_preference_memory: bool,
    enable_scene_graph_memory: bool,
    enable_skill_retrieval_from_graph: bool,
    debug_recorder: LLMDebugRecorder | None,
) -> tuple[APIClosedLoopAgent, dict[str, Any]]:
    effective_preference_memory = enable_long_term_memory and enable_preference_memory
    effective_scene_graph_memory = enable_long_term_memory and enable_scene_graph_memory
    effective_skill_retrieval = (
        enable_long_term_memory
        and enable_scene_graph_memory
        and enable_skill_retrieval_from_graph
    )
    env_info = _configure_environment(future_assets_path or None)
    retriever = None
    unified_retriever = None
    if asset_source == "unified":
        unified_retriever, init_time = _build_unified_retriever()
    else:
        retriever, init_time = _build_retriever()
    asset_selector = APIAssetSelector(
        AssetSelectorConfig(
            asset_source=asset_source,
            asset_retrieval_module=retriever,
            unified_retriever=unified_retriever,
        )
    )
    completion_fn = build_openai_completion_fn(
        base_url=base_url,
        api_key=api_key,
        model=model,
        request_timeout=request_timeout,
        request_retries=request_retries,
        feedback_request_retries=feedback_request_retries,
        retry_backoff_sec=retry_backoff_sec,
        debug_recorder=debug_recorder,
    )
    scene_initializer = None
    if scene_initializer_mode is not None:
        scene_initializer = APISceneInitializer(
            build_scene_initializer_config(
                model=model,
                completion_fn=completion_fn,
                scene_mode=scene_initializer_mode,
            )
        )
    resolved_physics_models_base_path = physics_models_base_path or env_info.get("PTH_3DFUTURE_ASSETS", "")
    physics_evaluator, physics_optimizer, physics_info = _build_physics_components(
        enable_physics=enable_physics,
        enable_physics_optimizer=enable_physics_optimizer,
        models_base_path=resolved_physics_models_base_path,
        collision_tolerance=physics_collision_tolerance,
        max_issue_count=physics_max_issue_count,
        optimizer_max_steps=physics_optimizer_max_steps,
        optimizer_shift_step=physics_optimizer_shift_step,
    )

    agent = APIClosedLoopAgent(
        brief_parser=APIDesignBriefParser(
            BriefParserConfig(model=model, completion_fn=completion_fn)
        ),
        planner=APIPlanner(
            PlannerConfig(model=model, completion_fn=completion_fn)
        ),
        executor=APIExecutor(
            ExecutorConfig(
                asset_source=asset_source,
                asset_selector=asset_selector,
            )
        ),
        renderer=APIRenderer(
            RendererConfig(
                output_root=str(output_root / "render"),
                fast_mode=True,
                export_final_scene_glb=export_final_scene_glb,
            )
        ),
        feedback_agent=APIFeedbackAgent(
            FeedbackAgentConfig(model=model, completion_fn=completion_fn)
        ),
        scene_initializer=scene_initializer,
        physics_evaluator=physics_evaluator,
        physics_optimizer=physics_optimizer,
        config=ClosedLoopConfig(
            max_turns=max_turns,
            enable_long_term_memory=enable_long_term_memory,
            enable_preference_memory=effective_preference_memory,
            enable_scene_graph_memory=effective_scene_graph_memory,
            enable_skill_retrieval_from_graph=effective_skill_retrieval,
        ),
    )
    return agent, {
        "env_info": env_info,
        "retriever_init_time_sec": round(init_time, 2),
        "asset_source": asset_source,
        "long_term_memory_enabled": enable_long_term_memory,
        "preference_memory_enabled": effective_preference_memory,
        "scene_graph_memory_enabled": effective_scene_graph_memory,
        "skill_retrieval_from_graph_enabled": effective_skill_retrieval,
        **physics_info,
    }


def _build_mock_agent(
    output_root: Path,
    max_turns: int,
    scene_initializer_mode: str | None,
    enable_physics: bool,
    enable_physics_optimizer: bool,
    physics_models_base_path: str,
    physics_collision_tolerance: float,
    physics_max_issue_count: int,
    physics_optimizer_max_steps: int,
    physics_optimizer_shift_step: float,
    enable_long_term_memory: bool,
    enable_preference_memory: bool,
    enable_scene_graph_memory: bool,
    enable_skill_retrieval_from_graph: bool,
) -> tuple[APIClosedLoopAgent, dict[str, Any]]:
    effective_preference_memory = enable_long_term_memory and enable_preference_memory
    effective_scene_graph_memory = enable_long_term_memory and enable_scene_graph_memory
    effective_skill_retrieval = (
        enable_long_term_memory
        and enable_scene_graph_memory
        and enable_skill_retrieval_from_graph
    )
    physics_evaluator, physics_optimizer, physics_info = _build_physics_components(
        enable_physics=enable_physics,
        enable_physics_optimizer=enable_physics_optimizer,
        models_base_path=physics_models_base_path,
        collision_tolerance=physics_collision_tolerance,
        max_issue_count=physics_max_issue_count,
        optimizer_max_steps=physics_optimizer_max_steps,
        optimizer_shift_step=physics_optimizer_shift_step,
    )
    return APIClosedLoopAgent(
        brief_parser=MockBriefParser(),
        planner=MockPlanner(),
        executor=MockExecutor(),
        renderer=MockRenderer(output_root / "render"),
        feedback_agent=MockFeedbackAgent(),
        scene_initializer=MockSceneInitializer(scene_initializer_mode) if scene_initializer_mode else None,
        physics_evaluator=physics_evaluator,
        physics_optimizer=physics_optimizer,
        config=ClosedLoopConfig(
            max_turns=max_turns,
            enable_long_term_memory=enable_long_term_memory,
            enable_preference_memory=effective_preference_memory,
            enable_scene_graph_memory=effective_scene_graph_memory,
            enable_skill_retrieval_from_graph=effective_skill_retrieval,
        ),
    ), {
        **physics_info,
        "long_term_memory_enabled": enable_long_term_memory,
        "preference_memory_enabled": effective_preference_memory,
        "scene_graph_memory_enabled": effective_scene_graph_memory,
        "skill_retrieval_from_graph_enabled": effective_skill_retrieval,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Closed-loop test for the VIGA agent.")
    parser.add_argument(
        "--case",
        default="study_add_bookshelf",
        choices=["all", *CASE_NAMES, CUSTOM_CASE_NAME],
        help="Built-in case to run.",
    )
    parser.add_argument(
        "--use-mock",
        action="store_true",
        help="Run a local mock smoke test instead of the real API stack.",
    )
    parser.add_argument("--prompt", default="", help="Optional override for the built-in prompt.")
    parser.add_argument(
        "--initial-scene",
        default="",
        help="Optional path to an initial scene JSON file.",
    )
    parser.add_argument(
        "--initial-scene-source",
        default="builtin",
        choices=["builtin", "llm", "empty"],
        help="When --initial-scene is not provided, use the built-in scene, an LLM-furnished scene, or an LLM-generated empty room.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible base URL.",
    )
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", ""))
    parser.add_argument(
        "--future-assets-path",
        default="",
        help="Optional explicit path to 3D-FUTURE-model.",
    )
    parser.add_argument(
        "--asset-source",
        default="3d-future",
        choices=["3d-future", "unified"],
        help="Asset source used by the closed-loop executor.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=4,
        help="Maximum loop turns.",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=300,
        help="Per-request API timeout in seconds for parser / initializer / planner / feedback calls.",
    )
    parser.add_argument(
        "--request-retries",
        type=int,
        default=0,
        help="Retry count for non-feedback API calls.",
    )
    parser.add_argument(
        "--feedback-request-retries",
        type=int,
        default=2,
        help="Retry count for feedback API calls.",
    )
    parser.add_argument(
        "--retry-backoff-sec",
        type=float,
        default=5.0,
        help="Base backoff seconds between retried API calls.",
    )
    parser.add_argument(
        "--output-root",
        default=str(TEST_OUTPUT_DIR),
        help="Project-internal output directory.",
    )
    parser.add_argument(
        "--enable-physics",
        action="store_true",
        help="Run physics evaluation after scene generation/execution and feed issues back into the closed loop.",
    )
    parser.add_argument(
        "--disable-physics-optimizer",
        action="store_true",
        help="When physics is enabled, evaluate only and skip the rule-based optimizer.",
    )
    parser.add_argument(
        "--physics-models-base-path",
        default="",
        help="Optional asset root for physics mesh lookup. Defaults to --future-assets-path / PTH_3DFUTURE_ASSETS.",
    )
    parser.add_argument(
        "--physics-collision-tolerance",
        type=float,
        default=0.0,
        help="Collision tolerance used by the physics evaluator/optimizer.",
    )
    parser.add_argument(
        "--physics-max-issue-count",
        type=int,
        default=3,
        help="Maximum number of physics issues to surface into feedback.",
    )
    parser.add_argument(
        "--physics-optimizer-max-steps",
        type=int,
        default=5,
        help="Maximum optimizer iterations when physics optimization is enabled.",
    )
    parser.add_argument(
        "--physics-optimizer-shift-step",
        type=float,
        default=0.2,
        help="Translation step size used by the rule-based physics optimizer.",
    )
    parser.add_argument(
        "--keep-old-output",
        action="store_true",
        help="Do not clear the output directory before running.",
    )
    parser.add_argument(
        "--export-final-scene-glb",
        action="store_true",
        help="Export one final-scene GLB after the closed-loop run finishes.",
    )
    parser.add_argument(
        "--enable-long-term-memory",
        action="store_true",
        help="Enable the long-term memory adapter in the closed loop.",
    )
    parser.add_argument(
        "--enable-preference-memory",
        action="store_true",
        help="Enable preference memory when long-term memory is enabled.",
    )
    parser.add_argument(
        "--enable-scene-graph-memory",
        action="store_true",
        help="Enable scene-graph memory when long-term memory is enabled.",
    )
    parser.add_argument(
        "--enable-skill-retrieval-from-graph",
        action="store_true",
        help="Enable graph-driven skill hints when long-term memory is enabled.",
    )
    return parser.parse_args()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_debug_bundle(output_root: Path, payload: dict[str, Any]) -> None:
    write_closed_loop_debug_bundle(output_root, payload)


def _resolve_case_prompt_and_scene(
    case_name: str,
    override_prompt: str,
    override_initial_scene_path: str,
    initial_scene_source: str,
) -> tuple[str, dict[str, Any] | None, str, str | None]:
    if case_name == CUSTOM_CASE_NAME:
        if not override_prompt:
            raise ValueError(f"{CUSTOM_CASE_NAME} requires --prompt.")
        if initial_scene_source == "builtin" and not override_initial_scene_path:
            raise ValueError(
                f"{CUSTOM_CASE_NAME} does not support --initial-scene-source builtin. "
                "Use --initial-scene, --initial-scene-source llm, or --initial-scene-source empty."
            )
        prompt = override_prompt
        builtin_initial_scene: dict[str, Any] | None = None
    elif case_name in CASE_BUILDERS:
        prompt, builtin_initial_scene = CASE_BUILDERS[case_name]()
        if override_prompt:
            prompt = override_prompt
    else:
        raise ValueError(f"Unsupported case: {case_name}")

    resolved_source = "builtin"
    scene_initializer_mode: str | None = None
    if override_initial_scene_path:
        loaded_scene = json.loads(Path(override_initial_scene_path).read_text(encoding="utf-8"))
        if (
            isinstance(loaded_scene, dict)
            and isinstance(loaded_scene.get("initial_scene"), dict)
            and "objects" not in loaded_scene
        ):
            initial_scene = loaded_scene["initial_scene"]
        else:
            initial_scene = loaded_scene
        resolved_source = "file"
    elif initial_scene_source == "llm":
        initial_scene = None
        resolved_source = "llm"
        scene_initializer_mode = "furnished"
    elif initial_scene_source == "empty":
        initial_scene = None
        resolved_source = "empty"
        scene_initializer_mode = "empty"
    else:
        initial_scene = builtin_initial_scene

    return prompt, initial_scene, resolved_source, scene_initializer_mode


def _run_single_case(args: argparse.Namespace, case_name: str, output_root: Path) -> dict[str, Any]:
    prompt, initial_scene, initial_scene_source, scene_initializer_mode = _resolve_case_prompt_and_scene(
        case_name=case_name,
        override_prompt=args.prompt if args.case != "all" else "",
        override_initial_scene_path=args.initial_scene if args.case != "all" else "",
        initial_scene_source=args.initial_scene_source,
    )

    debug_recorder = LLMDebugRecorder(output_root)
    extra_info: dict[str, Any] = {}
    if args.use_mock:
        if case_name != "study_add_bookshelf":
            raise ValueError("--use-mock currently only supports the study_add_bookshelf case.")
        agent, physics_info = _build_mock_agent(
            output_root=output_root,
            max_turns=args.max_turns,
            scene_initializer_mode=scene_initializer_mode,
            enable_physics=args.enable_physics,
            enable_physics_optimizer=not args.disable_physics_optimizer,
            physics_models_base_path=args.physics_models_base_path,
            physics_collision_tolerance=args.physics_collision_tolerance,
            physics_max_issue_count=args.physics_max_issue_count,
            physics_optimizer_max_steps=args.physics_optimizer_max_steps,
            physics_optimizer_shift_step=args.physics_optimizer_shift_step,
            enable_long_term_memory=args.enable_long_term_memory,
            enable_preference_memory=args.enable_preference_memory,
            enable_scene_graph_memory=args.enable_scene_graph_memory,
            enable_skill_retrieval_from_graph=args.enable_skill_retrieval_from_graph,
        )
        extra_info["mode"] = "mock"
        extra_info.update(physics_info)
    else:
        if not args.base_url or not args.api_key or not args.model:
            raise ValueError(
                "Real closed-loop run requires --base-url, --api-key, and --model, "
                "or matching OPENAI_* env vars."
            )
        agent, extra_info = _build_real_agent(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            output_root=output_root,
            future_assets_path=args.future_assets_path,
            asset_source=args.asset_source,
            max_turns=args.max_turns,
            scene_initializer_mode=scene_initializer_mode,
            request_timeout=args.request_timeout,
            request_retries=args.request_retries,
            feedback_request_retries=args.feedback_request_retries,
            retry_backoff_sec=args.retry_backoff_sec,
            enable_physics=args.enable_physics,
            enable_physics_optimizer=not args.disable_physics_optimizer,
            physics_models_base_path=args.physics_models_base_path,
            physics_collision_tolerance=args.physics_collision_tolerance,
            physics_max_issue_count=args.physics_max_issue_count,
            physics_optimizer_max_steps=args.physics_optimizer_max_steps,
            physics_optimizer_shift_step=args.physics_optimizer_shift_step,
            export_final_scene_glb=args.export_final_scene_glb,
            enable_long_term_memory=args.enable_long_term_memory,
            enable_preference_memory=args.enable_preference_memory,
            enable_scene_graph_memory=args.enable_scene_graph_memory,
            enable_skill_retrieval_from_graph=args.enable_skill_retrieval_from_graph,
            debug_recorder=debug_recorder,
        )
        extra_info["mode"] = "real"
    extra_info["initial_scene_source"] = initial_scene_source

    start = time.time()
    result = agent.run(
        user_request=prompt,
        initial_scene=initial_scene,
    )
    if initial_scene_source in {"llm", "empty"}:
        generated_initial_scene_path = output_root / "generated_initial_scene.json"
        generated_initial_scene_path.write_text(
            json.dumps(result.initial_scene, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        extra_info["generated_initial_scene_path"] = str(generated_initial_scene_path)

    payload = {
        "run_time_sec": round(time.time() - start, 2),
        "output_root": str(output_root),
        "case": case_name,
        **extra_info,
        "result": result.to_dict(),
    }
    _write_json(output_root / "result.json", payload)
    _write_debug_bundle(output_root, payload)
    return payload


def _write_case_error(output_root: Path, case_name: str, exc: Exception) -> dict[str, Any]:
    error_payload = {
        "case": case_name,
        "status": "error",
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    _write_json(output_root / "error.json", error_payload)
    return error_payload


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    if output_root.exists() and not args.keep_old_output:
        shutil.rmtree(output_root, ignore_errors=True)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.case == "all" and (args.prompt or args.initial_scene):
        raise ValueError("--prompt and --initial-scene only support single-case runs, not --case all.")

    if args.case == "all":
        overall_start = time.time()
        summary: dict[str, Any] = {
            "output_root": str(output_root),
            "mode": "mock" if args.use_mock else "real",
            "requested_case": "all",
            "cases": {},
        }
        for case_name in CASE_NAMES:
            case_output_root = output_root / case_name
            case_output_root.mkdir(parents=True, exist_ok=True)
            try:
                case_payload = _run_single_case(args, case_name, case_output_root)
                summary["cases"][case_name] = {
                    "status": case_payload["result"]["status"],
                    "stop_reason": case_payload["result"]["stop_reason"],
                    "result_path": str(case_output_root / "result.json"),
                }
            except Exception as exc:  # noqa: BLE001
                error_payload = _write_case_error(case_output_root, case_name, exc)
                summary["cases"][case_name] = {
                    "status": "error",
                    "error_type": error_payload["error_type"],
                    "error_message": error_payload["error_message"],
                    "error_path": str(case_output_root / "error.json"),
                }
        summary["run_time_sec"] = round(time.time() - overall_start, 2)
        _write_json(output_root / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    payload = _run_single_case(args, args.case, output_root)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
