"""
MUSE Studio — Backend Server

Modes:
    Mock mode
        Replays self-contained offline samples from `studio/samples/` (or a custom `--mock-dir`) over SSE.

    Real background-run mode
        Submits a closed-loop job via `scripts/test_viga_closed_loop.py`, waits in the background, and imports the
        finished result back into the studio session once completed.

Usage:
    python studio/server.py --mock --port 8000
    python studio/server.py --mock --enable-real-runs --model <model-id> --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import re
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDIO_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = STUDIO_DIR / "public"
SAMPLES_DIR = STUDIO_DIR / "samples"
TEST_OUTPUTS_DIR = PROJECT_ROOT / "outputs"


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="MUSE Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Session / run store (in-memory for simplicity)
# ---------------------------------------------------------------------------

SESSIONS: dict[str, dict[str, Any]] = {}
SESSIONS_DIR = STUDIO_DIR / "sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

RUNS: dict[str, dict[str, Any]] = {}
RUN_TASKS: dict[str, asyncio.Task[Any]] = {}
RUNS_DIR = STUDIO_DIR / "runs"
RUNS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

class CreateRequest(BaseModel):
    prompt: str
    max_turns: int = 10
    settings: dict[str, Any] | None = None


class EditRequest(BaseModel):
    session_id: str
    prompt: str
    max_turns: int = 10
    settings: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Server runtime config
# ---------------------------------------------------------------------------

MOCK_DATA_DIR: Path | None = None
MOCK_CASES: list[dict[str, Any]] = []
_mock_case_idx = 0

REAL_RUNNER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "script_path": PROJECT_ROOT / "scripts" / "test_viga_closed_loop.py",
    "base_url": "",
    "api_key": "",
    "model": "",
    "future_assets_path": "",
    "asset_source": "3d-future",
    "create_initial_scene_source": "llm",
    "request_timeout": 300,
    "request_retries": 0,
    "feedback_request_retries": 2,
    "retry_backoff_sec": 5.0,
    "enable_physics": False,
    "disable_physics_optimizer": False,
    "physics_models_base_path": "",
    "physics_collision_tolerance": 0.0,
    "physics_max_issue_count": 3,
    "physics_optimizer_max_steps": 5,
    "physics_optimizer_shift_step": 0.2,
    "export_final_scene_glb": True,
    "enable_long_term_memory": False,
    "enable_preference_memory": False,
    "enable_scene_graph_memory": False,
    "enable_skill_retrieval_from_graph": False,
}

REAL_RUNNER_SETTING_KEYS = (
    "base_url",
    "api_key",
    "model",
    "future_assets_path",
    "asset_source",
    "create_initial_scene_source",
    "request_timeout",
    "request_retries",
    "feedback_request_retries",
    "retry_backoff_sec",
    "enable_physics",
    "disable_physics_optimizer",
    "physics_models_base_path",
    "physics_collision_tolerance",
    "physics_max_issue_count",
    "physics_optimizer_max_steps",
    "physics_optimizer_shift_step",
    "export_final_scene_glb",
    "enable_long_term_memory",
    "enable_preference_memory",
    "enable_scene_graph_memory",
    "enable_skill_retrieval_from_graph",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _real_runner_setting_defaults() -> dict[str, Any]:
    return {key: REAL_RUNNER_CONFIG[key] for key in REAL_RUNNER_SETTING_KEYS}


def _coerce_real_runner_settings(settings: dict[str, Any] | None) -> dict[str, Any]:
    resolved = _real_runner_setting_defaults()
    if not settings:
        return resolved

    for key, value in settings.items():
        if key not in resolved or value is None:
            continue

        default_value = resolved[key]
        if isinstance(default_value, bool):
            if isinstance(value, str):
                resolved[key] = value.strip().lower() in {"1", "true", "yes", "on"}
            else:
                resolved[key] = bool(value)
        elif isinstance(default_value, int) and not isinstance(default_value, bool):
            resolved[key] = int(value)
        elif isinstance(default_value, float):
            resolved[key] = float(value)
        else:
            resolved[key] = str(value)

    return resolved


def _real_runner_config_payload() -> dict[str, Any]:
    settings = _real_runner_setting_defaults()
    return {
        "max_turns_default": 15,
        "defaults": settings,
        "options": {
            "asset_source": ["3d-future", "unified"],
            "create_initial_scene_source": ["llm", "empty"],
        },
    }


def _public_asset_url(path_like: str | Path | None) -> str | None:
    if not path_like:
        return None

    path = Path(path_like).resolve()
    if not path.exists():
        return None

    mounts = (
        (SAMPLES_DIR.resolve(), "/api/samples"),
        (RUNS_DIR.resolve(), "/api/run-artifacts"),
        (TEST_OUTPUTS_DIR.resolve(), "/api/models"),
        (PUBLIC_DIR.resolve(), "/assets"),
    )
    for root, prefix in mounts:
        try:
            rel_path = path.relative_to(root)
        except ValueError:
            continue
        return f"{prefix}/{quote(rel_path.as_posix())}"
    return None


def _image_reference(path_like: str | Path | None) -> str | None:
    public_url = _public_asset_url(path_like)
    if public_url:
        return public_url
    if not path_like:
        return None
    return image_to_data_url(str(path_like))


def _run_status_payload(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run["run_id"],
        "session_id": run["session_id"],
        "kind": run["kind"],
        "status": run["status"],
        "prompt": run["prompt"],
        "max_turns": run["max_turns"],
        "created_at": run.get("created_at"),
        "started_at": run.get("started_at"),
        "completed_at": run.get("completed_at"),
        "output_root": run.get("output_root"),
        "result_path": run.get("result_path"),
        "stdout_path": run.get("stdout_path"),
        "stderr_path": run.get("stderr_path"),
        "status_message": run.get("status_message", ""),
        "error_message": run.get("error_message", ""),
        "settings": run.get("settings"),
        "imported_session": run.get("imported_session"),
    }


def _persist_run_status(run: dict[str, Any]) -> None:
    _write_json(Path(run["run_root"]) / "status.json", _run_status_payload(run))


def _session_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.json"


def _asset_reference(path_like: str | Path | None) -> str | None:
    if not path_like:
        return None
    if isinstance(path_like, str) and (path_like.startswith("/api/") or path_like.startswith("/assets/")):
        return path_like
    return _public_asset_url(path_like)


def _serialize_render_paths(render_paths: dict[str, Any]) -> dict[str, Any]:
    return {
        "merged": _image_reference(render_paths.get("merged")),
        "top": _image_reference(render_paths.get("top")),
        "diag": _image_reference(render_paths.get("diag")),
    }


def _serialize_requirements(requirements: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for requirement in requirements or []:
        if not isinstance(requirement, dict):
            continue
        serialized.append(
            {
                "id": str(requirement.get("id", "") or ""),
                "text": str(requirement.get("text", "") or ""),
                "type": str(requirement.get("type", "") or ""),
                "priority": requirement.get("priority"),
                "constraint_kind": str(requirement.get("constraint_kind", "") or ""),
            }
        )
    return serialized


def _serialize_working_memory(memory: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(memory, dict):
        return {}
    return {
        "turn_index": int(memory.get("turn_index", 0) or 0),
        "current_focus_requirement_id": str(memory.get("current_focus_requirement_id", "") or ""),
        "completed_requirement_ids": list(memory.get("completed_requirement_ids", []) or []),
        "pending_requirement_ids": list(memory.get("pending_requirement_ids", []) or []),
        "role_bindings": dict(memory.get("role_bindings", {}) or {}),
        "target_ids": list(memory.get("target_ids", []) or []),
        "protected_ids": list(memory.get("protected_ids", []) or []),
        "transform_protected_ids": list(memory.get("transform_protected_ids", []) or []),
        "recent_actions": list(memory.get("recent_actions", []) or []),
        "scene_summary": dict(memory.get("scene_summary", {}) or {}),
        "active_issues": list(memory.get("active_issues", []) or []),
    }


def _initial_memory_from_result(result: dict[str, Any]) -> dict[str, Any]:
    turns = result.get("turns", [])
    if turns:
        initial_memory = turns[0].get("working_memory_before")
        if isinstance(initial_memory, dict):
            return initial_memory
    final_memory = result.get("final_working_memory")
    if isinstance(final_memory, dict):
        return final_memory
    initial_memory = result.get("initial_working_memory")
    if isinstance(initial_memory, dict):
        return initial_memory
    return {}


def _serialize_round_summary(round_summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "round_index": round_summary.get("round_index", 0),
        "kind": round_summary.get("kind", ""),
        "prompt": round_summary.get("prompt", ""),
        "status": round_summary.get("status", ""),
        "stop_reason": round_summary.get("stop_reason", ""),
        "turn_count": round_summary.get("turn_count", 0),
        "completed_at": round_summary.get("completed_at"),
        "case_name": round_summary.get("case_name", ""),
        "final_scene": _slim_scene(round_summary.get("final_scene", {})),
        "final_feedback": round_summary.get("final_feedback", {}),
        "final_memory": _serialize_working_memory(round_summary.get("final_memory", {})),
        "requirements": _serialize_requirements(round_summary.get("requirements", [])),
        "final_render": _serialize_render_paths(round_summary.get("final_render_paths", {})),
        "final_glb": _asset_reference(round_summary.get("final_glb_path")),
    }


def _serialize_session(session: dict[str, Any]) -> dict[str, Any]:
    rounds = [_serialize_round_summary(round_summary) for round_summary in session.get("rounds", [])]
    next_mock_prompt = ""
    mock_case_id = str(session.get("mock_case_id", "") or "")
    if session.get("source") == "mock" and mock_case_id:
        with contextlib.suppress(HTTPException):
            case = _find_mock_case(mock_case_id)
            next_mock_prompt = _mock_prompt_for_stage(case, int(session.get("mock_stage_index", -1)) + 1)
    return {
        "id": session["id"],
        "source": session.get("source", "mock"),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
        "current_scene": _slim_scene(session.get("current_scene", {})),
        "current_requirements": _serialize_requirements(session.get("current_requirements", [])),
        "current_memory": _serialize_working_memory(session.get("current_memory", {})),
        "mock_case_id": mock_case_id,
        "mock_stage_index": session.get("mock_stage_index"),
        "next_mock_prompt": next_mock_prompt,
        "rounds": rounds,
        "latest_round": rounds[-1] if rounds else None,
    }


def _persist_session(session: dict[str, Any]) -> None:
    session["updated_at"] = time.time()
    _write_json(_session_path(session["id"]), session)


def _load_persisted_sessions() -> None:
    SESSIONS.clear()
    for session_file in sorted(SESSIONS_DIR.glob("*.json")):
        try:
            session = _read_json(session_file)
        except Exception:
            continue
        session_id = str(session.get("id") or session_file.stem)
        session["id"] = session_id
        SESSIONS[session_id] = session


# ---------------------------------------------------------------------------
# Mock data loader
# ---------------------------------------------------------------------------

def _glb_sort_key(path: Path) -> tuple[int, int, int, str]:
    name = path.name.lower()
    return (
        0 if name == "final_scene.glb" else 1,
        0 if "exports" in path.parts else 1,
        0 if name == "frame.glb" else 1,
        str(path),
    )


def _mock_case_sort_key(case: dict[str, Any]) -> tuple[int, str]:
    case_name = Path(case["dir"]).name
    case_match = re.match(r"(\d+)_", case_name)
    case_index = int(case_match.group(1)) if case_match else 10**9
    return (case_index, case_name)


def _mock_stage_sort_key(stage: dict[str, Any]) -> tuple[int, int, str]:
    stage_name = Path(stage["dir"]).name
    stage_match = re.match(r"stage(\d+)", stage_name)
    stage_index = int(stage_match.group(1)) if stage_match else 10**9
    stage_priority = 0 if stage_name == "stage1_create" else 1
    return (stage_index, stage_priority, stage_name)


def discover_mock_cases(data_dir: Path, test_outputs_dir: Path) -> list[dict[str, Any]]:
    case_map: dict[str, dict[str, Any]] = {}
    for result_file in data_dir.rglob("result.json"):
        stage_dir = result_file.parent
        case_root = stage_dir.parent if re.match(r"stage\d+", stage_dir.name) else stage_dir
        render_dir = stage_dir / "render"
        turns = []
        if render_dir.exists():
            turn_dirs = sorted(
                render_dir.iterdir(),
                key=lambda p: int(re.search(r"\d+", p.name).group()) if re.search(r"\d+", p.name) else 0,
            )
            for turn_dir in turn_dirs:
                if not turn_dir.is_dir():
                    continue
                merged = turn_dir / "merged.png"
                top = turn_dir / "top.png"
                diag = turn_dir / "diag.png"
                placeholder = turn_dir / "placeholder.png"
                turns.append(
                    {
                        "turn_index": int(re.search(r"\d+", turn_dir.name).group()) if re.search(r"\d+", turn_dir.name) else 0,
                        "merged": str(merged) if merged.exists() else (str(placeholder) if placeholder.exists() else None),
                        "top": str(top) if top.exists() else None,
                        "diag": str(diag) if diag.exists() else None,
                    }
                )

        final_glb = None
        glb_files = list(stage_dir.rglob("*.glb"))
        if glb_files:
            glb_files.sort(key=_glb_sort_key)
            public_glb = _public_asset_url(glb_files[0])
            if public_glb:
                final_glb = public_glb
            else:
                try:
                    rel_path = glb_files[0].relative_to(test_outputs_dir)
                    final_glb = f"/api/models/{quote(rel_path.as_posix())}"
                except ValueError:
                    pass

        stage = {
            "dir": str(stage_dir),
            "name": stage_dir.name,
            "result_file": str(result_file),
            "turns": turns,
            "final_glb": final_glb,
        }
        case_key = str(case_root)
        case = case_map.setdefault(
            case_key,
            {
                "dir": str(case_root),
                "name": case_root.name,
                "stages": [],
            }
        )
        case["stages"].append(stage)

    cases = list(case_map.values())
    for case in cases:
        case["stages"].sort(key=_mock_stage_sort_key)
    cases.sort(key=_mock_case_sort_key)
    for index, case in enumerate(cases):
        case["id"] = str(index)
    return cases


def load_mock_result(stage: dict[str, Any]) -> dict[str, Any]:
    with open(stage["result_file"], "r", encoding="utf-8") as file:
        data = json.load(file)
    result = data.get("result", data)
    return {
        "user_request": result.get("user_request", ""),
        "design_brief": result.get("design_brief", {}),
        "initial_scene": result.get("initial_scene", {}),
        "final_scene": result.get("final_scene", {}),
        "turns": result.get("turns", []),
        "status": result.get("status", data.get("status", "unknown")),
        "stop_reason": result.get("stop_reason", data.get("stop_reason", "")),
        "initial_feedback": result.get("initial_feedback", {}),
        "final_feedback": result.get("final_feedback", {}),
        "initial_working_memory": result.get("initial_working_memory", {}),
        "final_working_memory": result.get("final_working_memory", {}),
    }


def _find_mock_case(case_id: str) -> dict[str, Any]:
    for case in MOCK_CASES:
        if str(case.get("id")) == case_id:
            return case
    raise HTTPException(status_code=404, detail="Mock case not found")


def _mock_stage(case: dict[str, Any], stage_index: int) -> dict[str, Any] | None:
    stages = case.get("stages", [])
    if 0 <= stage_index < len(stages):
        return stages[stage_index]
    return None


def _mock_prompt_for_stage(case: dict[str, Any], stage_index: int) -> str:
    stage = _mock_stage(case, stage_index)
    if stage is None:
        return ""
    result = load_mock_result(stage)
    return str(result.get("user_request", "") or "").strip()


def image_to_data_url(path: str | None) -> str | None:
    if path is None or not Path(path).exists():
        return None
    with open(path, "rb") as file:
        data = base64.b64encode(file.read()).decode("ascii")
    return f"data:image/png;base64,{data}"


# ---------------------------------------------------------------------------
# Shared scene helpers
# ---------------------------------------------------------------------------

def _slim_scene(scene: dict[str, Any]) -> dict[str, Any]:
    if not scene:
        return {}
    return {
        "room_type": scene.get("room_type", ""),
        "room_id": scene.get("room_id", ""),
        "room_envelope": scene.get("room_envelope", {}),
        "objects": [
            {
                "uid": obj.get("uid", ""),
                "desc": obj.get("desc", ""),
                "pos": obj.get("pos", [0, 0, 0]),
                "size": obj.get("size", [1, 1, 1]),
                "rot": obj.get("rot", [0, 0, 0, 1]),
                "jid": obj.get("jid", ""),
            }
            for obj in scene.get("objects", [])
        ],
        "floor": scene.get("floor", {}),
        "walls": scene.get("walls", []),
    }


def _slim_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    slim = []
    for tool_call in tool_calls[:10]:
        slim.append(
            {
                "name": tool_call.get("name", ""),
                "arguments": tool_call.get("arguments", {}),
            }
        )
    return slim


def _render_payload_from_artifact(render_artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "merged": _image_reference(render_artifact.get("merged_image_path")),
        "top": _image_reference(render_artifact.get("top_image_path")),
        "diag": _image_reference(render_artifact.get("diag_image_path")),
    }


def _resolve_final_glb(output_root: Path, result: dict[str, Any]) -> str | None:
    candidates: list[str | Path | None] = []
    turns = result.get("turns", [])
    if turns:
        candidates.append(turns[-1].get("render_artifact", {}).get("glb_path"))
    candidates.append(result.get("initial_render_artifact", {}).get("glb_path"))
    candidates.append(output_root / "render" / "exports" / "final_scene.glb")

    for candidate in candidates:
        public_url = _public_asset_url(candidate)
        if public_url:
            return public_url

    glb_files = sorted(output_root.rglob("*.glb"), key=_glb_sort_key)
    for glb_file in glb_files:
        public_url = _public_asset_url(glb_file)
        if public_url:
            return public_url
    return None


def _build_imported_turns(result: dict[str, Any]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []

    initial_scene = result.get("initial_scene", {})
    initial_render_artifact = result.get("initial_render_artifact", {})
    initial_memory = _initial_memory_from_result(result)
    turns.append(
        {
            "turnIndex": 0,
            "render": _render_payload_from_artifact(initial_render_artifact),
            "scene": _slim_scene(initial_scene),
            "feedback": result.get("initial_feedback", {}),
            "toolCalls": [],
            "memoryBefore": _serialize_working_memory(result.get("initial_working_memory", {})),
            "memoryAfter": _serialize_working_memory(initial_memory),
        }
    )

    previous_scene = initial_scene
    for turn in result.get("turns", []):
        executor_result = turn.get("executor_run_result", {})
        resolved_scene = executor_result.get("resolved_scene", previous_scene)
        turns.append(
            {
                "turnIndex": int(turn.get("turn_index", len(turns))),
                "render": _render_payload_from_artifact(turn.get("render_artifact", {})),
                "scene": _slim_scene(resolved_scene),
                "feedback": turn.get("feedback", {}),
                "toolCalls": _slim_tool_calls(turn.get("planner_tool_calls", [])),
                "memoryBefore": _serialize_working_memory(turn.get("working_memory_before", {})),
                "memoryAfter": _serialize_working_memory(turn.get("working_memory_after", {})),
            }
        )
        previous_scene = resolved_scene

    return turns


def _final_render_paths_from_render_artifact(render_artifact: dict[str, Any]) -> dict[str, Any]:
    return {
        "merged": render_artifact.get("merged_image_path"),
        "top": render_artifact.get("top_image_path"),
        "diag": render_artifact.get("diag_image_path"),
    }


def _final_glb_path_from_result(output_root: Path, result: dict[str, Any]) -> str | None:
    turns = result.get("turns", [])
    if turns:
        glb_path = turns[-1].get("render_artifact", {}).get("glb_path")
        if glb_path:
            return str(glb_path)
    glb_path = result.get("initial_render_artifact", {}).get("glb_path")
    if glb_path:
        return str(glb_path)
    fallback = output_root / "render" / "exports" / "final_scene.glb"
    if fallback.exists():
        return str(fallback)
    return None


def _build_real_round_summary(
    run: dict[str, Any],
    result: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    turns = result.get("turns", [])
    final_render_artifact = turns[-1].get("render_artifact", {}) if turns else result.get("initial_render_artifact", {})
    return {
        "round_index": len(SESSIONS.get(run["session_id"], {}).get("rounds", [])),
        "run_id": run["run_id"],
        "kind": run["kind"],
        "prompt": run["prompt"],
        "status": result.get("status", "completed"),
        "stop_reason": result.get("stop_reason", ""),
        "turn_count": len(turns),
        "output_root": str(output_root),
        "result_path": str(output_root / "result.json"),
        "completed_at": time.time(),
        "final_scene": result.get("final_scene", {}),
        "final_feedback": result.get("final_feedback", {}),
        "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
        "requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
        "final_render_paths": _final_render_paths_from_render_artifact(final_render_artifact),
        "final_glb_path": _final_glb_path_from_result(output_root, result),
    }


def _mock_turns_for_stage(stage: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    initial_scene = result.get("initial_scene", {})
    initial_memory = _initial_memory_from_result(result)
    if stage["turns"]:
        initial_turn = stage["turns"][0]
        turns.append(
            {
                "turnIndex": 0,
                "render": {
                    "merged": _image_reference(initial_turn.get("merged")),
                    "top": _image_reference(initial_turn.get("top")),
                    "diag": _image_reference(initial_turn.get("diag")),
                },
                "scene": _slim_scene(initial_scene),
                "feedback": result.get("initial_feedback", {}),
                "toolCalls": [],
                "memoryBefore": _serialize_working_memory(result.get("initial_working_memory", {})),
                "memoryAfter": _serialize_working_memory(initial_memory),
            }
        )

    scene_snapshot = initial_scene
    result_turns = result.get("turns", [])
    for index, turn_data in enumerate(stage["turns"][1:], start=1):
        turn_scene = scene_snapshot
        turn_feedback = {}
        tool_calls = []
        memory_before: dict[str, Any] = {}
        memory_after: dict[str, Any] = {}
        if index - 1 < len(result_turns):
            result_turn = result_turns[index - 1]
            exec_result = result_turn.get("executor_run_result", {})
            turn_scene = exec_result.get("resolved_scene", scene_snapshot)
            turn_feedback = result_turn.get("feedback", {})
            tool_calls = result_turn.get("planner_tool_calls", [])
            memory_before = _serialize_working_memory(result_turn.get("working_memory_before", {}))
            memory_after = _serialize_working_memory(result_turn.get("working_memory_after", {}))

        turns.append(
            {
                "turnIndex": index,
                "render": {
                    "merged": _image_reference(turn_data.get("merged")),
                    "top": _image_reference(turn_data.get("top")),
                    "diag": _image_reference(turn_data.get("diag")),
                },
                "scene": _slim_scene(turn_scene),
                "feedback": turn_feedback,
                "toolCalls": _slim_tool_calls(tool_calls),
                "memoryBefore": memory_before,
                "memoryAfter": memory_after,
            }
        )
        scene_snapshot = turn_scene

    return turns


def _build_mock_case_payload(case: dict[str, Any], stage_index: int = 0) -> dict[str, Any]:
    stage = _mock_stage(case, stage_index)
    if stage is None:
        raise HTTPException(status_code=404, detail="Mock stage not found")

    result = load_mock_result(stage)
    turns = _mock_turns_for_stage(stage, result)
    return {
        "id": case["id"],
        "name": case.get("name", ""),
        "dir": case.get("dir", ""),
        "stage_name": stage.get("name", ""),
        "stage_index": stage_index,
        "stage_count": len(case.get("stages", [])),
        "source": "mock_case",
        "user_request": result.get("user_request", ""),
        "status": result.get("status", "completed"),
        "stop_reason": result.get("stop_reason", ""),
        "turns": turns,
        "final_feedback": result.get("final_feedback", {}),
        "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
        "requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
        "final_glb": stage.get("final_glb", "/assets/placeholder_scene.glb"),
        "next_prompt": _mock_prompt_for_stage(case, stage_index + 1),
    }


def _build_mock_client_session(session: dict[str, Any], stage: dict[str, Any], result: dict[str, Any], turns: list[dict[str, Any]]) -> dict[str, Any]:
    client_session = _serialize_session(session)
    client_session.update(
        {
            "turns": turns,
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
            "final_glb": stage.get("final_glb", "/assets/placeholder_scene.glb"),
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "turn_count": max(len(stage.get("turns", [])) - 1, 0),
        }
    )
    return client_session


def _load_mock_case_as_session(case: dict[str, Any]) -> dict[str, Any]:
    stage = _mock_stage(case, 0)
    if stage is None:
        raise HTTPException(status_code=404, detail="Mock case does not have a stage1 payload")

    result = load_mock_result(stage)
    turns = _mock_turns_for_stage(stage, result)
    session_id = str(uuid.uuid4())[:8]
    session = {
        "id": session_id,
        "source": "mock",
        "mock_case_id": case["id"],
        "mock_stage_index": 0,
        "rounds": [],
        "current_scene": result.get("final_scene", {}),
        "current_requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
        "current_memory": _serialize_working_memory(result.get("final_working_memory", {})),
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    session["rounds"].append(
        {
            "round_index": 0,
            "kind": "create",
            "prompt": result.get("user_request", ""),
            "final_scene": result.get("final_scene", {}),
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "turn_count": max(len(stage.get("turns", [])) - 1, 0),
            "completed_at": time.time(),
            "case_name": case.get("name", ""),
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
            "final_render_paths": {
                "merged": stage["turns"][-1].get("merged") if stage.get("turns") else None,
                "top": stage["turns"][-1].get("top") if stage.get("turns") else None,
                "diag": stage["turns"][-1].get("diag") if stage.get("turns") else None,
            },
            "final_glb_path": stage.get("final_glb", "/assets/placeholder_scene.glb"),
        }
    )
    SESSIONS[session_id] = session
    _persist_session(session)
    return _build_mock_client_session(session, stage, result, turns)


def _import_run_output(run: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(run["output_root"])
    result_path = output_root / "result.json"
    if not result_path.exists():
        raise FileNotFoundError(f"Missing result.json under {output_root}")

    payload = _read_json(result_path)
    result = payload.get("result", payload)
    session_id = run["session_id"]
    existing_session = SESSIONS.get(session_id)
    imported_turns = _build_imported_turns(result)
    current_scene = result.get("final_scene", {})
    final_glb = _resolve_final_glb(output_root, result)
    round_summary = _build_real_round_summary(run=run, result=result, output_root=output_root)

    rounds = list(existing_session.get("rounds", [])) if existing_session else []
    round_summary["round_index"] = len(rounds)
    rounds.append(round_summary)
    created_at = existing_session.get("created_at", run["created_at"]) if existing_session else run["created_at"]

    session = {
        "id": session_id,
        "source": "real",
        "created_at": created_at,
        "updated_at": time.time(),
        "current_scene": current_scene,
        "current_requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
        "current_memory": _serialize_working_memory(result.get("final_working_memory", {})),
        "turns": imported_turns,
        "rounds": rounds,
        "final_feedback": result.get("final_feedback", {}),
        "final_glb": final_glb,
        "latest_run_id": run["run_id"],
        "latest_output_root": str(output_root),
    }
    SESSIONS[session_id] = session
    _persist_session(session)

    client_session = _serialize_session(session)
    client_session.update(
        {
            "turns": imported_turns,
            "final_feedback": session["final_feedback"],
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": _serialize_requirements(result.get("design_brief", {}).get("requirements", [])),
            "final_glb": final_glb,
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "turn_count": len(result.get("turns", [])),
        }
    )
    return client_session


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

def sse_event(data: Any, event: str = "message") -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


# ---------------------------------------------------------------------------
# Mock streaming generator
# ---------------------------------------------------------------------------

def _peek_next_mock_case() -> dict[str, Any] | None:
    if not MOCK_CASES:
        return None
    return MOCK_CASES[_mock_case_idx % len(MOCK_CASES)]


async def mock_create_stream(prompt: str, max_turns: int):
    global _mock_case_idx

    if not MOCK_CASES:
        yield sse_event({"type": "error", "message": "No mock data available"}, "error")
        return

    case = MOCK_CASES[_mock_case_idx % len(MOCK_CASES)]
    _mock_case_idx += 1
    stage = _mock_stage(case, 0)
    if stage is None:
        yield sse_event({"type": "error", "message": "Selected mock case does not have a stage1 payload"}, "error")
        return
    result = load_mock_result(stage)
    requirements = _serialize_requirements(result.get("design_brief", {}).get("requirements", []))
    initial_memory = _serialize_working_memory(_initial_memory_from_result(result))

    session_id = str(uuid.uuid4())[:8]
    session = {
        "id": session_id,
        "source": "mock",
        "mock_case_id": case["id"],
        "mock_stage_index": 0,
        "rounds": [],
        "current_scene": None,
        "current_requirements": requirements,
        "current_memory": {},
        "created_at": time.time(),
        "updated_at": time.time(),
    }

    yield sse_event({"type": "session_created", "session_id": session_id})
    await asyncio.sleep(0.3)

    initial_scene = result.get("initial_scene", {})
    scene_snapshot = initial_scene

    if stage["turns"]:
        turn0 = stage["turns"][0]
        yield sse_event(
            {
                "type": "turn_update",
                "turn_index": 0,
                "total_turns": len(stage["turns"]),
                "status": "rendering_initial",
                "scene": _slim_scene(initial_scene),
                "render": {
                    "merged": image_to_data_url(turn0.get("merged")),
                    "top": image_to_data_url(turn0.get("top")),
                    "diag": image_to_data_url(turn0.get("diag")),
                },
                "feedback": result.get("initial_feedback", {}),
                "requirements": requirements,
                "memory_before": _serialize_working_memory(result.get("initial_working_memory", {})),
                "memory_after": initial_memory,
            }
        )
        await asyncio.sleep(0.5)

    result_turns = result.get("turns", [])
    for index, turn_data in enumerate(stage["turns"][1:], start=1):
        if index > max_turns:
            break

        turn_scene = scene_snapshot
        turn_feedback = {}
        tool_calls = []
        memory_before: dict[str, Any] = {}
        memory_after: dict[str, Any] = {}
        if index - 1 < len(result_turns):
            result_turn = result_turns[index - 1]
            exec_result = result_turn.get("executor_run_result", {})
            turn_scene = exec_result.get("resolved_scene", scene_snapshot)
            turn_feedback = result_turn.get("feedback", {})
            tool_calls = result_turn.get("planner_tool_calls", [])
            memory_before = _serialize_working_memory(result_turn.get("working_memory_before", {}))
            memory_after = _serialize_working_memory(result_turn.get("working_memory_after", {}))

        yield sse_event(
            {
                "type": "turn_update",
                "turn_index": index,
                "total_turns": len(stage["turns"]),
                "status": "iterating",
                "scene": _slim_scene(turn_scene),
                "render": {
                    "merged": image_to_data_url(turn_data.get("merged")),
                    "top": image_to_data_url(turn_data.get("top")),
                    "diag": image_to_data_url(turn_data.get("diag")),
                },
                "feedback": turn_feedback,
                "tool_calls": _slim_tool_calls(tool_calls),
                "requirements": requirements,
                "memory_before": memory_before,
                "memory_after": memory_after,
            }
        )
        scene_snapshot = turn_scene
        await asyncio.sleep(0.8)

    final_scene = result.get("final_scene", scene_snapshot)
    session["current_scene"] = final_scene
    session["current_memory"] = _serialize_working_memory(result.get("final_working_memory", {}))
    emitted_turns = stage["turns"][: min(len(stage["turns"]), max_turns + 1)] if stage["turns"] else []
    final_turn = emitted_turns[-1] if emitted_turns else {}
    session["rounds"].append(
        {
            "round_index": len(session["rounds"]),
            "kind": "create",
            "prompt": prompt,
            "final_scene": final_scene,
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "turn_count": max(len(emitted_turns) - 1, 0),
            "completed_at": time.time(),
            "case_name": case.get("name", ""),
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": requirements,
            "final_render_paths": {
                "merged": final_turn.get("merged"),
                "top": final_turn.get("top"),
                "diag": final_turn.get("diag"),
            },
            "final_glb_path": stage.get("final_glb", "/assets/placeholder_scene.glb"),
        }
    )
    SESSIONS[session_id] = session
    _persist_session(session)

    yield sse_event(
        {
            "type": "done",
            "session_id": session_id,
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "final_scene": _slim_scene(final_scene),
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": requirements,
            "turn_count": max(len(stage["turns"]) - 1, 0),
            "final_glb": stage.get("final_glb", "/assets/placeholder_scene.glb"),
            "next_mock_prompt": _mock_prompt_for_stage(case, 1),
        }
    )


async def mock_edit_stream(session_id: str, prompt: str, max_turns: int):
    if session_id not in SESSIONS:
        yield sse_event({"type": "error", "message": f"Session {session_id} not found"}, "error")
        return

    session = SESSIONS[session_id]
    case_id = str(session.get("mock_case_id", "") or "")
    if not case_id:
        yield sse_event({"type": "error", "message": "This mock session is not bound to a case. Please start from a mock case."}, "error")
        return

    case = _find_mock_case(case_id)
    stage_index = int(session.get("mock_stage_index", 0)) + 1
    stage = _mock_stage(case, stage_index)
    if stage is None:
        yield sse_event({"type": "error", "message": "This mock case has no more prerecorded stages. Please select a new case."}, "error")
        return

    result = load_mock_result(stage)
    requirements = _serialize_requirements(result.get("design_brief", {}).get("requirements", []))

    yield sse_event(
        {
            "type": "edit_started",
            "session_id": session_id,
            "round_index": len(session["rounds"]),
        }
    )
    await asyncio.sleep(0.3)

    initial_scene = session.get("current_scene", result.get("initial_scene", {}))
    scene_snapshot = initial_scene

    for index, turn_data in enumerate(stage["turns"][:max_turns]):
        result_turns = result.get("turns", [])
        turn_scene = scene_snapshot
        turn_feedback = {}
        tool_calls = []
        memory_before: dict[str, Any] = {}
        memory_after: dict[str, Any] = {}
        if index < len(result_turns):
            result_turn = result_turns[index]
            exec_result = result_turn.get("executor_run_result", {})
            turn_scene = exec_result.get("resolved_scene", scene_snapshot)
            turn_feedback = result_turn.get("feedback", {})
            tool_calls = result_turn.get("planner_tool_calls", [])
            memory_before = _serialize_working_memory(result_turn.get("working_memory_before", {}))
            memory_after = _serialize_working_memory(result_turn.get("working_memory_after", {}))

        yield sse_event(
            {
                "type": "turn_update",
                "turn_index": index,
                "total_turns": min(len(stage["turns"]), max_turns),
                "status": "iterating",
                "scene": _slim_scene(turn_scene),
                "render": {
                    "merged": image_to_data_url(turn_data.get("merged")),
                    "top": image_to_data_url(turn_data.get("top")),
                    "diag": image_to_data_url(turn_data.get("diag")),
                },
                "feedback": turn_feedback,
                "tool_calls": _slim_tool_calls(tool_calls),
                "requirements": requirements,
                "memory_before": memory_before,
                "memory_after": memory_after,
            }
        )
        scene_snapshot = turn_scene
        await asyncio.sleep(0.8)

    final_scene = result.get("final_scene", scene_snapshot)
    session["current_scene"] = final_scene
    session["mock_stage_index"] = stage_index
    session["current_requirements"] = requirements
    session["current_memory"] = _serialize_working_memory(result.get("final_working_memory", {}))
    emitted_turns = stage["turns"][: min(len(stage["turns"]), max_turns)] if stage["turns"] else []
    final_turn = emitted_turns[-1] if emitted_turns else {}
    session["rounds"].append(
        {
            "round_index": len(session["rounds"]),
            "kind": "edit",
            "prompt": prompt,
            "final_scene": final_scene,
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "turn_count": len(emitted_turns),
            "completed_at": time.time(),
            "case_name": case.get("name", ""),
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": requirements,
            "final_render_paths": {
                "merged": final_turn.get("merged"),
                "top": final_turn.get("top"),
                "diag": final_turn.get("diag"),
            },
            "final_glb_path": stage.get("final_glb", "/assets/placeholder_scene.glb"),
        }
    )
    _persist_session(session)

    yield sse_event(
        {
            "type": "done",
            "session_id": session_id,
            "status": result.get("status", "completed"),
            "stop_reason": result.get("stop_reason", ""),
            "final_scene": _slim_scene(final_scene),
            "final_feedback": result.get("final_feedback", {}),
            "final_memory": _serialize_working_memory(result.get("final_working_memory", {})),
            "requirements": requirements,
            "turn_count": min(len(stage["turns"]), max_turns),
            "final_glb": stage.get("final_glb", "/assets/placeholder_scene.glb"),
            "next_mock_prompt": _mock_prompt_for_stage(case, stage_index + 1),
        }
    )


# ---------------------------------------------------------------------------
# Real background runs
# ---------------------------------------------------------------------------

def _build_real_run_command(run: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    output_root = Path(run["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    settings = _coerce_real_runner_settings(run.get("settings"))

    command = [
        sys.executable,
        str(REAL_RUNNER_CONFIG["script_path"]),
        "--case",
        "custom_prompt",
        "--prompt",
        run["prompt"],
        "--output-root",
        str(output_root),
        "--max-turns",
        str(run["max_turns"]),
        "--asset-source",
        str(settings["asset_source"]),
        "--request-timeout",
        str(settings["request_timeout"]),
        "--request-retries",
        str(settings["request_retries"]),
        "--feedback-request-retries",
        str(settings["feedback_request_retries"]),
        "--retry-backoff-sec",
        str(settings["retry_backoff_sec"]),
    ]

    if run["kind"] == "create":
        command.extend(
            [
                "--initial-scene-source",
                str(settings["create_initial_scene_source"]),
            ]
        )
    else:
        session = SESSIONS.get(run["session_id"])
        if session is None:
            raise ValueError(f"Session {run['session_id']} not found for edit run")
        input_dir = Path(run["run_root"]) / "input"
        input_dir.mkdir(parents=True, exist_ok=True)
        initial_scene_path = input_dir / "initial_scene.json"
        _write_json(initial_scene_path, session.get("current_scene", {}))
        command.extend(["--initial-scene", str(initial_scene_path)])

    if settings["base_url"]:
        command.extend(["--base-url", str(settings["base_url"])])
    if settings["model"]:
        command.extend(["--model", str(settings["model"])])
    if settings["future_assets_path"]:
        command.extend(["--future-assets-path", str(settings["future_assets_path"])])
    if settings["enable_physics"]:
        command.append("--enable-physics")
    if settings["disable_physics_optimizer"]:
        command.append("--disable-physics-optimizer")
    if settings["physics_models_base_path"]:
        command.extend(["--physics-models-base-path", str(settings["physics_models_base_path"])])
    command.extend(
        [
            "--physics-collision-tolerance",
            str(settings["physics_collision_tolerance"]),
            "--physics-max-issue-count",
            str(settings["physics_max_issue_count"]),
            "--physics-optimizer-max-steps",
            str(settings["physics_optimizer_max_steps"]),
            "--physics-optimizer-shift-step",
            str(settings["physics_optimizer_shift_step"]),
        ]
    )
    if settings["export_final_scene_glb"]:
        command.append("--export-final-scene-glb")
    if settings["enable_long_term_memory"]:
        command.append("--enable-long-term-memory")
    if settings["enable_preference_memory"]:
        command.append("--enable-preference-memory")
    if settings["enable_scene_graph_memory"]:
        command.append("--enable-scene-graph-memory")
    if settings["enable_skill_retrieval_from_graph"]:
        command.append("--enable-skill-retrieval-from-graph")

    env = os.environ.copy()
    if settings["api_key"]:
        env["OPENAI_API_KEY"] = str(settings["api_key"])
    if settings["base_url"]:
        env["OPENAI_BASE_URL"] = str(settings["base_url"])
    if settings["model"]:
        env["OPENAI_MODEL"] = str(settings["model"])
    return command, env


async def _execute_real_run(run_id: str) -> None:
    run = RUNS[run_id]
    run_root = Path(run["run_root"])
    stdout_path = run_root / "stdout.log"
    stderr_path = run_root / "stderr.log"

    run["status"] = "running"
    run["started_at"] = time.time()
    run["status_message"] = "Closed-loop task is running in the background."
    run["stdout_path"] = str(stdout_path)
    run["stderr_path"] = str(stderr_path)
    _persist_run_status(run)

    process: asyncio.subprocess.Process | None = None
    try:
        command, env = _build_real_run_command(run)
        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        run["pid"] = process.pid
        _persist_run_status(run)

        stdout_bytes, stderr_bytes = await process.communicate()
        stdout_path.write_bytes(stdout_bytes or b"")
        stderr_path.write_bytes(stderr_bytes or b"")

        if process.returncode != 0:
            stderr_text = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
            stdout_text = (stdout_bytes or b"").decode("utf-8", errors="replace").strip()
            run["status"] = "failed"
            run["completed_at"] = time.time()
            run["status_message"] = "Closed-loop task failed."
            run["error_message"] = stderr_text or stdout_text or f"Process exited with code {process.returncode}"
            _persist_run_status(run)
            return

        result_path = Path(run["output_root"]) / "result.json"
        if not result_path.exists():
            run["status"] = "failed"
            run["completed_at"] = time.time()
            run["status_message"] = "Closed-loop task finished without result.json."
            run["error_message"] = f"Missing result.json in {run['output_root']}"
            _persist_run_status(run)
            return

        imported_session = _import_run_output(run)
        run["status"] = "completed"
        run["completed_at"] = time.time()
        run["status_message"] = "Closed-loop task completed and was imported into the frontend session."
        run["result_path"] = str(result_path)
        run["imported_session"] = imported_session
        _persist_run_status(run)
    except asyncio.CancelledError:
        if process is not None and process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            with contextlib.suppress(Exception):
                await process.wait()
        run["status"] = "cancelled"
        run["completed_at"] = time.time()
        run["status_message"] = "Closed-loop task was cancelled."
        _persist_run_status(run)
        raise
    except Exception as exc:  # noqa: BLE001
        traceback_path = run_root / "exception.txt"
        traceback_path.write_text(traceback.format_exc(), encoding="utf-8")
        run["status"] = "failed"
        run["completed_at"] = time.time()
        run["status_message"] = "Closed-loop task crashed before completion."
        run["error_message"] = str(exc)
        _persist_run_status(run)
    finally:
        RUN_TASKS.pop(run_id, None)


def _create_real_run(
    kind: str,
    prompt: str,
    max_turns: int,
    session_id: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_id = str(uuid.uuid4())[:8]
    resolved_session_id = session_id or str(uuid.uuid4())[:8]
    run_root = RUNS_DIR / run_id
    output_root = run_root / "output"
    run_root.mkdir(parents=True, exist_ok=True)

    run = {
        "run_id": run_id,
        "session_id": resolved_session_id,
        "kind": kind,
        "status": "queued",
        "prompt": prompt,
        "max_turns": max_turns,
        "created_at": time.time(),
        "started_at": None,
        "completed_at": None,
        "status_message": "Run queued. Waiting for background worker start.",
        "error_message": "",
        "run_root": str(run_root),
        "output_root": str(output_root),
        "stdout_path": str(run_root / "stdout.log"),
        "stderr_path": str(run_root / "stderr.log"),
        "settings": _coerce_real_runner_settings(settings),
        "imported_session": None,
    }
    RUNS[run_id] = run
    _persist_run_status(run)
    RUN_TASKS[run_id] = asyncio.create_task(_execute_real_run(run_id))
    return _run_status_payload(run)


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.get("/api/config")
async def get_config():
    real_ready = bool(REAL_RUNNER_CONFIG["enabled"] and REAL_RUNNER_CONFIG["model"])
    default_mode = "mock" if MOCK_CASES else ("real" if real_ready else "mock")
    return {
        "mock_available": bool(MOCK_CASES),
        "real_available": bool(REAL_RUNNER_CONFIG["enabled"]),
        "real_ready": real_ready,
        "default_mode": default_mode,
        "real_create_initial_scene_source": REAL_RUNNER_CONFIG["create_initial_scene_source"],
        "real_run_config": _real_runner_config_payload(),
    }


@app.get("/api/mock/suggestion")
async def get_mock_suggestion(session_id: str | None = None):
    case = None
    prompt = ""

    if session_id and session_id in SESSIONS:
        session = SESSIONS[session_id]
        case_id = str(session.get("mock_case_id", "") or "")
        if case_id:
            case = _find_mock_case(case_id)
            prompt = _mock_prompt_for_stage(case, int(session.get("mock_stage_index", -1)) + 1)

    if case is None:
        case = _peek_next_mock_case()
        if case is not None:
            prompt = _mock_prompt_for_stage(case, 0)

    if case is None:
        return {"available": False, "prompt": "", "case_name": "", "case_dir": ""}

    return {
        "available": bool(prompt),
        "prompt": prompt or "",
        "case_id": case.get("id", ""),
        "case_name": case.get("name", ""),
        "case_dir": case.get("dir", ""),
    }


@app.get("/api/mock/cases")
async def list_mock_cases():
    items = []
    for case in MOCK_CASES:
        stage = _mock_stage(case, 0)
        if stage is None:
            continue
        result = load_mock_result(stage)
        items.append(
            {
                "id": case["id"],
                "name": case.get("name", ""),
                "dir": case.get("dir", ""),
                "prompt": result.get("user_request", ""),
                "status": result.get("status", "completed"),
                "stop_reason": result.get("stop_reason", ""),
                "turn_count": max(len(stage.get("turns", [])) - 1, 0),
                "stage_count": len(case.get("stages", [])),
            }
        )
    return items


@app.get("/api/mock/cases/{case_id}")
async def get_mock_case(case_id: str):
    case = _find_mock_case(case_id)
    return _build_mock_case_payload(case)


@app.post("/api/mock/cases/{case_id}/load")
async def load_mock_case(case_id: str):
    case = _find_mock_case(case_id)
    return _load_mock_case_as_session(case)


@app.post("/api/create")
async def create_scene(req: CreateRequest):
    async def generate():
        async for chunk in mock_create_stream(req.prompt, req.max_turns):
            yield chunk

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/edit")
async def edit_scene(req: EditRequest):
    async def generate():
        async for chunk in mock_edit_stream(req.session_id, req.prompt, req.max_turns):
            yield chunk

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/runs/create")
async def create_real_run(req: CreateRequest):
    if not REAL_RUNNER_CONFIG["enabled"]:
        raise HTTPException(status_code=400, detail="Real background runs are not enabled on this server.")
    return _create_real_run(kind="create", prompt=req.prompt, max_turns=req.max_turns, settings=req.settings)


@app.post("/api/runs/edit")
async def edit_real_run(req: EditRequest):
    if not REAL_RUNNER_CONFIG["enabled"]:
        raise HTTPException(status_code=400, detail="Real background runs are not enabled on this server.")
    if req.session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    return _create_real_run(
        kind="edit",
        prompt=req.prompt,
        max_turns=req.max_turns,
        session_id=req.session_id,
        settings=req.settings,
    )


@app.get("/api/runs")
async def list_runs():
    return [_run_status_payload(run) for run in sorted(RUNS.values(), key=lambda item: item["created_at"], reverse=True)]


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str):
    run = RUNS.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return _run_status_payload(run)


@app.get("/api/sessions")
async def list_sessions():
    return [
        {
            "id": session_id,
            "created_at": session.get("created_at"),
            "updated_at": session.get("updated_at"),
            "rounds": len(session.get("rounds", [])),
            "last_prompt": session["rounds"][-1]["prompt"] if session.get("rounds") else "",
            "source": session.get("source", "mock"),
        }
        for session_id, session in sorted(SESSIONS.items(), key=lambda item: item[1].get("updated_at", 0), reverse=True)
    ]


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    if session_id not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found")
    return _serialize_session(SESSIONS[session_id])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="MUSE Studio — Backend Server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--mock", dest="mock", action="store_true", help="Enable mock data replay endpoints.")
    parser.add_argument("--no-mock", dest="mock", action="store_false", help="Disable mock data replay endpoints.")
    parser.set_defaults(mock=True)
    parser.add_argument("--mock-dir", type=str, default=None, help="Path to offline replay samples directory.")

    parser.add_argument("--enable-real-runs", action="store_true", help="Enable background real closed-loop runs.")
    parser.add_argument("--real-script", type=str, default=str(PROJECT_ROOT / "scripts" / "test_viga_closed_loop.py"))
    parser.add_argument("--base-url", type=str, default=os.getenv("OPENAI_BASE_URL", ""))
    parser.add_argument("--api-key", type=str, default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", ""))
    parser.add_argument("--future-assets-path", type=str, default="")
    parser.add_argument("--asset-source", type=str, default="3d-future", choices=["3d-future", "unified"])
    parser.add_argument(
        "--real-create-initial-scene-source",
        type=str,
        default="llm",
        choices=["llm", "empty"],
        help="Initial scene source used for free-form create runs.",
    )
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--request-retries", type=int, default=0)
    parser.add_argument("--feedback-request-retries", type=int, default=2)
    parser.add_argument("--retry-backoff-sec", type=float, default=5.0)
    parser.add_argument("--enable-physics", action="store_true")
    parser.add_argument("--disable-physics-optimizer", action="store_true")
    parser.add_argument("--physics-models-base-path", type=str, default="")
    parser.add_argument("--physics-collision-tolerance", type=float, default=0.0)
    parser.add_argument("--physics-max-issue-count", type=int, default=3)
    parser.add_argument("--physics-optimizer-max-steps", type=int, default=5)
    parser.add_argument("--physics-optimizer-shift-step", type=float, default=0.2)
    parser.add_argument("--skip-real-glb-export", action="store_true")
    parser.add_argument("--enable-long-term-memory", action="store_true")
    parser.add_argument("--enable-preference-memory", action="store_true")
    parser.add_argument("--enable-scene-graph-memory", action="store_true")
    parser.add_argument("--enable-skill-retrieval-from-graph", action="store_true")
    args = parser.parse_args()

    global MOCK_DATA_DIR, MOCK_CASES

    if args.mock:
        if args.mock_dir:
            mock_dir = Path(args.mock_dir)
        elif SAMPLES_DIR.exists() and any(SAMPLES_DIR.rglob("result.json")):
            mock_dir = SAMPLES_DIR
        elif TEST_OUTPUTS_DIR.exists():
            subdirs = sorted(
                [directory for directory in TEST_OUTPUTS_DIR.iterdir() if directory.is_dir()],
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            mock_dir = subdirs[0] if subdirs else TEST_OUTPUTS_DIR
        else:
            mock_dir = SAMPLES_DIR

        MOCK_DATA_DIR = mock_dir
        MOCK_CASES = discover_mock_cases(mock_dir, TEST_OUTPUTS_DIR)
        print(f"✓ Mock mode: loaded {len(MOCK_CASES)} cases from {mock_dir}")
        for case in MOCK_CASES[:10]:
            stage_count = len(case.get("stages", []))
            first_stage = _mock_stage(case, 0)
            turn_count = max(len(first_stage.get("turns", [])) - 1, 0) if first_stage else 0
            print(f"  - {case['name']} ({stage_count} stages, stage1 {turn_count} turns)")
        if len(MOCK_CASES) > 10:
            print(f"  ... and {len(MOCK_CASES) - 10} more.")
    else:
        print("• Mock mode disabled")

    REAL_RUNNER_CONFIG.update(
        {
            "enabled": args.enable_real_runs,
            "script_path": Path(args.real_script).resolve(),
            "base_url": args.base_url,
            "api_key": args.api_key,
            "model": args.model,
            "future_assets_path": args.future_assets_path,
            "asset_source": args.asset_source,
            "create_initial_scene_source": args.real_create_initial_scene_source,
            "request_timeout": args.request_timeout,
            "request_retries": args.request_retries,
            "feedback_request_retries": args.feedback_request_retries,
            "retry_backoff_sec": args.retry_backoff_sec,
            "enable_physics": args.enable_physics,
            "disable_physics_optimizer": args.disable_physics_optimizer,
            "physics_models_base_path": args.physics_models_base_path,
            "physics_collision_tolerance": args.physics_collision_tolerance,
            "physics_max_issue_count": args.physics_max_issue_count,
            "physics_optimizer_max_steps": args.physics_optimizer_max_steps,
            "physics_optimizer_shift_step": args.physics_optimizer_shift_step,
            "export_final_scene_glb": not args.skip_real_glb_export,
            "enable_long_term_memory": args.enable_long_term_memory,
            "enable_preference_memory": args.enable_preference_memory,
            "enable_scene_graph_memory": args.enable_scene_graph_memory,
            "enable_skill_retrieval_from_graph": args.enable_skill_retrieval_from_graph,
        }
    )
    if args.enable_real_runs:
        print(
            "✓ Real background runs enabled"
            f" | model={'set' if args.model else 'missing'}"
            f" | create_initial_scene_source={args.real_create_initial_scene_source}"
        )
        if not REAL_RUNNER_CONFIG["script_path"].exists():
            raise FileNotFoundError(f"Real run script not found: {REAL_RUNNER_CONFIG['script_path']}")

    _load_persisted_sessions()
    if SESSIONS:
        print(f"✓ Loaded {len(SESSIONS)} persisted sessions from {SESSIONS_DIR}")

    if SAMPLES_DIR.exists():
        app.mount("/api/samples", StaticFiles(directory=str(SAMPLES_DIR)), name="samples")
    if TEST_OUTPUTS_DIR.exists():
        app.mount("/api/models", StaticFiles(directory=str(TEST_OUTPUTS_DIR)), name="models")
    app.mount("/api/run-artifacts", StaticFiles(directory=str(RUNS_DIR)), name="run-artifacts")
    if PUBLIC_DIR.exists():
        app.mount("/assets", StaticFiles(directory=str(PUBLIC_DIR)), name="assets")

    @app.get("/")
    async def serve_index():
        index_path = PUBLIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        raise HTTPException(status_code=404, detail="Frontend not found")

    @app.get("/{path:path}")
    async def serve_static(path: str):
        file_path = PUBLIC_DIR / path
        if file_path.exists() and file_path.is_file():
            return FileResponse(str(file_path))
        index_path = PUBLIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(str(index_path))
        raise HTTPException(status_code=404)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
