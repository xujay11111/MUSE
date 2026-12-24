from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_release_hygiene_passes_on_repo() -> None:
    hygiene = _load_module("check_release_hygiene", ROOT / "scripts" / "check_release_hygiene.py")
    violations = hygiene.check_hygiene(ROOT, max_file_mb=10.0)
    assert violations == [], f"Unexpected hygiene violations: {violations}"


def test_release_hygiene_detects_forbidden_path_and_secret(tmp_path: Path) -> None:
    hygiene = _load_module("check_release_hygiene_tmp", ROOT / "scripts" / "check_release_hygiene.py")
    bad_file = tmp_path / "leaky.py"
    bad_path = "".join(["/", "mnt", "/", "private", "/", "data"])
    bad_key = "".join(["s", "k", "-"]) + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    bad_file.write_text(f'P = "{bad_path}"\nK = "{bad_key}"\n', encoding="utf-8")

    violations = hygiene.check_hygiene(tmp_path, max_file_mb=10.0)
    assert any("machine_path_mnt" in v for v in violations)
    assert any("openai_secret_key" in v for v in violations)


def test_surface_agent_uses_env_var_without_hardcoded_paths(monkeypatch, tmp_path: Path) -> None:
    from VIGA_agent.surface_agent import SurfaceAgentConfig, ensure_room_surfaces

    monkeypatch.delenv("MUSE_HOLODECK_MATERIALS_DIR", raising=False)
    monkeypatch.delenv("HOLODECK_DATASET_ROOT", raising=False)
    cfg = SurfaceAgentConfig()
    assert cfg.holodeck_materials_dir == ""

    scene = {
        "room_type": "studyroom",
        "room_envelope": {
            "bounds_bottom": [[2.0, 0.0, 2.0], [2.0, 0.0, -2.0], [-2.0, 0.0, -2.0], [-2.0, 0.0, 2.0]],
            "bounds_top": [[2.0, 2.8, 2.0], [2.0, 2.8, -2.0], [-2.0, 2.8, -2.0], [-2.0, 2.8, 2.0]],
        },
        "objects": [],
    }
    enriched = ensure_room_surfaces(scene)
    assert "floor" in enriched and "walls" in enriched
    assert "texture_path" not in enriched["floor"]["material"]

    # When env var points to a directory with a matching image, it resolves cleanly.
    mat_name = enriched["floor"]["material"]["name"]
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    img_file = img_dir / f"{mat_name}.png"
    img_file.write_bytes(b"fake")
    monkeypatch.setenv("MUSE_HOLODECK_MATERIALS_DIR", str(tmp_path))
    enriched_with_env = ensure_room_surfaces(scene)
    assert enriched_with_env["floor"]["material"]["texture_path"] == str(img_file)


def test_mock_closed_loop_cli_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "mock_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "test_viga_closed_loop.py"),
            "--use-mock",
            "--case",
            "study_add_bookshelf",
            "--output-root",
            str(out_dir),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    result_path = out_dir / "result.json"
    assert result_path.is_file()
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "mock"
    assert payload["result"]["status"] == "completed"


def test_studio_discovers_offline_samples() -> None:
    studio_server = _load_module("muse_studio_server", ROOT / "studio" / "server.py")
    samples_dir = ROOT / "studio" / "samples"
    assert samples_dir.is_dir()
    cases = studio_server.discover_mock_cases(samples_dir, samples_dir)
    assert len(cases) >= 3
    for case in cases:
        assert case["stages"], f"Case {case['name']} has no stages"
        stage0 = case["stages"][0]
        assert stage0["turns"], f"Stage {stage0['name']} has no turns"
        result = studio_server.load_mock_result(stage0)
        assert result["user_request"]
        assert result["status"] == "completed"


def test_initial_scene_wrapper_unwrapping() -> None:
    closed_loop_cli = _load_module("test_viga_closed_loop_cli", ROOT / "scripts" / "test_viga_closed_loop.py")
    sample_path = ROOT / "sample_inputs" / "study_add_bookshelf_case.json"
    prompt, scene, resolved_source, _ = closed_loop_cli._resolve_case_prompt_and_scene(
        case_name="custom_prompt",
        override_prompt="Add a bookshelf next to the desk.",
        override_initial_scene_path=str(sample_path),
        initial_scene_source="builtin",
    )
    assert prompt == "Add a bookshelf next to the desk."
    assert resolved_source == "file"
    assert isinstance(scene, dict)
    assert scene.get("room_type") == "studyroom"
    assert isinstance(scene.get("objects"), list) and len(scene["objects"]) == 2


def test_continuous_benchmark_dry_run(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_viga_continuous_creation_benchmark.py"),
            "--benchmark-file",
            str(ROOT / "benchmarks" / "split_prompts" / "navigation_curriculum_benchmark_v1.json"),
            "--output-dir",
            str(tmp_path / "bench_dry_run"),
            "--asset-source",
            "unified",
            "--enable-physics",
            "--max-cases",
            "1",
            "--dry-run",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert "scripts/test_viga_closed_loop.py" in proc.stdout


def test_scale_target_position_preserve_does_not_block_scale_object() -> None:
    import pytest

    from VIGA_agent.brief_parser import _infer_requirement_type
    from VIGA_agent.memory_updater import initialize_working_memory
    from VIGA_agent.planner import PlannerGuardError, _guard_tool_calls
    from VIGA_agent.schemas import DesignBrief, EditConstraint, EditTarget, Requirement

    assert (
        _infer_requirement_type("Make the coffee table 20% larger while keeping its position unchanged.")
        == "edit"
    )
    assert _infer_requirement_type("Keep the sofa unchanged.") == "preserve"

    scene = {
        "room_type": "livingroom",
        "room_envelope": {
            "bounds_bottom": [[3.0, 0.0, 3.0], [3.0, 0.0, -3.0], [-3.0, 0.0, -3.0], [-3.0, 0.0, 3.0]],
            "bounds_top": [[3.0, 2.8, 3.0], [3.0, 2.8, -3.0], [-3.0, 2.8, -3.0], [-3.0, 2.8, 3.0]],
        },
        "objects": [
            {
                "uid": "sofa_1",
                "desc": "modern 3-seat sofa",
                "size": [2.2, 0.9, 0.95],
                "pos": [0.0, 0.0, -1.2],
                "rot": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "uid": "coffee_table_1",
                "desc": "wood coffee table",
                "size": [1.0, 0.45, 0.6],
                "pos": [0.0, 0.0, 0.0],
                "rot": [0.0, 0.0, 0.0, 1.0],
            },
        ],
    }

    brief = DesignBrief(
        original_request=(
            "Make the wood coffee table 20% larger in width and depth. "
            "Keep its position unchanged. Keep the sofa unchanged."
        ),
        room_type="livingroom",
        requirements=[
            Requirement(
                id="req_1",
                type="edit",
                text="make the wood coffee table 20% larger in width and depth",
                priority=1,
                edit_constraint=EditConstraint(
                    operation="scale",
                    target=EditTarget(description="wood coffee table"),
                    params={"size_change": "enlarge", "axes": ["x", "z"], "scale_ratio_target": 1.2},
                ),
            ),
            Requirement(
                id="req_2",
                type="preserve",
                text="keep the wood coffee table position unchanged",
            ),
            Requirement(
                id="req_3",
                type="preserve",
                text="keep the sofa unchanged",
            ),
        ],
    )

    wm = initialize_working_memory(brief, scene)
    assert "coffee_table_1" in wm.protected_ids
    assert "coffee_table_1" in wm.position_protected_ids
    assert "coffee_table_1" not in wm.transform_protected_ids
    assert "sofa_1" in wm.protected_ids
    assert "sofa_1" in wm.transform_protected_ids

    # Pronoun-based position preserve ("Keep its position unchanged.") behaves identically.
    pronoun_brief = DesignBrief(
        original_request=brief.original_request,
        room_type="livingroom",
        requirements=[
            brief.requirements[0],
            Requirement(id="req_2", type="preserve", text="keep its position unchanged"),
            brief.requirements[2],
        ],
    )
    wm_pronoun = initialize_working_memory(pronoun_brief, scene)
    assert "coffee_table_1" in wm_pronoun.position_protected_ids
    assert "coffee_table_1" not in wm_pronoun.transform_protected_ids

    # Planner guard permits scale_object on coffee_table_1, blocks move/rotate/remove,
    # and still blocks scale_object on fully preserved sofa_1.
    _guard_tool_calls(
        [{"name": "scale_object", "arguments": {"uid": "coffee_table_1", "new_size": [1.2, 0.45, 0.72]}}],
        brief,
        wm,
    )
    with pytest.raises(PlannerGuardError):
        _guard_tool_calls(
            [{"name": "move_object", "arguments": {"uid": "coffee_table_1", "new_position": [0.5, 0.0, 0.0]}}],
            brief,
            wm,
        )
    with pytest.raises(PlannerGuardError):
        _guard_tool_calls(
            [{"name": "rotate_object", "arguments": {"uid": "coffee_table_1", "new_rotation": [0, 0.707, 0, 0.707]}}],
            brief,
            wm,
        )
    with pytest.raises(PlannerGuardError):
        _guard_tool_calls(
            [{"name": "remove_object", "arguments": {"uid": "coffee_table_1"}}],
            brief,
            wm,
        )
    with pytest.raises(PlannerGuardError):
        _guard_tool_calls(
            [{"name": "scale_object", "arguments": {"uid": "sofa_1", "new_size": [2.5, 0.9, 0.95]}}],
            brief,
            wm,
        )

    # Also verify APIExecutor._guard_tool_calls when geometry deps are installed.
    try:
        from VIGA_agent.executor import APIExecutor
    except ModuleNotFoundError:
        return

    executor = APIExecutor()
    executable, blocked = executor._guard_tool_calls(
        brief,
        wm,
        scene,
        [
            {"name": "scale_object", "arguments": {"uid": "coffee_table_1", "new_size": [1.2, 0.45, 0.72]}},
            {"name": "move_object", "arguments": {"uid": "coffee_table_1", "new_position": [0.5, 0.0, 0.0]}},
            {"name": "rotate_object", "arguments": {"uid": "coffee_table_1", "new_rotation": [0, 0.707, 0, 0.707]}},
            {"name": "remove_object", "arguments": {"uid": "coffee_table_1"}},
            {"name": "scale_object", "arguments": {"uid": "sofa_1", "new_size": [2.5, 0.9, 0.95]}},
        ],
    )
    assert [tc["name"] for tc in executable] == ["scale_object"]
    assert executable[0]["arguments"]["uid"] == "coffee_table_1"
    assert len(blocked) == 4


def test_unified_registry_expands_env_var_placeholders(monkeypatch, tmp_path: Path) -> None:
    import numpy as np

    from unified_asset_registry.registry import UnifiedAssetRecord, load_registry, write_registry

    prefix = tmp_path / "unified_asset_registry"
    manifest = {
        "version": 2,
        "embedding_model": "mpnet",
        "embedding_dim": 4,
        "record_count": 2,
        "sources": ["3d-future", "holodeck-longtail"],
        "holodeck_source": {"holodeck_root": "${HOLODECK_DATASET_ROOT}"},
    }
    records = [
        UnifiedAssetRecord(
            asset_key="3d-future::chair_1",
            asset_id="chair_1",
            source="3d-future",
            render_path="${PTH_3DFUTURE_ASSETS}/chair_1/raw_model.obj",
            bbox_xyz=[0.6, 0.9, 0.6],
            caption="wood chair",
            text_embedding_index=0,
            metadata={"asset_dir": "${PTH_3DFUTURE_ASSETS}/chair_1"},
        ),
        UnifiedAssetRecord(
            asset_key="holodeck-longtail::lamp_1",
            asset_id="lamp_1",
            source="holodeck-longtail",
            render_path="${OBJATHOR_ASSETS_BASE_DIR}/assets/lamp_1/lamp_1.pkl.gz",
            bbox_xyz=[0.3, 0.5, 0.3],
            caption="table lamp",
            text_embedding_index=1,
            metadata={"repo_hint": "${MUSE_REPO_ROOT}/metadata"},
        ),
    ]
    write_registry(prefix, manifest, records, np.zeros((2, 4), dtype=np.float32))

    monkeypatch.setenv("PTH_3DFUTURE_ASSETS", "/data/3d_future")
    monkeypatch.setenv("HOLODECK_DATASET_ROOT", "/data/holodeck")
    monkeypatch.setenv("OBJATHOR_ASSETS_BASE_DIR", "/data/objathor")
    monkeypatch.delenv("MUSE_REPO_ROOT", raising=False)

    loaded_manifest, loaded_records, loaded_embeddings = load_registry(prefix)
    assert loaded_manifest is not None
    assert loaded_manifest["holodeck_source"]["holodeck_root"] == "/data/holodeck"
    assert loaded_records[0].render_path == "/data/3d_future/chair_1/raw_model.obj"
    assert loaded_records[0].metadata["asset_dir"] == "/data/3d_future/chair_1"
    assert loaded_records[1].render_path == "/data/objathor/assets/lamp_1/lamp_1.pkl.gz"
    assert loaded_records[1].metadata["repo_hint"] == str(ROOT / "metadata")
    assert loaded_embeddings.shape == (2, 4)



