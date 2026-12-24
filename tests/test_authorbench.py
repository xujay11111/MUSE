from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

from muse.authorbench import (
    EDIT_COMPLEXITY_ORDER,
    ROOM_ORDER,
    TARGET_PER_CELL,
    build_editing_subset,
    build_eval_subset_payload,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = REPO_ROOT / "benchmarks" / "split_prompts"
SCENES_DIR = REPO_ROOT / "benchmarks" / "scenes"


def _load_audit_module():
    script_path = REPO_ROOT / "scripts" / "audit_authorbench.py"
    spec = importlib.util.spec_from_file_location("audit_authorbench", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_case(
    *,
    case_id: str,
    edit_complexity: str,
    room_type: str,
    operation_subtype: str,
    index: int,
) -> dict:
    return {
        "case_id": case_id,
        "edit_complexity": edit_complexity,
        "room_type": room_type,
        "operation_subtype": operation_subtype,
        "initial_scene_id": f"{room_type}_scene_{index % 3}",
        "source": "e2a" if index % 2 == 0 else "imaginarium",
        "scene_complexity": ["S1_simple", "S2_medium", "S3_dense", "S4_extreme"][index % 4],
        "complexity_tier": ["easy", "medium", "hard", "complex"][index % 4],
        "quantity_burden": ["Q0_single_target", "Q1_two_to_three_targets", "Q2_four_plus_targets"][index % 3],
        "goal_checks": [{"kind": "exists"}],
    }


def _make_full_payload(*, construction_count: int = 144) -> dict:
    editing_cases = []
    for edit_complexity in EDIT_COMPLEXITY_ORDER:
        for room_type in ROOM_ORDER:
            for index in range(TARGET_PER_CELL):
                subtype = "scale_simple" if index % 2 == 0 else "replace"
                editing_cases.append(
                    _make_case(
                        case_id=f"{edit_complexity}_{room_type}_{index}",
                        edit_complexity=edit_complexity,
                        room_type=room_type,
                        operation_subtype=subtype,
                        index=index,
                    )
                )
    return {
        "benchmark_name": "authorbench_full",
        "version": "1.0",
        "room_types": ROOM_ORDER,
        "metrics": ["GF", "PR"],
        "construction_cases": [{"case_id": f"construction_{i}"} for i in range(construction_count)],
        "editing_cases": editing_cases,
        "summary": {
            "construction_case_count": construction_count,
            "construction_counts_by_room": {"bedroom": 10},
            "construction_quantity": {"Q0_single_target": construction_count},
        },
    }


def test_build_editing_subset_preserves_cell_quota() -> None:
    subset = build_editing_subset(_make_full_payload()["editing_cases"])
    counts = Counter((case["edit_complexity"], case["room_type"]) for case in subset)

    assert len(subset) == len(EDIT_COMPLEXITY_ORDER) * len(ROOM_ORDER) * TARGET_PER_CELL
    for edit_complexity in EDIT_COMPLEXITY_ORDER:
        for room_type in ROOM_ORDER:
            assert counts[(edit_complexity, room_type)] == TARGET_PER_CELL


def test_build_eval_subset_payload_has_expected_summary() -> None:
    payload = build_eval_subset_payload(
        _make_full_payload(construction_count=144),
        input_file_label="authorbench_full.json",
    )
    assert payload["benchmark_name"] == "authorbench_eval"
    assert payload["version"] == "1.0"
    assert len(payload["construction_cases"]) == 144
    assert len(payload["editing_cases"]) == 240
    assert payload["summary"]["editing_subset_source_file"] == "authorbench_full.json"
    assert payload["summary"]["editing_goal_kind_counts"]["exists"] == 240


def test_authorbench_full_integrity_audit() -> None:
    audit = _load_audit_module()
    errors, summary = audit.run_audit(REPO_ROOT)
    assert errors == [], "AuthorBench validation failed:\n" + "\n".join(errors[:25])
    assert summary["scenes_checked"] == 110
    assert summary["scenes_total_mb"] < 8.0
    assert summary["construction_cases"] == 144
    assert summary["eval_editing_cases"] == 240
    assert summary["eval_living_room_imaginarium_scenes"] >= 10


def test_authorbench_builder_zero_divergence() -> None:
    full_data = json.loads((SPLITS_DIR / "authorbench_full.json").read_text(encoding="utf-8"))
    eval_data = json.loads((SPLITS_DIR / "authorbench_eval.json").read_text(encoding="utf-8"))
    rebuilt = build_eval_subset_payload(
        full_data,
        input_file_label="benchmarks/split_prompts/authorbench_full.json",
    )
    assert [c["case_id"] for c in rebuilt["editing_cases"]] == [
        c["case_id"] for c in eval_data["editing_cases"]
    ]
    assert [c["case_id"] for c in rebuilt["construction_cases"]] == [
        c["case_id"] for c in eval_data["construction_cases"]
    ]


def test_authorbench_schema_and_scene_invariants() -> None:
    eval_data = json.loads((SPLITS_DIR / "authorbench_eval.json").read_text(encoding="utf-8"))
    con_by_id = {c["case_id"]: c for c in eval_data["construction_cases"]}

    assert (REPO_ROOT / "benchmarks/scenes/construction/kitchen_01.json").is_file()
    assert (REPO_ROOT / "benchmarks/scenes/construction/office_01.json").is_file()
    for c in eval_data["construction_cases"]:
        if c["room_type"] in ("kitchen", "office"):
            assert c["initial_scene_path"].startswith("benchmarks/scenes/construction/")
            assert (REPO_ROOT / c["initial_scene_path"]).is_file()

    dual_chair = con_by_id["construct_study_room_study_dual_chair_13"]
    assert "one bookshelf" in dual_chair["prompt"]
    rel_texts = [g["text"] for g in dual_chair["goal_checks"] if g["kind"] == "relation"]
    assert rel_texts == ["lounge chair front_of bookshelf", "floor lamp near lounge chair"]

    goal_kinds = Counter(
        g["kind"] for c in eval_data["editing_cases"] for g in c["goal_checks"]
    )
    assert goal_kinds["absent"] == 0
    assert goal_kinds["uid_absent"] > 0
    assert goal_kinds["max_count_delta"] > 0
    assert goal_kinds["count"] > 0
    assert goal_kinds["position_unchanged"] > 0

    scene_files = list(SCENES_DIR.rglob("*.json"))
    assert len(scene_files) == 110
    for sf in scene_files:
        sc = json.loads(sf.read_text(encoding="utf-8"))
        assert len(sc["walls"]) == 4
        for o in sc["objects"]:
            assert isinstance(o.get("category"), str) and o["category"].strip()
            assert o["category"].lower() != "room_shell"


def test_authorbench_zero_noop_presatisfied_cases() -> None:
    from muse.scorer.matcher import build_case_label_matcher
    from muse.scorer.predicates import PredicateThresholds, check_scene_goals
    from muse.scorer.schema import normalize_scene

    eval_data = json.loads((SPLITS_DIR / "authorbench_eval.json").read_text(encoding="utf-8"))
    thresholds = PredicateThresholds()
    scene_cache: dict[str, dict] = {}
    presatisfied: list[str] = []

    for case in eval_data["editing_cases"]:
        rel_path = case["initial_scene_path"]
        if rel_path not in scene_cache:
            scene_cache[rel_path] = normalize_scene(
                json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
            )
        norm_scene = scene_cache[rel_path]
        result = check_scene_goals(
            norm_scene,
            case["goal_checks"],
            initial_scene=norm_scene,
            preserve_checks=case.get("preserve_checks", []),
            target_objects=case.get("target_objects", []),
            label_matcher=build_case_label_matcher(case),
            thresholds=thresholds,
            y_convention="bottom",
            case_id=case["case_id"],
            subset="editing",
        )
        if result.get("strict_success"):
            presatisfied.append(case["case_id"])

    assert presatisfied == [], f"Pre-satisfied no-op editing cases found: {presatisfied}"
