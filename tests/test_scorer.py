"""Comprehensive unit and regression tests for the standalone ``muse.scorer`` package."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from muse.scorer import (
    AuthorBenchScorer,
    CaseAwareLabelMatcher,
    PredicateThresholds,
    ScorerConfig,
    build_footprint,
    check_scene_goals,
    collect_scene_object_views,
    direction_relation_holds,
    evaluate_case,
    evaluate_physics,
    extract_room_context,
    extract_yaw,
    geometry_unchanged,
    linear_sum_assignment_min_cost,
    normalize_scene,
    obb_boxes_collide,
    obb_corners_3d,
    obb_is_oob,
    rotation_l1_delta,
    summarize_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORER_PKG_DIR = REPO_ROOT / "src" / "muse" / "scorer"
CLI_SCRIPT = REPO_ROOT / "scripts" / "score_authorbench.py"


def _quat_from_yaw(yaw: float) -> list[float]:
    return [0.0, math.sin(yaw * 0.5), 0.0, math.cos(yaw * 0.5)]


def _rect_room(width: float = 6.0, depth: float = 6.0, height: float = 2.8) -> dict[str, Any]:
    hx, hz = width * 0.5, depth * 0.5
    return {
        "bounds_bottom": [
            [-hx, 0.0, -hz],
            [hx, 0.0, -hz],
            [hx, 0.0, hz],
            [-hx, 0.0, hz],
        ],
        "bounds_top": [
            [-hx, height, -hz],
            [hx, height, -hz],
            [hx, height, hz],
            [-hx, height, hz],
        ],
    }


def _obj(
    uid: str,
    desc: str,
    pos: list[float],
    size: list[float],
    yaw: float = 0.0,
    rot: list[float] | None = None,
    category: str = "",
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "uid": uid,
        "desc": desc,
        "pos": list(pos),
        "size": list(size),
        "rot": list(rot) if rot is not None else _quat_from_yaw(yaw),
    }
    if category:
        item["category"] = category
    return item


# ---------------------------------------------------------------------------
# 1. Zero VIGA_agent Dependency Guarantee
# ---------------------------------------------------------------------------


def test_zero_viga_agent_imports() -> None:
    files = [*sorted(SCORER_PKG_DIR.rglob("*.py")), CLI_SCRIPT]
    assert files, "Expected scorer source files to exist"
    for py_file in files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("VIGA_agent"), f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("VIGA_agent"), f"{py_file} imports from {module}"


# ---------------------------------------------------------------------------
# 2. Schema & Coordinate Normalization (LayoutVLM, Holodeck, Missing Scenes)
# ---------------------------------------------------------------------------


def test_layoutvlm_floor_polygon_and_walls_room_context() -> None:
    scene = {
        "room_type": "bedroom",
        "floor": {
            "id": "floor",
            "polygon": [
                [-3.0, 0.0, -3.0],
                [3.0, 0.0, -3.0],
                [3.0, 0.0, 3.0],
                [-3.0, 0.0, 3.0],
            ],
        },
        "walls": [
            {"id": "wall_0", "direction": "south", "segment": [[-3.0, -3.0], [3.0, -3.0]], "height": 2.6},
            {"id": "wall_1", "direction": "east", "segment": [[3.0, -3.0], [3.0, 3.0]], "height": 2.6},
            {"id": "wall_2", "direction": "north", "segment": [[3.0, 3.0], [-3.0, 3.0]], "height": 2.6},
            {"id": "wall_3", "direction": "west", "segment": [[-3.0, 3.0], [-3.0, -3.0]], "height": 2.6},
        ],
        "objects": [
            # Dresser against west wall (x = -3.0), size_x = 0.6 -> center_x = -2.65 -> dist = 0.05m
            _obj("dresser_1", "wooden dresser", [-2.65, 0.0, 0.0], [0.6, 0.9, 1.2]),
        ],
    }
    room = extract_room_context(scene)
    assert room is not None
    assert room.source_format == "floor_polygon_walls"
    assert room.ceiling_synthesized is False
    assert math.isclose(room.min_y, 0.0)
    assert math.isclose(room.max_y, 2.6)
    assert len(room.walls) == 4

    case = {
        "case_id": "layoutvlm_wall_test",
        "task_type": "construction",
        "goal_checks": [
            {
                "id": "g01",
                "kind": "wall",
                "predicate": "against_wall",
                "subject_keyword": "dresser",
                "wall_direction": "west",
            }
        ],
    }
    res = evaluate_case(case, scene)
    assert res["valid"] is True
    assert res["physics_available"] is True
    assert res["strict_success"] is True
    assert res["OB"] == 0
    assert res["CN"] == 0


def test_holodeck_bounds_bottom_only_and_center_y_normalization() -> None:
    # Holodeck exports bounds_bottom WITHOUT bounds_top and center-Y positions + Euler rot.
    scene = {
        "room_type": "bedroom",
        "room_envelope": {
            "bounds_bottom": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 5.0],
                [5.0, 0.0, 5.0],
                [5.0, 0.0, 0.0],
            ]
        },
        "objects": [
            # Table height = 0.80 -> center-Y = 0.40 (bottom=0.0, top=0.80)
            _obj("table_1", "nightstand", [2.5, 0.40, 2.5], [0.6, 0.80, 0.6], rot=[0.0, 0.0, 0.0]),
            # Lamp height = 0.40 sitting on table top (0.80) -> center-Y = 1.00 (bottom=0.80, top=1.20)
            _obj("lamp_1", "table lamp", [2.5, 1.00, 2.5], [0.25, 0.40, 0.25], rot=[0.0, 0.0, 0.0]),
        ],
    }
    room = extract_room_context(scene)
    assert room is not None
    assert room.source_format == "bounds_bottom_default_ceiling"
    assert room.ceiling_synthesized is True
    assert math.isclose(room.max_y, 2.8)

    # Under y_convention="center", lamp rests cleanly on nightstand with zero OOB/collision.
    case = {
        "case_id": "holodeck_support_test",
        "task_type": "construction",
        "goal_checks": [
            {
                "id": "g01",
                "kind": "support",
                "predicate": "on_top_of",
                "subject_keyword": "table lamp",
                "support_keyword": "nightstand",
            }
        ],
    }
    res_center = evaluate_case(case, scene, config=ScorerConfig(y_convention="center"))
    assert res_center["valid"] is True
    assert res_center["physics_available"] is True
    assert res_center["strict_success"] is True
    assert res_center["OB"] == 0
    assert res_center["CN"] == 0

    # Verify normalized views have bottom_y == 0.0 and 0.80 respectively.
    views = {v.uid: v for v in collect_scene_object_views(scene, y_convention="center")}
    assert math.isclose(views["table_1"].bottom_y, 0.0, abs_tol=1e-6)
    assert math.isclose(views["table_1"].top_y, 0.80, abs_tol=1e-6)
    assert math.isclose(views["lamp_1"].bottom_y, 0.80, abs_tol=1e-6)


def test_missing_scene_and_missing_room_geometry_marked_invalid_not_zero_physics() -> None:
    case = {
        "case_id": "missing_scene_case",
        "task_type": "construction",
        "goal_checks": [{"id": "g01", "kind": "exists", "keyword": "bed"}],
    }
    res_missing = evaluate_case(case, None)
    assert res_missing["valid"] is False
    assert res_missing["physics_available"] is False
    assert res_missing["invalid_reason"] == "missing_predicted_scene"
    assert res_missing["OB"] is None
    assert res_missing["CN"] is None
    assert res_missing["strict_success"] is False

    # Scene present with objects, but NO room_envelope / floor / walls.
    scene_no_room = {
        "objects": [_obj("bed_1", "bed", [0.0, 0.0, 0.0], [2.0, 0.8, 2.0])],
    }
    res_no_room = evaluate_case(case, scene_no_room)
    assert res_no_room["valid"] is False
    assert res_no_room["physics_available"] is False
    assert res_no_room["invalid_reason"] == "missing_room_geometry"
    assert res_no_room["OB"] is None
    assert res_no_room["CN"] is None

    summary = summarize_results([res_missing, res_no_room], method_label="broken_baseline")
    assert summary["overall"]["invalid_case_count"] == 2
    assert summary["overall"]["valid_case_count"] == 0
    assert summary["overall"]["OB_all"] is None
    assert summary["overall"]["CN_all"] is None
    assert len(summary["invalid_cases"]) == 2


# ---------------------------------------------------------------------------
# 3. Predicate Bug Fixes
# ---------------------------------------------------------------------------


def test_max_count_delta_and_extra_chair_incremental_forbid() -> None:
    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("c1", "dining chair", [-1.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("c2", "wooden chair", [1.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
        ],
    }
    # Final scene keeps the exact 2 initial chairs (no new chairs added).
    final_ok = {
        "room_envelope": _rect_room(),
        "objects": list(initial_scene["objects"]),
    }
    # Final scene illegally adds a 3rd chair.
    final_bad = {
        "room_envelope": _rect_room(),
        "objects": [
            *initial_scene["objects"],
            _obj("c3", "modern chair", [0.0, 0.0, 1.0], [0.5, 0.9, 0.5]),
        ],
    }

    checks = [
        {"id": "g01", "kind": "max_count_delta", "keyword": "chair", "max_delta": 0},
        {"id": "g02", "kind": "absent", "keyword": "extra chair"},
        {"id": "g03", "kind": "absent", "keyword": "additional chair"},
    ]
    res_ok = check_scene_goals(final_ok, checks, initial_scene=initial_scene, subset="editing")
    assert res_ok["strict_success"] is True
    assert all(r["passed"] for r in res_ok["goal_results"])

    res_bad = check_scene_goals(final_bad, checks, initial_scene=initial_scene, subset="editing")
    assert res_bad["strict_success"] is False
    assert all(not r["passed"] for r in res_bad["goal_results"])


def test_uid_absent_and_target_uid_on_absent_preserves_other_instances() -> None:
    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("plant_remove", "large potted plant", [-2.0, 0.0, 0.0], [0.6, 1.2, 0.6]),
            _obj("plant_keep_1", "potted plant", [1.0, 0.0, 0.0], [0.4, 0.8, 0.4]),
            _obj("plant_keep_2", "small potted plant", [2.0, 0.0, 1.0], [0.3, 0.5, 0.3]),
        ],
    }
    final_removed = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("plant_keep_1", "potted plant", [1.0, 0.0, 0.0], [0.4, 0.8, 0.4]),
            _obj("plant_keep_2", "small potted plant", [2.0, 0.0, 1.0], [0.3, 0.5, 0.3]),
        ],
    }
    checks = [
        {"id": "g01", "kind": "uid_absent", "target_uid": "plant_remove", "keyword": "large potted plant"},
        {"id": "g02", "kind": "absent", "target_uid": "plant_remove", "keyword": "large potted plant"},
    ]
    preserve = [
        {"id": "p01", "uid": "plant_keep_1", "keyword": "potted plant", "attributes": ["exists", "geometry"]},
        {"id": "p02", "uid": "plant_keep_2", "keyword": "small potted plant", "attributes": ["exists", "geometry"]},
    ]
    res_ok = check_scene_goals(
        final_removed, checks, initial_scene=initial_scene, preserve_checks=preserve, subset="editing"
    )
    assert res_ok["strict_success"] is True
    assert res_ok["PR"] == 1.0
    assert res_ok["joint_edit_success"] is True

    # If target_uid was NOT removed, both checks fail.
    res_fail = check_scene_goals(
        initial_scene, checks, initial_scene=initial_scene, preserve_checks=preserve, subset="editing"
    )
    assert res_fail["strict_success"] is False
    assert all(not r["passed"] for r in res_fail["goal_results"])


def test_position_unchanged_predicate() -> None:
    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [_obj("table_1", "coffee table", [0.5, 0.0, 0.5], [1.0, 0.5, 0.6])],
    }
    # Scaled by 1.2x on XZ, same center within 0.05m -> passes both scale & position_unchanged.
    final_ok = {
        "room_envelope": _rect_room(),
        "objects": [_obj("table_1", "coffee table", [0.54, 0.0, 0.52], [1.2, 0.5, 0.72])],
    }
    # Displaced by 0.40m -> fails position_unchanged.
    final_moved = {
        "room_envelope": _rect_room(),
        "objects": [_obj("table_1", "coffee table", [0.90, 0.0, 0.50], [1.2, 0.5, 0.72])],
    }
    checks = [
        {
            "id": "g01",
            "kind": "scale",
            "subject_uid": "table_1",
            "subject_keyword": "coffee table",
            "baseline_size": [1.0, 0.5, 0.6],
            "axes": ["x", "z"],
            "scale_ratio_target": 1.2,
            "scale_ratio_tolerance": 0.08,
        },
        {
            "id": "g02",
            "kind": "position_unchanged",
            "target_uid": "table_1",
            "tolerance": 0.15,
        },
    ]
    res_ok = check_scene_goals(final_ok, checks, initial_scene=initial_scene, subset="editing")
    assert res_ok["strict_success"] is True

    res_moved = check_scene_goals(final_moved, checks, initial_scene=initial_scene, subset="editing")
    assert res_moved["goal_results"][0]["passed"] is True
    assert res_moved["goal_results"][1]["passed"] is False
    assert res_moved["strict_success"] is False


def test_scale_and_rotate_use_case_aware_label_matcher_and_symmetry() -> None:
    # Scene uses taxonomy alias "armchair" for "accent chair" and "bedside table" for "nightstand",
    # and regenerated UIDs (so UID lookup misses and CaseAwareLabelMatcher MUST be used).
    scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("regen_1", "armchair", [0.0, 0.0, 0.0], [0.96, 0.96, 0.96], yaw=0.0),
            _obj("regen_2", "bedside table", [0.0, 0.0, 2.0], [0.5, 0.6, 0.5], yaw=0.0),
            # Round coffee table rotated 178 deg off desired yaw (0 deg -> pointing +Z toward nightstand)
            _obj(
                "regen_3",
                "Round wooden coffee table",
                [0.0, 0.0, -1.5],
                [1.0, 0.45, 1.0],
                yaw=math.radians(178.0),
            ),
            # Directional dining chair rotated 180 deg away from nightstand (must FAIL)
            _obj(
                "regen_4",
                "dining chair",
                [1.0, 0.0, 0.0],
                [0.5, 0.9, 0.5],
                yaw=math.atan2(-1.0, 2.0) + math.pi,
            ),
        ],
    }
    case = {
        "case_id": "scale_rotate_matcher_sym",
        "task_type": "editing",
        "goal_checks": [
            {
                "id": "g01",
                "kind": "scale",
                "subject_uid": "missing_orig_uid",
                "subject_keyword": "accent chair",
                "baseline_size": [0.8, 0.8, 0.8],
                "axes": ["x", "y", "z"],
                "scale_ratio_target": 1.2,
            },
            {
                "id": "g02",
                "kind": "rotate",
                "mode": "face_object",
                "subject_uid": "missing_orig_uid",
                "subject_keyword": "accent chair",
                "reference_uid": "missing_ref_uid",
                "reference_keyword": "nightstand",
            },
            {
                "id": "g03",
                "kind": "rotate",
                "mode": "face_object",
                "subject_uid": "regen_3",
                "subject_keyword": "Round wooden coffee table",
                "reference_uid": "regen_2",
                "reference_keyword": "nightstand",
                # auto 180-deg symmetry for round coffee table -> 178 deg -> 2 deg err -> PASS
            },
            {
                "id": "g04",
                "kind": "rotate",
                "mode": "face_object",
                "subject_uid": "regen_4",
                "subject_keyword": "dining chair",
                "reference_uid": "regen_2",
                "reference_keyword": "nightstand",
                # directional chair facing 180 deg away -> MUST FAIL
            },
            {
                "id": "g05",
                "kind": "rotate",
                "mode": "face_object",
                "subject_uid": "regen_4",
                "subject_keyword": "dining chair",
                "reference_uid": "regen_2",
                "reference_keyword": "nightstand",
                "allow_180_symmetry": True,
                # explicit allow_180_symmetry=True overrides directional default -> PASS
            },
        ],
    }
    res = evaluate_case(case, scene)
    passed_map = {g["id"]: g["passed"] for g in res["goal_results"]}
    assert passed_map == {
        "g01": True,
        "g02": True,
        "g03": True,
        "g04": False,
        "g05": True,
    }


def test_build_footprint_positive_yaw_matches_forward_and_obb() -> None:
    # Non-square object longer along local Z (size_x=1.0, size_z=2.0), rotated +45 deg.
    yaw = math.pi / 4.0
    cx, cz = 1.0, -0.5
    sx, sz = 1.0, 2.0
    fp = build_footprint(cx, cz, sx, sz, yaw)
    # Local corners order: (-hx,-hz), (-hx,+hz), (+hx,+hz), (+hx,-hz).
    # Midpoint of front edge (indices 1 and 2) is local (0, +half_z) -> must point along (sin(yaw), cos(yaw))!
    front_mid_x = 0.5 * (fp[1][0] + fp[2][0])
    front_mid_z = 0.5 * (fp[1][1] + fp[2][1])
    expected_front_x = cx + (sz * 0.5) * math.sin(yaw)
    expected_front_z = cz + (sz * 0.5) * math.cos(yaw)
    assert math.isclose(front_mid_x, expected_front_x, abs_tol=1e-9)
    assert math.isclose(front_mid_z, expected_front_z, abs_tol=1e-9)

    # Verify exact agreement with 3D OBB corners computed from quaternion rotation matrix.
    scene = {
        "room_envelope": _rect_room(),
        "objects": [_obj("box_1", "table", [cx, 0.0, cz], [sx, 0.8, sz], yaw=yaw)],
    }
    view = collect_scene_object_views(scene)[0]
    assert math.isclose(extract_yaw(view.raw_rot), yaw, abs_tol=1e-9)
    corners_3d = obb_corners_3d(view)
    bottom_4_xz = [(float(corners_3d[i, 0]), float(corners_3d[i, 2])) for i in range(4)]
    for (fx, fz), (ox, oz) in zip(view.footprint, bottom_4_xz):
        assert math.isclose(fx, ox, abs_tol=1e-9)
        assert math.isclose(fz, oz, abs_tol=1e-9)


def test_zone_goal_finds_minimum_radius_subset_not_greedy_first() -> None:
    scene = {
        "room_envelope": _rect_room(10.0, 10.0),
        "objects": [
            # chair_a sorts FIRST alphabetically and is far away (would break greedy matches[0]!)
            _obj("chair_a_far", "chair", [4.5, 0.0, 4.5], [0.5, 0.9, 0.5]),
            _obj("chair_z_near", "chair", [0.4, 0.0, 0.1], [0.5, 0.9, 0.5]),
            _obj("desk_1", "desk", [0.0, 0.0, 0.0], [1.2, 0.75, 0.6]),
            _obj("lamp_1", "desk lamp", [0.1, 0.75, 0.0], [0.2, 0.4, 0.2]),
        ],
    }
    checks = [
        {
            "id": "g01",
            "kind": "zone",
            "zone_name": "study area",
            "member_keywords": ["desk", "chair", "desk lamp"],
            "min_member_count": 3,
            "max_radius": 1.0,
        }
    ]
    res = check_scene_goals(scene, checks)
    assert res["strict_success"] is True
    matched_uids = {m["uid"] for m in res["goal_results"][0]["evidence"]["matched_members"]}
    assert matched_uids == {"desk_1", "chair_z_near", "lamp_1"}


def test_direction_relation_enforces_45_degree_cone_and_distance_bound() -> None:
    # Target at origin facing +Z (yaw = 0 -> forward=(0,1), right=(1,0)).
    scene = {
        "room_envelope": _rect_room(20.0, 20.0),
        "objects": [
            _obj("bed", "bed", [0.0, 0.0, 0.0], [2.0, 0.6, 2.0], yaw=0.0),
            # Slightly to the right (+0.3) but mostly in front (+2.0) -> outside 45° cone for right_of!
            _obj("lamp_offaxis", "lamp", [0.3, 0.0, 2.0], [0.3, 1.4, 0.3]),
            # Clearly right_of inside 45° cone (+1.5, +0.2)
            _obj("nightstand_ok", "nightstand", [1.5, 0.0, 0.2], [0.5, 0.6, 0.5]),
            # In right_of 45° cone, but 8.0m away (exceeds max_distance bound)
            _obj("dresser_far", "dresser", [8.0, 0.0, 0.0], [1.0, 0.9, 0.5]),
        ],
    }
    views = {v.uid: v for v in collect_scene_object_views(scene)}
    assert direction_relation_holds("right_of", views["lamp_offaxis"], views["bed"], 0.10) is False
    assert direction_relation_holds("front_of", views["lamp_offaxis"], views["bed"], 0.10) is True
    assert direction_relation_holds("right_of", views["nightstand_ok"], views["bed"], 0.10, max_distance=4.0) is True
    assert direction_relation_holds("right_of", views["dresser_far"], views["bed"], 0.10, max_distance=5.0) is False


def test_case_aware_label_matcher_does_not_early_return_hide_richer_matches() -> None:
    scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("c1", "chair", [0.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("c2", "wooden dining chair", [1.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("c3", "modern velvet armchair", [2.0, 0.0, 0.0], [0.8, 0.9, 0.8]),
        ],
    }
    views = collect_scene_object_views(scene)

    # When case only mentions "chair", ALL three chairs must be returned (no early return!).
    matcher_generic = CaseAwareLabelMatcher(labels=["chair"])
    matched_uids = {obj.uid for obj in matcher_generic.match("chair", views)}
    assert matched_uids == {"c1", "c2", "c3"}

    # When case distinguishes "accent chair" separately from "chair", "chair" still returns both
    # "chair" and "wooden dining chair" while excluding the dedicated "armchair" (accent_chair).
    matcher_split = CaseAwareLabelMatcher(labels=["chair", "accent chair"])
    chair_uids = {obj.uid for obj in matcher_split.match("chair", views)}
    accent_uids = {obj.uid for obj in matcher_split.match("accent chair", views)}
    assert chair_uids == {"c1", "c2"}
    assert accent_uids == {"c3"}


def test_matcher_prevents_head_noun_modifier_false_positives() -> None:
    scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("d1", "writing desk", [0.0, 0.0, 0.0], [1.2, 0.75, 0.6]),
            _obj("l1", "desk lamp", [0.1, 0.75, 0.0], [0.2, 0.4, 0.2]),
            _obj("t1", "coffee table", [1.5, 0.0, 0.0], [1.0, 0.45, 0.6]),
            _obj("l2", "table lamp", [1.5, 0.45, 0.0], [0.2, 0.4, 0.2]),
        ],
    }
    views = collect_scene_object_views(scene)
    matcher = CaseAwareLabelMatcher(labels=["desk", "desk lamp", "table", "table lamp"])
    assert {obj.uid for obj in matcher.match("desk", views)} == {"d1"}
    assert {obj.uid for obj in matcher.match("desk lamp", views)} == {"l1"}
    assert {obj.uid for obj in matcher.match("table", views)} == {"t1"}
    assert {obj.uid for obj in matcher.match("table lamp", views)} == {"l2"}


def test_grouped_scene_and_room_shell_exclusion() -> None:
    grouped_scene = {
        "room_type": "study_room",
        "room_envelope": _rect_room(),
        "groups": [
            {
                "group_name": "main",
                "objects": [
                    _obj("room_shell", "room_shell", [0.0, 0.0, 0.0], [6.0, 2.8, 6.0], category="room_shell"),
                    _obj("desk_1", "writing desk", [0.0, 0.0, 0.0], [1.2, 0.75, 0.6]),
                ],
            }
        ],
    }
    phys = evaluate_physics(grouped_scene)
    assert phys.available is True
    assert phys.num_objects == 1
    assert phys.num_colliding_pairs == 0
    assert phys.num_oob_objects == 0


def test_deterministic_thresholds_no_silent_needs_llm_dead_zone() -> None:
    # Wall at x = -3.0; dresser width = 0.6 -> half_x = 0.3
    # At center_x = -2.51, distance to west wall = 0.19m <= 0.20m -> satisfied!
    # At center_x = -2.47, distance to west wall = 0.23m > 0.20m -> unsatisfied (NOT "unknown")!
    check = [
        {
            "id": "g01",
            "kind": "wall",
            "predicate": "against_wall",
            "subject_keyword": "dresser",
            "wall_direction": "west",
        }
    ]
    scene_pass = {
        "room_envelope": _rect_room(),
        "objects": [_obj("d1", "dresser", [-2.51, 0.0, 0.0], [0.6, 0.9, 1.0])],
    }
    scene_fail = {
        "room_envelope": _rect_room(),
        "objects": [_obj("d1", "dresser", [-2.47, 0.0, 0.0], [0.6, 0.9, 1.0])],
    }
    res_pass = check_scene_goals(scene_pass, check)
    res_fail = check_scene_goals(scene_fail, check)
    assert res_pass["goal_results"][0]["status"] == "satisfied"
    assert res_pass["goal_results"][0]["final_source"] == "deterministic"
    assert res_fail["goal_results"][0]["status"] == "unsatisfied"
    assert res_fail["goal_results"][0]["final_source"] == "deterministic"


def test_geometry_unchanged_quaternion_antipodal_equivalence() -> None:
    q = [0.1, 0.5, -0.2, 0.8366600265]
    neg_q = [-v for v in q]
    before = {"pos": [1.0, 0.0, 2.0], "size": [1.0, 0.8, 0.6], "rot": q}
    after = {"pos": [1.01, 0.0, 2.01], "size": [1.0, 0.8, 0.6], "rot": neg_q}

    assert math.isclose(rotation_l1_delta(q, neg_q), 0.0, abs_tol=1e-6)
    assert geometry_unchanged(before, after) is True

    # Genuine 90-degree yaw change must fail.
    rotated_90 = {"pos": [1.0, 0.0, 2.0], "size": [1.0, 0.8, 0.6], "rot": _quat_from_yaw(math.pi / 2.0)}
    assert geometry_unchanged(
        {"pos": [1.0, 0.0, 2.0], "size": [1.0, 0.8, 0.6], "rot": _quat_from_yaw(0.0)},
        rotated_90,
    ) is False


# ---------------------------------------------------------------------------
# 4. Fair OBB Physics, Clamped Deltas, Joint Edit Success, Hungarian Fallback
# ---------------------------------------------------------------------------


def test_oriented_3d_obb_collision_avoids_aabb_false_positives() -> None:
    # Two long thin sofas (2.4 x 0.8 x 0.6) rotated 45 deg, placed parallel with a clear 0.35m gap
    # perpendicular to their long axis. Their world AABBs overlap significantly, but OBBs do NOT!
    yaw = math.pi / 4.0
    # Perpendicular unit vector to local X-axis rotated by +yaw: local Z maps to (sin(yaw), cos(yaw))
    sep = 0.6 + 0.35  # 0.95m center separation along perpendicular axis (> 0.6m thickness)
    dx = sep * math.sin(yaw)
    dz = sep * math.cos(yaw)
    scene_separated = {
        "room_envelope": _rect_room(10.0, 10.0),
        "objects": [
            _obj("sofa_a", "sofa", [0.0, 0.0, 0.0], [2.4, 0.8, 0.6], yaw=yaw),
            _obj("sofa_b", "sofa", [dx, 0.0, dz], [2.4, 0.8, 0.6], yaw=yaw),
        ],
    }
    views_sep = collect_scene_object_views(scene_separated)
    # Sanity check: AABBs DO overlap!
    assert views_sep[0].aabb_max_x > views_sep[1].aabb_min_x
    assert views_sep[0].aabb_max_z > views_sep[1].aabb_min_z
    # Exact 3D OBB SAT reports 0 collisions!
    assert obb_boxes_collide(views_sep[0], views_sep[1]) is False
    phys_sep = evaluate_physics(scene_separated)
    assert phys_sep.available is True
    assert phys_sep.collision_mode == "obb"
    assert phys_sep.proxy_rate == 1.0
    assert phys_sep.num_colliding_pairs == 0
    assert phys_sep.num_oob_objects == 0

    # Push sofa_b closer so they truly overlap by 0.20m -> MUST report 1 collision!
    sep_overlap = 0.6 - 0.20
    scene_colliding = {
        "room_envelope": _rect_room(10.0, 10.0),
        "objects": [
            _obj("sofa_a", "sofa", [0.0, 0.0, 0.0], [2.4, 0.8, 0.6], yaw=yaw),
            _obj("sofa_b", "sofa", [sep_overlap * math.sin(yaw), 0.0, sep_overlap * math.cos(yaw)], [2.4, 0.8, 0.6], yaw=yaw),
        ],
    }
    phys_col = evaluate_physics(scene_colliding)
    assert phys_col.num_colliding_pairs == 1
    assert phys_col.colliding_pairs == [("sofa_a", "sofa_b")]


def test_obb_oob_on_l_shaped_polygon_room() -> None:
    # L-shaped room polygon missing the top-right quadrant (x > 0 and z > 0).
    l_room = {
        "floor": {
            "polygon": [
                [-3.0, 0.0, -3.0],
                [3.0, 0.0, -3.0],
                [3.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 3.0],
                [-3.0, 0.0, 3.0],
            ]
        },
        "objects": [
            _obj("inside_obj", "chair", [-1.5, 0.0, 1.5], [0.6, 0.9, 0.6]),
            _obj("outside_notch_obj", "chair", [1.5, 0.0, 1.5], [0.6, 0.9, 0.6]),
        ],
    }
    phys = evaluate_physics(l_room)
    assert phys.available is True
    assert phys.num_oob_objects == 1
    assert phys.oob_uids == ["outside_notch_obj"]


def test_clamped_non_negative_editing_physics_deltas_and_raw_final_reporting() -> None:
    # Initial scene has 2 OOB objects and 1 colliding pair.
    initial_scene = {
        "room_envelope": _rect_room(4.0, 4.0),
        "objects": [
            _obj("oob_1", "chair", [3.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("oob_2", "chair", [-3.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("col_a", "table", [0.0, 0.0, 0.0], [1.0, 0.8, 1.0]),
            _obj("col_b", "stool", [0.2, 0.0, 0.0], [0.5, 0.5, 0.5]),
        ],
    }
    # Case 1: Edit deletes oob_1 and col_b -> fewer issues than initial!
    # Must clamp introduced_oob=0, introduced_col=0 (NEVER negative!) while reporting raw final_oob=1, final_col=0.
    final_cleaner = {
        "room_envelope": _rect_room(4.0, 4.0),
        "objects": [
            _obj("oob_2", "chair", [-3.0, 0.0, 0.0], [0.5, 0.9, 0.5]),
            _obj("col_a", "table", [0.0, 0.0, 0.0], [1.0, 0.8, 1.0]),
        ],
    }
    case = {
        "case_id": "edit_clamp_test",
        "task_type": "editing",
        "goal_checks": [{"id": "g01", "kind": "uid_absent", "target_uid": "oob_1"}],
    }
    res_clean = evaluate_case(case, final_cleaner, initial_scene=initial_scene)
    assert res_clean["initial_oob"] == 2
    assert res_clean["initial_col"] == 1
    assert res_clean["final_oob"] == 1
    assert res_clean["final_col"] == 0
    assert res_clean["introduced_oob"] == 0
    assert res_clean["introduced_col"] == 0
    assert res_clean["OB"] == 0
    assert res_clean["CN"] == 0

    # Case 2: Edit introduces an extra colliding object -> introduced_col == 2 (3 - 1).
    final_worse = {
        "room_envelope": _rect_room(4.0, 4.0),
        "objects": [
            *initial_scene["objects"],
            _obj("col_c", "lamp", [0.1, 0.0, 0.0], [0.4, 0.6, 0.4]),
        ],
    }
    res_worse = evaluate_case(case, final_worse, initial_scene=initial_scene)
    assert res_worse["final_col"] == 3
    assert res_worse["introduced_col"] == 2
    assert res_worse["CN"] == 2


def test_noop_baseline_cannot_game_joint_edit_success() -> None:
    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("sofa_1", "sofa", [0.0, 0.0, 0.0], [2.0, 0.9, 0.9]),
            _obj("lamp_1", "floor lamp", [-2.0, 0.0, -2.0], [0.4, 1.6, 0.4]),
        ],
    }
    case = {
        "case_id": "noop_test",
        "task_type": "editing",
        "goal_checks": [{"id": "g01", "kind": "exists", "keyword": "coffee table"}],
        "preserve_checks": [
            {"id": "p01", "uid": "sofa_1", "keyword": "sofa", "attributes": ["exists", "geometry"]},
            {"id": "p02", "uid": "lamp_1", "keyword": "floor lamp", "attributes": ["exists", "geometry"]},
        ],
        "target_objects": [],
    }
    # Literal no-op: final_scene == initial_scene -> PR=1.0, UCR=0.0, but All-Goal=False -> joint_edit_success=False!
    res_noop = evaluate_case(case, initial_scene, initial_scene=initial_scene)
    assert res_noop["PR"] == 1.0
    assert res_noop["UCR"] == 0.0
    assert res_noop["strict_success"] is False
    assert res_noop["joint_edit_success"] is False

    # Valid edit adding the coffee table without touching sofa_1 or lamp_1 -> joint_edit_success=True!
    final_good = {
        "room_envelope": _rect_room(),
        "objects": [
            *initial_scene["objects"],
            _obj("ct_1", "coffee table", [0.0, 0.0, 1.3], [1.0, 0.45, 0.6]),
        ],
    }
    res_good = evaluate_case(case, final_good, initial_scene=initial_scene)
    assert res_good["PR"] == 1.0
    assert res_good["UCR"] == 0.0
    assert res_good["strict_success"] is True
    assert res_good["joint_edit_success"] is True


def test_hcs_includes_scale_and_rotate_predicates() -> None:
    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("table_1", "coffee table", [0.0, 0.0, 0.0], [1.0, 0.5, 0.6], yaw=0.0),
            _obj("chair_1", "dining chair", [0.0, 0.0, 1.5], [0.5, 0.9, 0.5], yaw=0.0),
        ],
    }
    scale_case = {
        "case_id": "noop_scale_hcs",
        "task_type": "editing",
        "goal_checks": [
            {
                "id": "g01",
                "kind": "scale",
                "subject_uid": "table_1",
                "subject_keyword": "coffee table",
                "baseline_size": [1.0, 0.5, 0.6],
                "axes": ["x", "y", "z"],
                "scale_ratio_target": 1.2,
                "scale_ratio_tolerance": 0.08,
            },
            {
                "id": "g02",
                "kind": "position_unchanged",
                "target_uid": "table_1",
                "tolerance": 0.15,
            },
        ],
    }
    # No-op: g01 (scale) FAILS, g02 (position_unchanged) PASSES -> HCS must be 0.5 (< 1.0), NOT 1.0!
    res_scale_noop = evaluate_case(scale_case, initial_scene, initial_scene=initial_scene)
    assert res_scale_noop["goal_results"][0]["passed"] is False
    assert res_scale_noop["goal_results"][1]["passed"] is True
    assert res_scale_noop["HCS"] is not None
    assert res_scale_noop["HCS"] == 0.5
    assert res_scale_noop["HCS"] < 1.0

    # Rotate case: chair_1 at (0, 1.5) facing +Z (yaw=0) while table_1 is at (0, 0) (desired yaw=pi).
    rotate_case = {
        "case_id": "noop_rotate_hcs",
        "task_type": "editing",
        "goal_checks": [
            {
                "id": "g01",
                "kind": "rotate",
                "mode": "face_object",
                "subject_uid": "chair_1",
                "subject_keyword": "dining chair",
                "reference_uid": "table_1",
                "reference_keyword": "coffee table",
            }
        ],
    }
    res_rot_noop = evaluate_case(rotate_case, initial_scene, initial_scene=initial_scene)
    assert res_rot_noop["goal_results"][0]["passed"] is False
    assert res_rot_noop["HCS"] == 0.0

    rotated_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("table_1", "coffee table", [0.0, 0.0, 0.0], [1.0, 0.5, 0.6], yaw=0.0),
            _obj("chair_1", "dining chair", [0.0, 0.0, 1.5], [0.5, 0.9, 0.5], yaw=math.pi),
        ],
    }
    res_rot_pass = evaluate_case(rotate_case, rotated_scene, initial_scene=initial_scene)
    assert res_rot_pass["goal_results"][0]["passed"] is True
    assert res_rot_pass["HCS"] == 1.0


def test_hungarian_geometric_fallback_for_regenerated_uids() -> None:
    # Direct unit test of rectangular Kuhn-Munkres solver.
    cost = np.array([[10.0, 1.0, 5.0], [2.0, 8.0, 9.0]])
    rows, cols = linear_sum_assignment_min_cost(cost)
    assert (rows, cols) == ([0, 1], [1, 0])

    initial_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("orig_sofa", "sofa", [0.0, 0.0, 0.0], [2.0, 0.9, 0.9]),
            _obj("orig_lamp", "floor lamp", [-2.0, 0.0, -2.0], [0.4, 1.6, 0.4]),
        ],
    }
    # Baseline regenerates all UIDs while faithfully preserving sofa & lamp and adding coffee table.
    final_regen = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("new_0", "sofa", [0.02, 0.0, -0.01], [2.0, 0.9, 0.9]),
            _obj("new_1", "floor lamp", [-1.99, 0.0, -2.01], [0.4, 1.6, 0.4]),
            _obj("new_2", "coffee table", [0.0, 0.0, 1.4], [1.0, 0.45, 0.6]),
        ],
    }
    case = {
        "case_id": "regen_uid_case",
        "task_type": "editing",
        "goal_checks": [{"id": "g01", "kind": "exists", "keyword": "coffee table"}],
        "preserve_checks": [
            {"id": "p01", "uid": "orig_sofa", "keyword": "sofa", "attributes": ["exists", "geometry"]},
            {"id": "p02", "uid": "orig_lamp", "keyword": "floor lamp", "attributes": ["exists", "geometry"]},
        ],
        "target_objects": [],
    }
    res_strict_uid = evaluate_case(case, final_regen, initial_scene=initial_scene, config=ScorerConfig(uid_fallback_matching=False))
    assert res_strict_uid["UCR"] == 1.0
    assert res_strict_uid["PR"] == 0.0

    res_hungarian = evaluate_case(case, final_regen, initial_scene=initial_scene, config=ScorerConfig(uid_fallback_matching=True))
    assert res_hungarian["ucr_matching_mode"] == "uid_plus_hungarian"
    assert res_hungarian["UCR"] == 0.0
    assert res_hungarian["PR"] == 1.0
    assert res_hungarian["joint_edit_success"] is True


def test_macro_gf_transparently_reports_family_counts_and_skipped_families() -> None:
    scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("desk_1", "desk", [-2.6, 0.0, 0.0], [0.7, 0.75, 1.2]),
            _obj("chair_1", "office chair", [-1.5, 0.0, 0.0], [0.6, 0.9, 0.6]),
        ],
    }
    edit_case = {
        "case_id": "edit_no_zone",
        "task_type": "editing",
        "complexity_tier": "easy",
        "goal_checks": [
            {"id": "g01", "kind": "exists", "keyword": "desk"},
            {"id": "g02", "kind": "relation", "predicate": "near", "subject_keyword": "office chair", "object_keyword": "desk"},
            {"id": "g03", "kind": "wall", "predicate": "against_wall", "subject_keyword": "desk", "wall_direction": "west"},
        ],
    }
    row = evaluate_case(edit_case, scene, initial_scene=scene)
    summary = summarize_results([row], method_label="test_method")
    em = summary["editing_main"]
    assert em["family_counts"] == {"object": 1, "relation": 1, "surface": 1, "zone": 0}
    assert em["macro_gf_included_families"] == ["object", "relation", "surface"]
    assert em["macro_gf_skipped_families"] == ["zone"]
    assert em["Zone_GF"] is None
    assert em["Macro_GF"] == 1.0


# ---------------------------------------------------------------------------
# 5. CLI End-to-End Tests (scripts/score_authorbench.py)
# ---------------------------------------------------------------------------


def test_cli_directory_mode_and_single_scene_mode(tmp_path: Path) -> None:
    init_scene = {
        "room_envelope": _rect_room(),
        "objects": [
            _obj("sofa_1", "sofa", [0.0, 0.0, 0.0], [2.0, 0.9, 0.9]),
        ],
    }
    init_path = tmp_path / "init_living.json"
    init_path.write_text(json.dumps(init_scene), encoding="utf-8")

    benchmark = {
        "benchmark_name": "synthetic_authorbench_test",
        "construction_cases": [
            {
                "case_id": "con_01",
                "task_type": "construction",
                "room_type": "bedroom",
                "complexity_tier": "easy",
                "goal_checks": [{"id": "g01", "kind": "exists", "keyword": "bed"}],
            },
            {
                "case_id": "con_02_missing",
                "task_type": "construction",
                "room_type": "bedroom",
                "complexity_tier": "easy",
                "goal_checks": [{"id": "g01", "kind": "exists", "keyword": "bed"}],
            },
        ],
        "editing_cases": [
            {
                "case_id": "edit_01",
                "task_type": "editing",
                "room_type": "living_room",
                "complexity_tier": "medium",
                "initial_scene_path": str(init_path),
                "goal_checks": [
                    {"id": "g01", "kind": "exists", "keyword": "coffee table"},
                    {"id": "g02", "kind": "max_count_delta", "keyword": "sofa", "max_delta": 0},
                ],
                "preserve_checks": [
                    {"id": "p01", "uid": "sofa_1", "keyword": "sofa", "attributes": ["exists", "geometry"]},
                ],
                "target_objects": [],
            }
        ],
    }
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(benchmark), encoding="utf-8")

    pred_dir = tmp_path / "preds"
    pred_dir.mkdir()
    (pred_dir / "con_01.json").write_text(
        json.dumps({"room_envelope": _rect_room(), "objects": [_obj("b1", "double bed", [0.0, 0.0, 0.0], [2.0, 0.8, 2.0])]}),
        encoding="utf-8",
    )
    (pred_dir / "edit_01").mkdir()
    (pred_dir / "edit_01" / "final_scene.json").write_text(
        json.dumps(
            {
                "room_envelope": _rect_room(),
                "objects": [
                    _obj("sofa_1", "sofa", [0.0, 0.0, 0.0], [2.0, 0.9, 0.9]),
                    _obj("ct_1", "coffee table", [0.0, 0.0, 1.3], [1.0, 0.45, 0.6]),
                ],
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_dir"
    proc = subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--benchmark",
            str(bench_path),
            "--pred-dir",
            str(pred_dir),
            "--output-dir",
            str(out_dir),
            "--method-label",
            "cli_test",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (out_dir / "case_metrics.json").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.tsv").is_file()

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["case_count"] == 3
    assert summary["overall"]["valid_case_count"] == 2
    assert summary["overall"]["invalid_case_count"] == 1
    assert summary["invalid_cases"] == [
        {"case_id": "con_02_missing", "subset": "construction", "reason": "missing_predicted_scene"}
    ]
    assert summary["editing_main"]["JointEditSuccess"] == 1.0

    # Single-scene CLI mode against bundled AuthorBench eval file
    eval_bench = REPO_ROOT / "benchmarks" / "split_prompts" / "authorbench_eval.json"
    if eval_bench.is_file():
        single_out = tmp_path / "single_out"
        proc_single = subprocess.run(
            [
                sys.executable,
                str(CLI_SCRIPT),
                "--benchmark",
                str(eval_bench),
                "--case-id",
                "construct_bedroom_bedroom_basic_01",
                "--pred-scene",
                str(pred_dir / "con_01.json"),
                "--output-dir",
                str(single_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc_single.returncode == 0
        single_summary = json.loads((single_out / "summary.json").read_text(encoding="utf-8"))
        assert single_summary["overall"]["case_count"] == 1
        assert single_summary["overall"]["valid_case_count"] == 1
