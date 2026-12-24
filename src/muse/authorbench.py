from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from muse.io import load_json, write_json


EDIT_COMPLEXITY_ORDER = ["E1_atomic", "E2_grounded", "E3_structured", "E4_compound"]
ROOM_ORDER = ["bedroom", "living_room", "dining_room", "office", "kitchen", "study_room"]
TARGET_PER_CELL = 10

TRANSFORM_SUBTYPES = {
    "scale_simple",
    "scale_axis_or_ratio",
    "scale_with_relation_or_preserve",
    "rotate_face",
    "rotate_parallel",
    "transform_compound",
}

SCENE_PRIORITY = {
    "S4_extreme": 0,
    "S3_dense": 1,
    "S2_medium": 2,
    "S1_simple": 3,
}


def subtype_priority(subtype: str) -> tuple[int, str]:
    return (0 if subtype in TRANSFORM_SUBTYPES else 1, subtype)


def candidate_priority(
    case: dict[str, Any],
    scene_counts: Counter[str],
    source_counts: Counter[str],
) -> tuple[int, int, int, str]:
    scene_id = str(case.get("initial_scene_id") or "")
    source = str(case.get("source") or "")
    scene_complexity = str(case.get("scene_complexity") or "")
    return (
        scene_counts[scene_id],
        source_counts[source],
        SCENE_PRIORITY.get(scene_complexity, 99),
        str(case.get("case_id") or ""),
    )


def select_cases_for_cell(cases: list[dict[str, Any]], *, target_count: int = TARGET_PER_CELL) -> list[dict[str, Any]]:
    if len(cases) < target_count:
        raise ValueError(f"Cell only has {len(cases)} cases; need {target_count}")

    by_subtype: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        by_subtype[str(case.get("operation_subtype") or "")].append(case)

    subtype_order = sorted(
        by_subtype,
        key=lambda subtype: (
            subtype_priority(subtype)[0],
            len(by_subtype[subtype]),
            subtype_priority(subtype)[1],
        ),
    )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    scene_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    while len(selected) < target_count:
        progress_made = False
        for subtype in subtype_order:
            remaining = [
                case
                for case in by_subtype[subtype]
                if str(case.get("case_id") or "") not in selected_ids
            ]
            if not remaining:
                continue
            best = min(
                remaining,
                key=lambda case: candidate_priority(case, scene_counts, source_counts),
            )
            selected.append(best)
            selected_ids.add(str(best.get("case_id") or ""))
            scene_counts[str(best.get("initial_scene_id") or "")] += 1
            source_counts[str(best.get("source") or "")] += 1
            progress_made = True
            if len(selected) >= target_count:
                break
        if not progress_made:
            break

    if len(selected) != target_count:
        raise ValueError(f"Failed to select {target_count} cases; selected {len(selected)}")
    return selected


def ordered_counts(counter: Counter[str], order: list[str]) -> dict[str, int]:
    keys = [key for key in order if counter[key]]
    extras = sorted(key for key in counter if key not in keys)
    return {key: counter[key] for key in [*keys, *extras]}


def summarize_goal_kinds(cases: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for case in cases:
        for goal in case.get("goal_checks", []):
            kind = str(goal.get("kind") or "")
            if kind:
                counts[kind] += 1
    preferred = [
        "absent",
        "uid_absent",
        "max_count_delta",
        "count",
        "exists",
        "position_unchanged",
        "relation",
        "rotate",
        "scale",
        "support",
        "wall",
        "zone",
    ]
    return ordered_counts(counts, preferred)


def build_editing_subset(editing_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for case in editing_cases:
        key = (str(case.get("edit_complexity") or ""), str(case.get("room_type") or ""))
        cells[key].append(case)

    selected: list[dict[str, Any]] = []
    for edit_complexity in EDIT_COMPLEXITY_ORDER:
        for room_type in ROOM_ORDER:
            key = (edit_complexity, room_type)
            cell_cases = cells.get(key, [])
            if not cell_cases:
                raise ValueError(f"Missing cell {key}")
            selected.extend(select_cases_for_cell(cell_cases, target_count=TARGET_PER_CELL))
    return selected


def build_eval_subset_payload(full_payload: dict[str, Any], *, input_file_label: str = "") -> dict[str, Any]:
    construction_cases = deepcopy(full_payload.get("construction_cases", []))
    editing_cases = deepcopy(full_payload.get("editing_cases", []))
    editing_subset = build_editing_subset(editing_cases)

    full_summary = full_payload.get("summary", {})
    room_type_counts = Counter(str(case.get("room_type") or "") for case in editing_subset)
    scene_complexity_counts = Counter(str(case.get("scene_complexity") or "") for case in editing_subset)
    source_counts = Counter(str(case.get("source") or "") for case in editing_subset)
    complexity_tier_counts = Counter(str(case.get("complexity_tier") or "") for case in editing_subset)
    edit_complexity_counts = Counter(str(case.get("edit_complexity") or "") for case in editing_subset)
    subtype_counts = Counter(str(case.get("operation_subtype") or "") for case in editing_subset)
    quantity_burden_counts = Counter(str(case.get("quantity_burden") or "") for case in editing_subset)
    transform_case_count = sum(
        1
        for case in editing_subset
        if str(case.get("operation_subtype") or "") in TRANSFORM_SUBTYPES
    )

    summary = {
        "construction_case_count": full_summary.get(
            "construction_case_count",
            len(construction_cases),
        ),
        "base_construction_case_count": full_summary.get("base_construction_case_count"),
        "supplement_construction_case_count": full_summary.get("supplement_construction_case_count"),
        "editing_case_count": len(editing_subset),
        "construction_counts_by_room": deepcopy(full_summary.get("construction_counts_by_room", {})),
        "editing_counts_by_room": ordered_counts(room_type_counts, ROOM_ORDER),
        "construction_quantity": deepcopy(full_summary.get("construction_quantity", {})),
        "editing_subset_source_file": input_file_label,
        "editing_subset_sampling": {
            "total": len(editing_subset),
            "cell_definition": "edit_complexity x room_type",
            "per_cell_quota": TARGET_PER_CELL,
            "edit_complexity_order": EDIT_COMPLEXITY_ORDER,
            "room_type_order": ROOM_ORDER,
            "strategy": (
                "deterministic stratified sample with 10 cases per (edit_complexity, room_type) cell; "
                "within each cell, round-robin over operation_subtype with transform-first subtype "
                "ordering and tie-breaking by scene diversity, source diversity, harder "
                "scene_complexity, and case_id."
            ),
        },
        "editing_counts_by_complexity_tier": ordered_counts(
            complexity_tier_counts,
            ["easy", "medium", "hard", "complex"],
        ),
        "editing_counts_by_edit_complexity": ordered_counts(
            edit_complexity_counts,
            EDIT_COMPLEXITY_ORDER,
        ),
        "editing_counts_by_operation_subtype": ordered_counts(
            subtype_counts,
            sorted(subtype_counts),
        ),
        "editing_counts_by_scene_complexity": ordered_counts(
            scene_complexity_counts,
            ["S1_simple", "S2_medium", "S3_dense", "S4_extreme"],
        ),
        "editing_counts_by_source": ordered_counts(source_counts, ["e2a", "imaginarium"]),
        "editing_counts_by_quantity_burden": ordered_counts(
            quantity_burden_counts,
            ["Q0_single_target", "Q1_two_to_three_targets", "Q2_four_plus_targets"],
        ),
        "editing_goal_kind_counts": summarize_goal_kinds(editing_subset),
        "editing_transform_case_count": transform_case_count,
        "total_case_count": len(construction_cases) + len(editing_subset),
    }

    benchmark_name = "authorbench_eval"

    out: dict[str, Any] = {
        "benchmark_name": benchmark_name,
        "description": (
            "AuthorBench evaluation subset using the full construction "
            "benchmark and a deterministic editing subset with 10 cases per "
            "edit_complexity x room_type cell."
        ),
        "room_types": deepcopy(full_payload.get("room_types", [])),
        "metrics": deepcopy(full_payload.get("metrics", [])),
        "construction_cases": construction_cases,
        "editing_cases": editing_subset,
        "summary": summary,
    }
    if full_payload.get("version"):
        out["version"] = full_payload["version"]
    return out


def build_eval_subset_file(input_path: str | Path, output_path: str | Path) -> Path:
    input_file = Path(input_path)
    payload = load_json(input_file)
    subset_payload = build_eval_subset_payload(payload, input_file_label=str(input_file))
    return write_json(output_path, subset_payload)

