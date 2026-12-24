"""High-level AuthorBench case evaluator and summary aggregator.

Produces transparent, unbiased metrics:
- Missing scenes or missing room geometry are flagged ``valid=False`` and
  ``physics_available=False`` and listed in ``invalid_cases`` (never silently
  scored as ``OB=0, CN=0``).
- Editing physics deltas are clamped to ``introduced_oob = max(0, final_oob - initial_oob)``
  and ``introduced_col = max(0, final_col - initial_col)`` while ALSO reporting raw
  ``final_oob`` and ``final_col``.
- Reports ``PR``, ``UCR`` (with optional Hungarian geometric fallback), and
  ``joint_edit_success`` (``All-Goal and PR == 1.0``) so no-op baselines cannot
  game locality.
- Clean ``Macro_GF`` aggregation explicitly reports per-family check counts and
  which non-empty families were averaged.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .matcher import build_case_label_matcher
from .physics import PhysicsResult, evaluate_physics
from .predicates import (
    ALL_FAMILIES,
    PredicateThresholds,
    check_scene_goals,
    mean,
    ratio,
    summarize_goal_families,
)
from .schema import DEFAULT_CEILING_HEIGHT, YConvention, normalize_scene

HCS_GOAL_KINDS = {
    "exists",
    "absent",
    "uid_absent",
    "max_count_delta",
    "count",
    "position_unchanged",
    "scale",
    "rotate",
    "relation",
    "support",
    "wall",
}


@dataclass(slots=True)
class ScorerConfig:
    """Configuration for standalone AuthorBench evaluation."""

    y_convention: YConvention = "bottom"
    default_ceiling_height: float = DEFAULT_CEILING_HEIGHT
    thresholds: PredicateThresholds = field(default_factory=PredicateThresholds)
    oob_tolerance: float = 0.02
    collision_tolerance: float = 0.02
    models_base_path: Path | None = None
    uid_fallback_matching: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "y_convention": self.y_convention,
            "default_ceiling_height": self.default_ceiling_height,
            "oob_tolerance": self.oob_tolerance,
            "collision_tolerance": self.collision_tolerance,
            "collision_mode": "mesh" if self.models_base_path is not None else "obb",
            "models_base_path": str(self.models_base_path) if self.models_base_path is not None else None,
            "uid_fallback_matching": self.uid_fallback_matching,
            "thresholds": asdict(self.thresholds),
        }


def _compute_hcs(
    goal_results: Sequence[dict[str, Any]],
    *,
    ob: int | None,
    cn: int | None,
) -> float | None:
    """Validity-weighted hard-constraint score (computed only when physics is valid)."""
    if ob is None or cn is None:
        return None
    hard_results = [
        item for item in goal_results if str(item.get("kind", "")).strip() in HCS_GOAL_KINDS
    ]
    if not hard_results:
        return None
    hard_passed = sum(1 for item in hard_results if item.get("passed"))
    hard_score = hard_passed / len(hard_results)
    validity_weight = 1.0 / (1.0 + max(0, int(ob)) + max(0, int(cn)))
    return round(hard_score * validity_weight, 4)


def _infer_subset(case_spec: dict[str, Any], initial_scene: dict[str, Any] | None) -> str:
    raw = str(case_spec.get("subset") or case_spec.get("task_type") or "").strip().lower()
    if raw in {"construction", "editing"}:
        return raw
    if initial_scene is not None or case_spec.get("initial_scene_path") or case_spec.get("preserve_checks"):
        return "editing"
    return "construction"


class AuthorBenchScorer:
    """Standalone, deterministic AuthorBench evaluator."""

    def __init__(self, config: ScorerConfig | None = None):
        self.config = config or ScorerConfig()

    def evaluate_case(
        self,
        case_spec: dict[str, Any],
        pred_scene: dict[str, Any] | None,
        *,
        initial_scene: dict[str, Any] | None = None,
        method_mode: str = "",
    ) -> dict[str, Any]:
        case_id = str(case_spec.get("case_id") or "")
        subset = _infer_subset(case_spec, initial_scene)
        prompt = str(case_spec.get("prompt") or case_spec.get("source_prompt") or "")
        goal_checks = list(case_spec.get("goal_checks", []))
        preserve_checks = list(case_spec.get("preserve_checks", []))
        target_objects = list(case_spec.get("target_objects", []))

        # Handle missing predicted scene explicitly — never silently score OB=0, CN=0!
        if pred_scene is None or not isinstance(pred_scene, dict) or not pred_scene:
            failed_goals = [
                {
                    "id": str(chk.get("id") or f"g{idx + 1:02d}"),
                    "kind": str(chk.get("kind", "")),
                    "family": str(chk.get("family") or _family_of_check(chk)),
                    "passed": False,
                    "status": "invalid",
                    "reason": "Predicted scene file is missing or empty.",
                    "evidence": {},
                    "final_source": "deterministic",
                }
                for idx, chk in enumerate(goal_checks)
                if isinstance(chk, dict)
            ]
            fam_summary = summarize_goal_families(failed_goals, families=ALL_FAMILIES)
            fam_gf = {fam: fam_summary[fam]["GF"] for fam in ALL_FAMILIES}
            fam_counts = {fam: int(fam_summary[fam]["total"]) for fam in ALL_FAMILIES}
            included_fams = [fam for fam in ALL_FAMILIES if fam_counts[fam] > 0]
            return {
                "case_id": case_id,
                "subset": subset,
                "room_type": str(case_spec.get("room_type") or ""),
                "complexity_tier": str(case_spec.get("complexity_tier") or ""),
                "construction_level": case_spec.get("construction_level", ""),
                "edit_complexity": str(case_spec.get("edit_complexity") or ""),
                "operation_subtype": str(case_spec.get("operation_subtype") or ""),
                "quantity_burden": str(case_spec.get("quantity_burden") or ""),
                "operation_types": list(case_spec.get("operation_types", [])),
                "capability_tags": list(case_spec.get("capability_tags", [])),
                "method_mode": method_mode,
                "goal_source": "muse_standalone_scorer",
                "valid": False,
                "invalid_reason": "missing_predicted_scene",
                "physics_available": False,
                "collision_mode": "mesh" if self.config.models_base_path is not None else "obb",
                "proxy_rate": None,
                "room_source_format": None,
                "goal_passed": 0,
                "goal_total": len(failed_goals),
                "GF": 0.0 if failed_goals else None,
                "family_gf": fam_gf,
                "family_counts": fam_counts,
                "macro_gf_included_families": included_fams,
                "Macro_GF": 0.0 if included_fams else None,
                "strict_success": False,
                "joint_edit_success": False if subset == "editing" else None,
                "preserve_passed": 0,
                "preserve_total": len(preserve_checks) if subset == "editing" else 0,
                "PR": 0.0 if (subset == "editing" and preserve_checks) else None,
                "changed_non_target_count": None,
                "non_target_total": None,
                "UCR": None,
                "ucr_matching_mode": "none",
                "HCS": None,
                "OB": None,
                "CN": None,
                "final_oob": None,
                "final_col": None,
                "initial_oob": None,
                "initial_col": None,
                "introduced_oob": None,
                "introduced_col": None,
                "out_of_bounds_rate": None,
                "collision_rate": None,
                "goal_results": failed_goals,
                "preserve_results": [],
                "changed_non_target_uids": [],
                "oob_uids": [],
                "colliding_pairs": [],
                "prompt": prompt,
            }

        prepared_pred = normalize_scene(pred_scene, y_convention=self.config.y_convention)
        prepared_initial = (
            normalize_scene(initial_scene, y_convention=self.config.y_convention)
            if isinstance(initial_scene, dict) and initial_scene
            else None
        )

        label_matcher = build_case_label_matcher(case_spec)
        goal_eval = check_scene_goals(
            prepared_pred,
            goal_checks,
            initial_scene=prepared_initial,
            preserve_checks=preserve_checks,
            target_objects=target_objects,
            label_matcher=label_matcher,
            thresholds=self.config.thresholds,
            y_convention="bottom",  # already normalized above
            default_ceiling_height=self.config.default_ceiling_height,
            use_geometric_fallback=self.config.uid_fallback_matching,
            case_id=case_id,
            subset=subset,
        )

        final_phys: PhysicsResult = evaluate_physics(
            prepared_pred,
            y_convention="bottom",
            default_ceiling_height=self.config.default_ceiling_height,
            oob_tolerance=self.config.oob_tolerance,
            collision_tolerance=self.config.collision_tolerance,
            models_base_path=self.config.models_base_path,
            already_normalized=True,
        )

        valid = bool(final_phys.valid)
        invalid_reason = "" if valid else (final_phys.error or "missing_room_geometry")

        final_oob = final_phys.num_oob_objects
        final_col = final_phys.num_colliding_pairs
        initial_oob: int | None = None
        initial_col: int | None = None
        introduced_oob: int | None = None
        introduced_col: int | None = None

        if final_phys.available and final_oob is not None and final_col is not None:
            if subset == "editing" and prepared_initial is not None:
                init_phys = evaluate_physics(
                    prepared_initial,
                    y_convention="bottom",
                    default_ceiling_height=self.config.default_ceiling_height,
                    oob_tolerance=self.config.oob_tolerance,
                    collision_tolerance=self.config.collision_tolerance,
                    models_base_path=self.config.models_base_path,
                    already_normalized=True,
                )
                if init_phys.available and init_phys.num_oob_objects is not None and init_phys.num_colliding_pairs is not None:
                    initial_oob = int(init_phys.num_oob_objects)
                    initial_col = int(init_phys.num_colliding_pairs)
                    # Clamp introduced physical errors to non-negative deltas.
                    introduced_oob = max(0, int(final_oob) - initial_oob)
                    introduced_col = max(0, int(final_col) - initial_col)
                else:
                    introduced_oob = int(final_oob)
                    introduced_col = int(final_col)
            else:
                introduced_oob = int(final_oob)
                introduced_col = int(final_col)

        ob = introduced_oob
        cn = introduced_col
        hcs = _compute_hcs(goal_eval["goal_results"], ob=ob, cn=cn)

        return {
            "case_id": case_id,
            "subset": subset,
            "room_type": str(case_spec.get("room_type") or ""),
            "complexity_tier": str(case_spec.get("complexity_tier") or ""),
            "construction_level": case_spec.get("construction_level", ""),
            "edit_complexity": str(case_spec.get("edit_complexity") or ""),
            "operation_subtype": str(case_spec.get("operation_subtype") or ""),
            "quantity_burden": str(case_spec.get("quantity_burden") or ""),
            "operation_types": list(case_spec.get("operation_types", [])),
            "capability_tags": list(case_spec.get("capability_tags", [])),
            "method_mode": method_mode,
            "goal_source": "muse_standalone_scorer",
            "valid": valid,
            "invalid_reason": invalid_reason,
            "physics_available": final_phys.available,
            "collision_mode": final_phys.collision_mode,
            "proxy_rate": final_phys.proxy_rate,
            "room_source_format": final_phys.room_source_format,
            "goal_passed": goal_eval["goal_passed"],
            "goal_total": goal_eval["goal_total"],
            "GF": goal_eval["GF"],
            "family_gf": goal_eval["family_gf"],
            "family_counts": goal_eval["family_counts"],
            "macro_gf_included_families": goal_eval["macro_gf_included_families"],
            "Macro_GF": goal_eval["Macro_GF"],
            "strict_success": goal_eval["strict_success"],
            "joint_edit_success": goal_eval["joint_edit_success"],
            "preserve_passed": goal_eval["preserve_passed"],
            "preserve_total": goal_eval["preserve_total"],
            "PR": goal_eval["PR"],
            "changed_non_target_count": goal_eval["changed_non_target_count"],
            "non_target_total": goal_eval["non_target_total"],
            "UCR": goal_eval["UCR"],
            "ucr_matching_mode": goal_eval["ucr_matching_mode"],
            "HCS": hcs,
            "OB": ob,
            "CN": cn,
            "final_oob": final_oob,
            "final_col": final_col,
            "initial_oob": initial_oob,
            "initial_col": initial_col,
            "introduced_oob": introduced_oob,
            "introduced_col": introduced_col,
            "out_of_bounds_rate": final_phys.out_of_bounds_rate,
            "collision_rate": final_phys.collision_rate,
            "goal_results": goal_eval["goal_results"],
            "preserve_results": goal_eval["preserve_results"],
            "changed_non_target_uids": goal_eval["changed_non_target_uids"],
            "oob_uids": list(final_phys.oob_uids),
            "colliding_pairs": [list(p) for p in final_phys.colliding_pairs],
            "prompt": prompt,
        }

    def evaluate_cases(
        self,
        cases: Sequence[dict[str, Any]],
        pred_scene_resolver: Callable[[dict[str, Any]], dict[str, Any] | None],
        *,
        initial_scene_resolver: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        method_label: str = "unknown",
        benchmark_name: str = "",
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for case_spec in cases:
            pred_scene = pred_scene_resolver(case_spec)
            init_scene = initial_scene_resolver(case_spec) if initial_scene_resolver is not None else None
            rows.append(
                self.evaluate_case(
                    case_spec,
                    pred_scene,
                    initial_scene=init_scene,
                    method_mode=method_label,
                )
            )
        summary = summarize_results(
            rows,
            method_label=method_label,
            benchmark_name=benchmark_name,
            config=self.config,
        )
        return {
            "case_metrics": rows,
            "summary": summary,
        }


def _family_of_check(check: dict[str, Any]) -> str:
    from .predicates import goal_family

    return goal_family(str(check.get("kind", "")))


def _collect_goal_results(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [res for row in rows for res in row.get("goal_results", []) if isinstance(res, dict)]


def _tier_gf(rows: Sequence[dict[str, Any]], tier: str) -> float | None:
    return mean([row.get("GF") for row in rows if str(row.get("complexity_tier", "")).strip().lower() == tier])


def _safe_delta(a: float | int | None, b: float | int | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 4)


def _safe_ratio(num: float | int | None, denom: float | int | None) -> float | None:
    if num is None or denom is None or float(denom) == 0.0:
        return None
    return round(float(num) / float(denom), 4)


def _family_macro_block(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    fam_summary = summarize_goal_families(_collect_goal_results(rows), families=ALL_FAMILIES)
    family_counts = {fam: int(fam_summary[fam]["total"]) for fam in ALL_FAMILIES}
    included_families = [fam for fam in ALL_FAMILIES if family_counts[fam] > 0]
    skipped_families = [fam for fam in ALL_FAMILIES if family_counts[fam] == 0]
    macro_gf = mean([fam_summary[fam]["GF"] for fam in included_families])
    return {
        "Obj_GF": fam_summary["object"]["GF"],
        "Rel_GF": fam_summary["relation"]["GF"],
        "Surf_GF": fam_summary["surface"]["GF"],
        "Zone_GF": fam_summary["zone"]["GF"],
        "family_counts": family_counts,
        "macro_gf_included_families": included_families,
        "macro_gf_skipped_families": skipped_families,
        "Macro_GF": macro_gf,
    }


def summarize_construction_main(rows: Sequence[dict[str, Any]], method_label: str) -> dict[str, Any]:
    con_rows = [row for row in rows if row.get("subset") == "construction"]
    phys_rows = [row for row in con_rows if row.get("physics_available")]
    fam = _family_macro_block(con_rows)
    easy = _tier_gf(con_rows, "easy")
    medium = _tier_gf(con_rows, "medium")
    hard = _tier_gf(con_rows, "hard")
    complex_tier = _tier_gf(con_rows, "complex")
    return {
        "method_label": method_label,
        "case_count": len(con_rows),
        "valid_case_count": sum(1 for row in con_rows if row.get("valid")),
        "invalid_case_count": sum(1 for row in con_rows if not row.get("valid")),
        "physics_available_count": len(phys_rows),
        **fam,
        "Strict": mean([1.0 if row.get("strict_success") else 0.0 for row in con_rows]),
        "Easy_GF": easy,
        "Medium_GF": medium,
        "Hard_GF": hard,
        "Complex_GF": complex_tier,
        "Deg": _safe_delta(easy, complex_tier),
        "Ret": _safe_ratio(complex_tier, easy),
        "HCS": mean([row.get("HCS") for row in phys_rows]),
        "OB": mean([row.get("OB") for row in phys_rows]),
        "CN": mean([row.get("CN") for row in phys_rows]),
        "final_oob": mean([row.get("final_oob") for row in phys_rows]),
        "final_col": mean([row.get("final_col") for row in phys_rows]),
    }


def summarize_editing_main(rows: Sequence[dict[str, Any]], method_label: str) -> dict[str, Any]:
    edit_rows = [row for row in rows if row.get("subset") == "editing"]
    phys_rows = [row for row in edit_rows if row.get("physics_available")]
    fam = _family_macro_block(edit_rows)
    easy = _tier_gf(edit_rows, "easy")
    medium = _tier_gf(edit_rows, "medium")
    hard = _tier_gf(edit_rows, "hard")
    complex_tier = _tier_gf(edit_rows, "complex")
    return {
        "method_label": method_label,
        "case_count": len(edit_rows),
        "valid_case_count": sum(1 for row in edit_rows if row.get("valid")),
        "invalid_case_count": sum(1 for row in edit_rows if not row.get("valid")),
        "physics_available_count": len(phys_rows),
        **fam,
        "Strict": mean([1.0 if row.get("strict_success") else 0.0 for row in edit_rows]),
        "JointEditSuccess": mean(
            [1.0 if row.get("joint_edit_success") else 0.0 for row in edit_rows]
        ),
        "Easy_GF": easy,
        "Medium_GF": medium,
        "Hard_GF": hard,
        "Complex_GF": complex_tier,
        "Deg": _safe_delta(easy, complex_tier),
        "Ret": _safe_ratio(complex_tier, easy),
        "PR": mean([row.get("PR") for row in edit_rows]),
        "UCR": mean([row.get("UCR") for row in edit_rows]),
        "OB": mean([row.get("OB") for row in phys_rows]),
        "CN": mean([row.get("CN") for row in phys_rows]),
        "introduced_oob": mean([row.get("introduced_oob") for row in phys_rows]),
        "introduced_col": mean([row.get("introduced_col") for row in phys_rows]),
        "final_oob": mean([row.get("final_oob") for row in phys_rows]),
        "final_col": mean([row.get("final_col") for row in phys_rows]),
    }


def summarize_goal_kinds(rows: Sequence[dict[str, Any]], method_label: str) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        subset = str(row.get("subset", ""))
        for res in row.get("goal_results", []):
            if not isinstance(res, dict):
                continue
            kind = str(res.get("kind", "unknown"))
            grouped.setdefault(("goal_kind", kind), []).append(res)
            if subset:
                grouped.setdefault((f"{subset}_goal_kind", kind), []).append(res)
    out: list[dict[str, Any]] = []
    for (group_key, group_value), items in sorted(grouped.items()):
        passed = sum(1 for item in items if item.get("passed"))
        total = len(items)
        out.append(
            {
                "method_label": method_label,
                "group_key": group_key,
                "group_value": group_value,
                "check_count": total,
                "passed_count": passed,
                "GF": ratio(passed, total),
            }
        )
    return out


def summarize_breakdowns(rows: Sequence[dict[str, Any]], method_label: str) -> list[dict[str, Any]]:
    keys = (
        "subset",
        "room_type",
        "complexity_tier",
        "construction_level",
        "edit_complexity",
        "operation_subtype",
        "quantity_burden",
        "operation_types",
        "capability_tags",
    )
    out: list[dict[str, Any]] = []
    for group_key in keys:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            val = row.get(group_key)
            values = val if isinstance(val, list) else [str(val)]
            for item in values:
                text = str(item).strip()
                if not text:
                    continue
                grouped.setdefault(text, []).append(row)
        for group_value, group_rows in sorted(grouped.items()):
            phys_rows = [r for r in group_rows if r.get("physics_available")]
            out.append(
                {
                    "method_label": method_label,
                    "group_key": group_key,
                    "group_value": group_value,
                    "case_count": len(group_rows),
                    "valid_case_count": sum(1 for r in group_rows if r.get("valid")),
                    "GF": mean([r.get("GF") for r in group_rows]),
                    "Strict": mean([1.0 if r.get("strict_success") else 0.0 for r in group_rows]),
                    "PR": mean([r.get("PR") for r in group_rows]),
                    "UCR": mean([r.get("UCR") for r in group_rows]),
                    "OB": mean([r.get("OB") for r in phys_rows]),
                    "CN": mean([r.get("CN") for r in phys_rows]),
                }
            )
    return out


def summarize_overall(
    rows: Sequence[dict[str, Any]],
    method_label: str,
    *,
    benchmark_name: str = "",
) -> dict[str, Any]:
    con_rows = [row for row in rows if row.get("subset") == "construction"]
    edit_rows = [row for row in rows if row.get("subset") == "editing"]
    phys_rows = [row for row in rows if row.get("physics_available")]
    edit_phys_rows = [row for row in edit_rows if row.get("physics_available")]
    invalid_cases = [
        {
            "case_id": row.get("case_id", ""),
            "subset": row.get("subset", ""),
            "reason": row.get("invalid_reason", "unknown"),
        }
        for row in rows
        if not row.get("valid")
    ]
    collision_modes = sorted({str(r.get("collision_mode", "")) for r in rows if r.get("collision_mode")})
    fam = _family_macro_block(rows)

    return {
        "benchmark_name": benchmark_name,
        "method_label": method_label,
        "case_count": len(rows),
        "valid_case_count": len(rows) - len(invalid_cases),
        "invalid_case_count": len(invalid_cases),
        "physics_available_count": len(phys_rows),
        "construction_case_count": len(con_rows),
        "editing_case_count": len(edit_rows),
        "collision_mode": ",".join(collision_modes) if collision_modes else "obb",
        "mean_proxy_rate": mean([row.get("proxy_rate") for row in phys_rows]),
        "GF_all": mean([row.get("GF") for row in rows]),
        "GF_construction": mean([row.get("GF") for row in con_rows]),
        "GF_editing": mean([row.get("GF") for row in edit_rows]),
        "Macro_GF_all": fam["Macro_GF"],
        "family_counts_all": fam["family_counts"],
        "macro_gf_included_families_all": fam["macro_gf_included_families"],
        "Strict_all": mean([1.0 if row.get("strict_success") else 0.0 for row in rows]),
        "Strict_construction": mean([1.0 if row.get("strict_success") else 0.0 for row in con_rows]),
        "Strict_editing": mean([1.0 if row.get("strict_success") else 0.0 for row in edit_rows]),
        "JointEditSuccess": mean(
            [1.0 if row.get("joint_edit_success") else 0.0 for row in edit_rows]
        ),
        "PR_editing": mean([row.get("PR") for row in edit_rows]),
        "UCR_editing": mean([row.get("UCR") for row in edit_rows]),
        "HCS_construction": mean([row.get("HCS") for row in con_rows if row.get("physics_available")]),
        "OB_all": mean([row.get("OB") for row in phys_rows]),
        "CN_all": mean([row.get("CN") for row in phys_rows]),
        "final_oob_all": mean([row.get("final_oob") for row in phys_rows]),
        "final_col_all": mean([row.get("final_col") for row in phys_rows]),
        "introduced_oob_editing": mean([row.get("introduced_oob") for row in edit_phys_rows]),
        "introduced_col_editing": mean([row.get("introduced_col") for row in edit_phys_rows]),
        "invalid_cases": invalid_cases,
    }


def summarize_results(
    rows: Sequence[dict[str, Any]],
    *,
    method_label: str = "unknown",
    benchmark_name: str = "",
    config: ScorerConfig | None = None,
) -> dict[str, Any]:
    overall = summarize_overall(rows, method_label, benchmark_name=benchmark_name)
    return {
        "overall": overall,
        "construction_main": summarize_construction_main(rows, method_label),
        "editing_main": summarize_editing_main(rows, method_label),
        "goal_kinds": summarize_goal_kinds(rows, method_label),
        "breakdowns": summarize_breakdowns(rows, method_label),
        "invalid_cases": overall["invalid_cases"],
        "config": (config or ScorerConfig()).to_dict(),
    }


SUMMARY_TSV_COLUMNS = [
    "section",
    "method_label",
    "case_count",
    "valid_case_count",
    "invalid_case_count",
    "physics_available_count",
    "Obj_GF",
    "Rel_GF",
    "Surf_GF",
    "Zone_GF",
    "Macro_GF",
    "Strict",
    "JointEditSuccess",
    "Easy_GF",
    "Medium_GF",
    "Hard_GF",
    "Complex_GF",
    "Deg",
    "Ret",
    "PR",
    "UCR",
    "HCS",
    "OB",
    "CN",
    "introduced_oob",
    "introduced_col",
    "final_oob",
    "final_col",
    "family_counts",
    "macro_gf_included_families",
]


def summary_tsv_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for section_key in ("construction_main", "editing_main"):
        block = summary.get(section_key, {})
        if not block or int(block.get("case_count", 0) or 0) == 0:
            continue
        rows.append(
            {
                **block,
                "section": section_key,
                "family_counts": json.dumps(block.get("family_counts", {}), ensure_ascii=False),
                "macro_gf_included_families": json.dumps(
                    block.get("macro_gf_included_families", []), ensure_ascii=False
                ),
            }
        )
    overall = summary.get("overall", {})
    if overall:
        rows.append(
            {
                "section": "overall",
                "method_label": overall.get("method_label", ""),
                "case_count": overall.get("case_count", 0),
                "valid_case_count": overall.get("valid_case_count", 0),
                "invalid_case_count": overall.get("invalid_case_count", 0),
                "physics_available_count": overall.get("physics_available_count", 0),
                "Macro_GF": overall.get("Macro_GF_all"),
                "Strict": overall.get("Strict_all"),
                "JointEditSuccess": overall.get("JointEditSuccess"),
                "PR": overall.get("PR_editing"),
                "UCR": overall.get("UCR_editing"),
                "HCS": overall.get("HCS_construction"),
                "OB": overall.get("OB_all"),
                "CN": overall.get("CN_all"),
                "introduced_oob": overall.get("introduced_oob_editing"),
                "introduced_col": overall.get("introduced_col_editing"),
                "final_oob": overall.get("final_oob_all"),
                "final_col": overall.get("final_col_all"),
                "family_counts": json.dumps(overall.get("family_counts_all", {}), ensure_ascii=False),
                "macro_gf_included_families": json.dumps(
                    overall.get("macro_gf_included_families_all", []), ensure_ascii=False
                ),
            }
        )
    return rows


def evaluate_case(
    case_spec: dict[str, Any],
    pred_scene: dict[str, Any] | None,
    *,
    initial_scene: dict[str, Any] | None = None,
    config: ScorerConfig | None = None,
    method_mode: str = "",
) -> dict[str, Any]:
    """Convenience functional wrapper around ``AuthorBenchScorer.evaluate_case``."""
    return AuthorBenchScorer(config=config).evaluate_case(
        case_spec,
        pred_scene,
        initial_scene=initial_scene,
        method_mode=method_mode,
    )
