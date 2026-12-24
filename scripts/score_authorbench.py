#!/usr/bin/env python3
"""Standalone CLI for scoring AuthorBench predictions.

Outputs ``case_metrics.json``, ``summary.json``, and ``summary.tsv`` using the
decoupled ``muse.scorer`` package (zero ``VIGA_agent`` dependencies).

Examples:
    # Score a directory of predicted scenes against AuthorBench
    python3 scripts/score_authorbench.py \\
        --benchmark benchmarks/split_prompts/authorbench_eval.json \\
        --pred-dir outputs/my_method \\
        --output-dir outputs/my_method/metrics

    # Score a single predicted scene for one case
    python3 scripts/score_authorbench.py \\
        --benchmark benchmarks/split_prompts/authorbench_eval.json \\
        --case-id construct_bedroom_bedroom_basic_01 \\
        --pred-scene outputs/my_method/bedroom_01.json \\
        --output-dir outputs/my_method/single_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from muse.scorer import (  # noqa: E402
    DEFAULT_CEILING_HEIGHT,
    SUMMARY_TSV_COLUMNS,
    AuthorBenchScorer,
    ScorerConfig,
    load_benchmark_cases,
    summary_tsv_rows,
)
from muse.scorer.schema import load_json, write_json, write_tsv  # noqa: E402


def _index_manifest(pred_dir: Path) -> dict[str, dict[str, Any]]:
    manifest = load_json(pred_dir / "benchmark_manifest.json")
    if not manifest:
        return {}
    by_case: dict[str, dict[str, Any]] = {}
    for record in manifest.get("cases", []):
        if isinstance(record, dict) and record.get("case_id"):
            by_case[str(record["case_id"])] = record
    return by_case


def _resolve_existing_file(raw_path: str | Path, search_roots: list[Path]) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    p = Path(text)
    if p.is_absolute():
        return p if p.is_file() else None
    for root in search_roots:
        candidate = (root / p).resolve()
        if candidate.is_file():
            return candidate
    return None


def _build_pred_dir_index(pred_dir: Path) -> dict[str, Path]:
    """Build a fast lookup of case directories / scene files under ``pred_dir``."""
    index: dict[str, Path] = {}
    if not pred_dir.is_dir():
        return index
    for child in sorted(pred_dir.iterdir()):
        if child.is_file() and child.suffix == ".json" and child.name != "benchmark_manifest.json":
            index.setdefault(child.stem, child)
        elif child.is_dir():
            for fname in ("final_scene.json", "scene.json"):
                cand = child / fname
                if cand.is_file():
                    index.setdefault(child.name, cand)
                    # Also handle numbered prefix dirs like "001_editing_..."
                    parts = child.name.split("_", 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        index.setdefault(parts[1], cand)
                    break
    scenes_subdir = pred_dir / "scenes"
    if scenes_subdir.is_dir():
        for child in sorted(scenes_subdir.glob("*.json")):
            index.setdefault(child.stem, child)
    return index


def _resolve_pred_scene(
    case_spec: dict[str, Any],
    *,
    pred_dir: Path,
    manifest_by_case: dict[str, dict[str, Any]],
    dir_index: dict[str, Path],
) -> dict[str, Any] | None:
    case_id = str(case_spec.get("case_id") or "")
    record = manifest_by_case.get(case_id)
    if record:
        scene_path = _resolve_existing_file(
            record.get("final_scene_path", ""),
            [pred_dir, REPO_ROOT],
        )
        if scene_path is not None:
            return load_json(scene_path)

    for candidate in (
        pred_dir / f"{case_id}.json",
        pred_dir / case_id / "final_scene.json",
        pred_dir / case_id / "scene.json",
        pred_dir / "scenes" / f"{case_id}.json",
    ):
        if candidate.is_file():
            return load_json(candidate)

    indexed = dir_index.get(case_id)
    if indexed is not None and indexed.is_file():
        return load_json(indexed)

    return None


def _resolve_initial_scene(
    case_spec: dict[str, Any],
    *,
    search_roots: list[Path],
    manifest_by_case: dict[str, dict[str, Any]],
    override_scene: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if override_scene is not None:
        return override_scene
    inline = case_spec.get("initial_scene")
    if isinstance(inline, dict) and inline:
        return inline

    case_id = str(case_spec.get("case_id") or "")
    candidates: list[str] = []
    if case_spec.get("initial_scene_path"):
        candidates.append(str(case_spec["initial_scene_path"]))
    record = manifest_by_case.get(case_id)
    if record and record.get("initial_scene_path"):
        candidates.append(str(record["initial_scene_path"]))

    for raw in candidates:
        path = _resolve_existing_file(raw, search_roots)
        if path is not None:
            loaded = load_json(path)
            if loaded is not None:
                return loaded
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone AuthorBench scorer (zero VIGA_agent dependencies)."
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        required=True,
        help="Path to AuthorBench JSON (split or single-case JSON).",
    )
    pred_group = parser.add_mutually_exclusive_group(required=True)
    pred_group.add_argument(
        "--pred-dir",
        type=Path,
        help="Directory containing predicted scene JSONs (or benchmark_manifest.json).",
    )
    pred_group.add_argument(
        "--pred-scene",
        type=Path,
        help="Single predicted scene JSON file to score.",
    )
    parser.add_argument(
        "--case-id",
        type=str,
        default="",
        help="Specific case_id to score (required with --pred-scene when benchmark has multiple cases).",
    )
    parser.add_argument(
        "--initial-scene",
        type=Path,
        default=None,
        help="Optional initial scene JSON override (for single-case editing evaluation).",
    )
    parser.add_argument(
        "--initial-scenes-base",
        type=Path,
        default=None,
        help="Optional base directory for resolving relative initial_scene_path entries.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for case_metrics.json, summary.json, and summary.tsv.",
    )
    parser.add_argument(
        "--subset",
        choices=("all", "construction", "editing"),
        default="all",
        help="Filter benchmark cases by subset (default: all).",
    )
    parser.add_argument(
        "--method-label",
        type=str,
        default="",
        help="Method name recorded in summary files.",
    )
    parser.add_argument(
        "--y-convention",
        choices=("bottom", "center"),
        default="bottom",
        help="Vertical Y coordinate convention of predicted scenes (default: bottom; use 'center' for Holodeck).",
    )
    parser.add_argument(
        "--default-ceiling-height",
        type=float,
        default=DEFAULT_CEILING_HEIGHT,
        help=f"Synthesized ceiling height in meters when bounds_top/wall height is absent (default: {DEFAULT_CEILING_HEIGHT}).",
    )
    parser.add_argument(
        "--oob-tolerance",
        type=float,
        default=0.02,
        help="Out-of-bounds margin in meters (default: 0.02).",
    )
    parser.add_argument(
        "--collision-tolerance",
        type=float,
        default=0.02,
        help="3D OBB SAT penetration threshold in meters (default: 0.02).",
    )
    parser.add_argument(
        "--models-base-path",
        type=Path,
        default=None,
        help="Optional mesh asset directory; if set, switches physics from uniform OBB to mesh mode (requires trimesh).",
    )
    parser.add_argument(
        "--geometric-uid-fallback",
        action="store_true",
        help="Enable Hungarian geometric fallback when editing baselines regenerate object UIDs.",
    )
    parser.add_argument(
        "--print-json",
        action="store_true",
        help="Print summary JSON to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    benchmark_payload, cases = load_benchmark_cases(args.benchmark, subset=args.subset)
    benchmark_name = str(benchmark_payload.get("benchmark_name") or args.benchmark.stem)

    if args.case_id:
        cases = [c for c in cases if str(c.get("case_id") or "") == args.case_id]
        if not cases:
            raise SystemExit(f"Case ID not found in {args.benchmark}: {args.case_id}")

    if args.pred_scene is not None and len(cases) != 1:
        raise SystemExit(
            f"--pred-scene requires exactly 1 target case (found {len(cases)}). Pass --case-id <id>."
        )

    config = ScorerConfig(
        y_convention=args.y_convention,
        default_ceiling_height=args.default_ceiling_height,
        oob_tolerance=args.oob_tolerance,
        collision_tolerance=args.collision_tolerance,
        models_base_path=args.models_base_path,
        uid_fallback_matching=bool(args.geometric_uid_fallback),
    )
    scorer = AuthorBenchScorer(config=config)

    search_roots: list[Path] = []
    if args.initial_scenes_base is not None:
        search_roots.append(args.initial_scenes_base.resolve())
    search_roots.extend(
        [
            REPO_ROOT,
            args.benchmark.resolve().parent,
            args.benchmark.resolve().parents[1] if len(args.benchmark.resolve().parents) > 1 else args.benchmark.resolve().parent,
        ]
    )

    manifest_by_case: dict[str, dict[str, Any]] = {}
    if args.pred_dir is not None:
        pred_dir = args.pred_dir.resolve()
        search_roots.append(pred_dir)
        manifest_by_case = _index_manifest(pred_dir)
        dir_index = _build_pred_dir_index(pred_dir)
        method_label = args.method_label.strip() or pred_dir.name

        def pred_resolver(case_spec: dict[str, Any]) -> dict[str, Any] | None:
            return _resolve_pred_scene(
                case_spec,
                pred_dir=pred_dir,
                manifest_by_case=manifest_by_case,
                dir_index=dir_index,
            )

        override_init = load_json(args.initial_scene) if args.initial_scene else None
    else:
        pred_scene_path = args.pred_scene.resolve()
        search_roots.append(pred_scene_path.parent)
        single_pred = load_json(pred_scene_path)
        override_init = load_json(args.initial_scene) if args.initial_scene else None
        method_label = args.method_label.strip() or pred_scene_path.stem

        def pred_resolver(_case_spec: dict[str, Any]) -> dict[str, Any] | None:
            return single_pred

    def init_resolver(case_spec: dict[str, Any]) -> dict[str, Any] | None:
        return _resolve_initial_scene(
            case_spec,
            search_roots=search_roots,
            manifest_by_case=manifest_by_case,
            override_scene=override_init,
        )

    result = scorer.evaluate_cases(
        cases,
        pred_resolver,
        initial_scene_resolver=init_resolver,
        method_label=method_label,
        benchmark_name=benchmark_name,
    )

    if args.output_dir is not None:
        out_dir = args.output_dir.resolve()
        write_json(out_dir / "case_metrics.json", result["case_metrics"])
        write_json(out_dir / "summary.json", result["summary"])
        write_tsv(out_dir / "summary.tsv", summary_tsv_rows(result["summary"]), SUMMARY_TSV_COLUMNS)

    if args.print_json or args.output_dir is None:
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    else:
        overall = result["summary"]["overall"]
        print(
            f"[score_authorbench] method={overall['method_label']} "
            f"cases={overall['case_count']} valid={overall['valid_case_count']} "
            f"invalid={overall['invalid_case_count']} "
            f"GF={overall['GF_all']} Strict={overall['Strict_all']} "
            f"OB={overall['OB_all']} CN={overall['CN_all']} "
            f"mode={overall['collision_mode']}"
        )
        print(f"Wrote case_metrics.json, summary.json, summary.tsv to {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
