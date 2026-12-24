from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a continuous-creation benchmark on the training-free VIGA_agent closed loop."
    )
    parser.add_argument(
        "--benchmark-file",
        required=True,
        help="Path to a VIGA continuous-creation benchmark JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for benchmark results.",
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL", ""),
        help="OpenAI-compatible base URL passed into scripts/test_viga_closed_loop.py.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("OPENAI_API_KEY", ""),
        help="API key passed into scripts/test_viga_closed_loop.py.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", ""),
        help="Model name passed into scripts/test_viga_closed_loop.py.",
    )
    parser.add_argument(
        "--future-assets-path",
        default="",
        help="Optional explicit path to 3D-FUTURE-model.",
    )
    parser.add_argument(
        "--asset-source",
        default="3d-future",
        choices=["3d-future", "unified"],
        help="Asset source forwarded to scripts/test_viga_closed_loop.py.",
    )
    parser.add_argument(
        "--create-max-turns",
        type=int,
        default=10,
        help="Default max turns for the initial creation stage.",
    )
    parser.add_argument(
        "--edit-max-turns",
        type=int,
        default=6,
        help="Default max turns for each edit stage.",
    )
    parser.add_argument(
        "--request-timeout",
        type=int,
        default=300,
        help="Per-request timeout in seconds.",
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
        help="Base backoff between retried requests.",
    )
    parser.add_argument(
        "--enable-physics",
        action="store_true",
        help="Enable VIGA physics evaluation.",
    )
    parser.add_argument(
        "--disable-physics-optimizer",
        action="store_true",
        help="Disable the VIGA rule-based physics optimizer.",
    )
    parser.add_argument(
        "--physics-models-base-path",
        default="",
        help="Optional asset root for physics mesh lookup.",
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
        help="Maximum physics issues to surface into feedback.",
    )
    parser.add_argument(
        "--physics-optimizer-max-steps",
        type=int,
        default=5,
        help="Maximum optimizer iterations when physics is enabled.",
    )
    parser.add_argument(
        "--physics-optimizer-shift-step",
        type=float,
        default=0.2,
        help="Translation step size used by the rule-based physics optimizer.",
    )
    parser.add_argument(
        "--export-final-scene-glb",
        action="store_true",
        help="Export one final-scene GLB for each stage run.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Optional case id filter. Can be passed multiple times.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional case count limit after filtering.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue to the next stage or case after a failed subprocess.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def load_benchmark_file(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Benchmark file must contain a JSON object.")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Benchmark file must contain a non-empty 'cases' list.")
    return payload, cases


def select_cases(
    all_cases: list[dict[str, Any]],
    case_ids: list[str],
    max_cases: int | None,
) -> list[dict[str, Any]]:
    selected = all_cases
    if case_ids:
        allowed = set(case_ids)
        selected = [case for case in all_cases if case.get("case_id") in allowed]
    if max_cases is not None:
        selected = selected[:max_cases]
    return selected


def sanitize_name(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return sanitized.strip("_") or "stage"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_summary_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "case_id",
                "room_type",
                "stage_index",
                "stage_name",
                "stage_edit_type",
                "run_exit",
                "status",
                "stop_reason",
                "run_time_sec",
                "turn_count",
                "satisfied_count",
                "unsatisfied_count",
                "pending_requirement_count",
                "keyword_pass",
                "before_after_compare_path",
                "final_scene_path",
                "final_merged_path",
                "final_glb_path",
                "output_dir",
                "prompt",
            ],
            delimiter="\t",
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_selected_prompts(path: Path, cases: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "index",
                "case_id",
                "room_type",
                "create_prompt",
                "stage_count",
                "stage_names_json",
                "stage_edit_types_json",
                "stage_prompts_json",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        for index, case in enumerate(cases, start=1):
            stage_names = [stage.get("name", "") for stage in case.get("stages", [])]
            stage_edit_types = [stage.get("edit_type", "") for stage in case.get("stages", [])]
            stage_prompts = [stage.get("prompt", "") for stage in case.get("stages", [])]
            writer.writerow(
                {
                    "index": index,
                    "case_id": case.get("case_id", f"case_{index}"),
                    "room_type": case.get("room_type", ""),
                    "create_prompt": case.get("create_prompt", ""),
                    "stage_count": len(stage_prompts) + 1,
                    "stage_names_json": json.dumps(stage_names, ensure_ascii=False),
                    "stage_edit_types_json": json.dumps(stage_edit_types, ensure_ascii=False),
                    "stage_prompts_json": json.dumps(stage_prompts, ensure_ascii=False),
                }
            )


def build_viga_command(
    args: argparse.Namespace,
    *,
    prompt: str,
    output_root: Path,
    max_turns: int,
    initial_scene_source: str | None = None,
    initial_scene_path: Path | None = None,
) -> list[str]:
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "test_viga_closed_loop.py"),
        "--case",
        "custom_prompt",
        "--prompt",
        prompt,
        "--base-url",
        args.base_url,
        "--api-key",
        args.api_key,
        "--model",
        args.model,
        "--max-turns",
        str(max_turns),
        "--request-timeout",
        str(args.request_timeout),
        "--request-retries",
        str(args.request_retries),
        "--feedback-request-retries",
        str(args.feedback_request_retries),
        "--retry-backoff-sec",
        str(args.retry_backoff_sec),
        "--output-root",
        str(output_root),
    ]
    if initial_scene_path is not None:
        cmd.extend(["--initial-scene", str(initial_scene_path)])
    elif initial_scene_source is not None:
        cmd.extend(["--initial-scene-source", initial_scene_source])
    if args.future_assets_path:
        cmd.extend(["--future-assets-path", args.future_assets_path])
    if args.asset_source != "3d-future":
        cmd.extend(["--asset-source", args.asset_source])
    if args.enable_physics:
        cmd.append("--enable-physics")
    if args.disable_physics_optimizer:
        cmd.append("--disable-physics-optimizer")
    if args.physics_models_base_path:
        cmd.extend(["--physics-models-base-path", args.physics_models_base_path])
    if args.physics_collision_tolerance != 0.0:
        cmd.extend(["--physics-collision-tolerance", str(args.physics_collision_tolerance)])
    if args.physics_max_issue_count != 3:
        cmd.extend(["--physics-max-issue-count", str(args.physics_max_issue_count)])
    if args.physics_optimizer_max_steps != 5:
        cmd.extend(["--physics-optimizer-max-steps", str(args.physics_optimizer_max_steps)])
    if args.physics_optimizer_shift_step != 0.2:
        cmd.extend(["--physics-optimizer-shift-step", str(args.physics_optimizer_shift_step)])
    if args.export_final_scene_glb:
        cmd.append("--export-final-scene-glb")
    return cmd


def run_command(cmd: list[str], *, cwd: Path, dry_run: bool) -> tuple[int, float]:
    print("\n" + "=" * 80)
    print("Command:")
    print(" ".join(subprocess.list2cmdline([part]) for part in cmd))
    if dry_run:
        return 0, 0.0
    start = time.time()
    completed = subprocess.run(cmd, cwd=cwd)
    return completed.returncode, round(time.time() - start, 2)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def collect_object_descriptions(scene: dict[str, Any]) -> list[str]:
    descriptions: list[str] = []
    for obj in scene.get("objects", []) if isinstance(scene.get("objects"), list) else []:
        if isinstance(obj, dict):
            desc = obj.get("desc")
            if isinstance(desc, str) and desc.strip():
                descriptions.append(desc.strip())
    return descriptions


def build_keyword_checks(
    descriptions: list[str],
    keywords: list[str],
    *,
    should_exist: bool,
) -> list[dict[str, Any]]:
    lowered = [item.lower() for item in descriptions]
    checks: list[dict[str, Any]] = []
    for keyword in keywords:
        keyword_lc = keyword.lower()
        matches = [desc for desc, desc_lc in zip(descriptions, lowered) if keyword_lc in desc_lc]
        checks.append(
            {
                "keyword": keyword,
                "passed": bool(matches) if should_exist else not matches,
                "matches": matches,
            }
        )
    return checks


def summarize_feedback(final_feedback: dict[str, Any]) -> dict[str, Any]:
    requirement_status = final_feedback.get("requirement_status", [])
    satisfied = 0
    unsatisfied = 0
    for item in requirement_status if isinstance(requirement_status, list) else []:
        if not isinstance(item, dict):
            continue
        if item.get("status") == "satisfied":
            satisfied += 1
        else:
            unsatisfied += 1
    return {
        "satisfied_count": satisfied,
        "unsatisfied_count": unsatisfied,
        "issue_count": len(final_feedback.get("issues", [])) if isinstance(final_feedback.get("issues"), list) else 0,
        "should_terminate": bool(final_feedback.get("should_terminate", False)),
        "terminate_reason": str(final_feedback.get("terminate_reason", "")),
    }


def evaluate_stage(stage_spec: dict[str, Any], final_scene: dict[str, Any], final_feedback: dict[str, Any]) -> dict[str, Any]:
    descriptions = collect_object_descriptions(final_scene)
    present_checks = build_keyword_checks(
        descriptions,
        list(stage_spec.get("expected_present_keywords", [])),
        should_exist=True,
    )
    absent_checks = build_keyword_checks(
        descriptions,
        list(stage_spec.get("expected_absent_keywords", [])),
        should_exist=False,
    )
    preserve_checks = build_keyword_checks(
        descriptions,
        list(stage_spec.get("preserve_keywords", [])),
        should_exist=True,
    )
    feedback_summary = summarize_feedback(final_feedback)
    keyword_pass = all(item["passed"] for item in [*present_checks, *absent_checks, *preserve_checks])
    return {
        "keyword_pass": keyword_pass,
        "object_count": len(descriptions),
        "object_descriptions": descriptions,
        "present_checks": present_checks,
        "absent_checks": absent_checks,
        "preserve_checks": preserve_checks,
        "feedback_summary": feedback_summary,
    }


def build_dry_run_eval() -> dict[str, Any]:
    return {
        "keyword_pass": "dry_run",
        "object_count": 0,
        "object_descriptions": [],
        "present_checks": [],
        "absent_checks": [],
        "preserve_checks": [],
        "feedback_summary": {
            "satisfied_count": 0,
            "unsatisfied_count": 0,
            "issue_count": 0,
            "should_terminate": False,
            "terminate_reason": "",
        },
    }


def find_latest_render_dir(render_root: Path) -> Path | None:
    if not render_root.exists():
        return None
    candidates: list[tuple[int, Path]] = []
    for path in render_root.iterdir():
        if not path.is_dir():
            continue
        match = re.search(r"turn_(\d+)", path.name)
        if not match:
            continue
        candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def resolve_render_paths(stage_output_dir: Path) -> dict[str, str]:
    render_dir = find_latest_render_dir(stage_output_dir / "render")
    if render_dir is None:
        return {"render_dir": "", "merged": "", "top": "", "diag": ""}
    merged = render_dir / "merged.png"
    top = render_dir / "top.png"
    diag = render_dir / "diag.png"
    return {
        "render_dir": str(render_dir),
        "merged": str(merged) if merged.exists() else "",
        "top": str(top) if top.exists() else "",
        "diag": str(diag) if diag.exists() else "",
    }


def make_before_after_compare(
    before_image_path: str,
    after_image_path: str,
    output_path: Path,
    *,
    before_label: str,
    after_label: str,
) -> str:
    if not before_image_path or not after_image_path:
        return ""
    before_path = Path(before_image_path)
    after_path = Path(after_image_path)
    if not before_path.exists() or not after_path.exists():
        return ""

    before_img = Image.open(before_path).convert("RGB")
    after_img = Image.open(after_path).convert("RGB")
    target_height = max(before_img.height, after_img.height)

    def fit_to_height(image: Image.Image, height: int) -> Image.Image:
        if image.height == height:
            return image
        width = max(1, int(round(image.width * (height / image.height))))
        return image.resize((width, height))

    before_fit = fit_to_height(before_img, target_height)
    after_fit = fit_to_height(after_img, target_height)

    header_height = 54
    gap = 24
    canvas_width = before_fit.width + after_fit.width + gap * 3
    canvas_height = target_height + header_height + gap * 2
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    draw.text((gap, 16), before_label, fill="black")
    draw.text((gap * 2 + before_fit.width, 16), after_label, fill="black")
    canvas.paste(before_fit, (gap, header_height))
    canvas.paste(after_fit, (gap * 2 + before_fit.width, header_height))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return str(output_path)


def stage_summary_from_result(
    *,
    run_exit: int,
    run_time_sec: float,
    stage_output_dir: Path,
    stage_spec: dict[str, Any],
    previous_merged_path: str,
    dry_run: bool,
) -> dict[str, Any]:
    if dry_run:
        return {
            "run_exit": run_exit,
            "run_time_sec": run_time_sec,
            "status": "dry_run",
            "stop_reason": "",
            "turn_count": 0,
            "final_scene_path": str(stage_output_dir / "debug" / "final_scene.json"),
            "final_feedback_path": str(stage_output_dir / "debug" / "final_feedback.json"),
            "final_working_memory_path": str(stage_output_dir / "debug" / "final_working_memory.json"),
            "render_paths": {
                "render_dir": "",
                "merged": str(stage_output_dir / "render" / "turn_0" / "merged.png"),
                "top": str(stage_output_dir / "render" / "turn_0" / "top.png"),
                "diag": str(stage_output_dir / "render" / "turn_0" / "diag.png"),
            },
            "final_glb_path": str(stage_output_dir / "render" / "exports" / "final_scene.glb"),
            "auto_eval": build_dry_run_eval(),
            "pending_requirement_count": 0,
            "before_after_compare_path": "",
        }

    result_payload = load_json(stage_output_dir / "result.json")
    result = result_payload.get("result", {}) if isinstance(result_payload, dict) else {}
    final_scene_path = stage_output_dir / "debug" / "final_scene.json"
    final_feedback_path = stage_output_dir / "debug" / "final_feedback.json"
    final_working_memory_path = stage_output_dir / "debug" / "final_working_memory.json"

    final_scene = load_json(final_scene_path)
    final_feedback = load_json(final_feedback_path)
    final_working_memory = load_json(final_working_memory_path)
    render_paths = resolve_render_paths(stage_output_dir)
    auto_eval = evaluate_stage(stage_spec, final_scene, final_feedback)
    compare_path = make_before_after_compare(
        previous_merged_path,
        render_paths.get("merged", ""),
        stage_output_dir / "before_after_compare.png",
        before_label="Previous Stage",
        after_label="Current Stage",
    )

    turns = result.get("turns", [])
    pending_requirement_count = len(final_working_memory.get("pending_requirement_ids", []))
    final_glb_path = ""
    if isinstance(turns, list) and turns:
        last_turn = turns[-1]
        if isinstance(last_turn, dict):
            render_artifact = last_turn.get("render_artifact", {})
            if isinstance(render_artifact, dict):
                final_glb_path = str(render_artifact.get("glb_path", "") or "")
    if not final_glb_path:
        initial_render_artifact = result.get("initial_render_artifact", {})
        if isinstance(initial_render_artifact, dict):
            final_glb_path = str(initial_render_artifact.get("glb_path", "") or "")
    return {
        "run_exit": run_exit,
        "run_time_sec": run_time_sec,
        "status": str(result.get("status", "")),
        "stop_reason": str(result.get("stop_reason", "")),
        "turn_count": len(turns) if isinstance(turns, list) else 0,
        "final_scene_path": str(final_scene_path),
        "final_feedback_path": str(final_feedback_path),
        "final_working_memory_path": str(final_working_memory_path),
        "render_paths": render_paths,
        "final_glb_path": final_glb_path,
        "auto_eval": auto_eval,
        "pending_requirement_count": pending_requirement_count,
        "before_after_compare_path": compare_path,
    }


def main() -> None:
    args = parse_args()
    benchmark_path = Path(args.benchmark_file).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run and (not args.base_url or not args.api_key or not args.model):
        raise ValueError(
            "Real VIGA benchmark runs require --base-url, --api-key, and --model, or matching OPENAI_* env vars."
        )

    benchmark_meta, all_cases = load_benchmark_file(benchmark_path)
    selected_cases = select_cases(all_cases, args.case_id, args.max_cases)
    if not selected_cases:
        raise ValueError("No cases selected.")

    write_selected_prompts(output_dir / "selected_prompts.tsv", selected_cases)

    benchmark_manifest: dict[str, Any] = {
        "benchmark_file": str(benchmark_path),
        "benchmark_name": benchmark_meta.get("benchmark_name", ""),
        "description": benchmark_meta.get("description", ""),
        "model": args.model,
        "selected_case_count": len(selected_cases),
        "cases": [],
        "dry_run": args.dry_run,
    }
    failures: list[dict[str, Any]] = []

    print(f"Benchmark file: {benchmark_path}")
    print(f"Output dir: {output_dir}")
    print(f"Selected cases: {len(selected_cases)}")

    for case_index, case_spec in enumerate(selected_cases, start=1):
        case_id = str(case_spec.get("case_id", f"case_{case_index}"))
        room_type = str(case_spec.get("room_type", ""))
        case_dir = output_dir / f"{case_index:02d}_{sanitize_name(case_id)}"
        case_dir.mkdir(parents=True, exist_ok=True)
        write_json(case_dir / "case_spec.json", case_spec)

        case_manifest: dict[str, Any] = {
            "index": case_index,
            "case_id": case_id,
            "room_type": room_type,
            "output_dir": str(case_dir),
            "stages": [],
        }

        create_prompt = str(case_spec.get("create_prompt", "")).strip()
        if not create_prompt:
            raise ValueError(f"Case '{case_id}' is missing create_prompt.")

        create_stage_spec = {
            "name": "create",
            "edit_type": "create",
            "prompt": create_prompt,
            "expected_present_keywords": list(case_spec.get("create_expected_present_keywords", [])),
            "expected_absent_keywords": list(case_spec.get("create_expected_absent_keywords", [])),
            "preserve_keywords": [],
        }
        create_stage_dir = case_dir / "stage1_create"
        create_source = str(case_spec.get("create_initial_scene_source", "llm"))
        create_max_turns = int(case_spec.get("create_max_turns", args.create_max_turns))
        create_cmd = build_viga_command(
            args,
            prompt=create_prompt,
            output_root=create_stage_dir,
            max_turns=create_max_turns,
            initial_scene_source=create_source,
        )
        create_run_exit, create_run_time = run_command(create_cmd, cwd=PROJECT_ROOT, dry_run=args.dry_run)
        create_summary = stage_summary_from_result(
            run_exit=create_run_exit,
            run_time_sec=create_run_time,
            stage_output_dir=create_stage_dir,
            stage_spec=create_stage_spec,
            previous_merged_path="",
            dry_run=args.dry_run,
        )
        create_record = {
            "stage_index": 1,
            "stage_name": "create",
            "stage_edit_type": "create",
            "prompt": create_prompt,
            **create_summary,
        }
        case_manifest["stages"].append(create_record)
        append_summary_row(
            output_dir / "summary.tsv",
            {
                "index": case_index,
                "case_id": case_id,
                "room_type": room_type,
                "stage_index": 1,
                "stage_name": "create",
                "stage_edit_type": "create",
                "run_exit": create_run_exit,
                "status": create_summary["status"],
                "stop_reason": create_summary["stop_reason"],
                "run_time_sec": create_run_time,
                "turn_count": create_summary["turn_count"],
                "satisfied_count": create_summary["auto_eval"]["feedback_summary"]["satisfied_count"],
                "unsatisfied_count": create_summary["auto_eval"]["feedback_summary"]["unsatisfied_count"],
                "pending_requirement_count": create_summary["pending_requirement_count"],
                "keyword_pass": create_summary["auto_eval"]["keyword_pass"],
                "before_after_compare_path": "",
                "final_scene_path": create_summary["final_scene_path"],
                "final_merged_path": create_summary["render_paths"]["merged"],
                "final_glb_path": create_summary["final_glb_path"],
                "output_dir": str(create_stage_dir),
                "prompt": create_prompt,
            },
        )

        previous_stage_dir = create_stage_dir
        previous_scene_path = Path(create_summary["final_scene_path"])
        previous_merged_path = create_summary["render_paths"]["merged"]

        if create_run_exit != 0:
            failures.append({"case_id": case_id, "stage_name": "create", "run_exit": create_run_exit})
            if not args.continue_on_error:
                write_json(case_dir / "case_manifest.json", case_manifest)
                benchmark_manifest["cases"].append(case_manifest)
                break

        stop_case = False
        for stage_offset, stage_spec in enumerate(case_spec.get("stages", []), start=2):
            stage_name = sanitize_name(str(stage_spec.get("name", f"edit_{stage_offset - 1}")))
            stage_prompt = str(stage_spec.get("prompt", "")).strip()
            if not stage_prompt:
                raise ValueError(f"Case '{case_id}' stage '{stage_name}' is missing prompt.")

            stage_dir = case_dir / f"stage{stage_offset}_{stage_name}"
            max_turns = int(stage_spec.get("max_turns", args.edit_max_turns))
            stage_cmd = build_viga_command(
                args,
                prompt=stage_prompt,
                output_root=stage_dir,
                max_turns=max_turns,
                initial_scene_path=previous_scene_path,
            )
            run_exit, run_time_sec = run_command(stage_cmd, cwd=PROJECT_ROOT, dry_run=args.dry_run)
            stage_summary = stage_summary_from_result(
                run_exit=run_exit,
                run_time_sec=run_time_sec,
                stage_output_dir=stage_dir,
                stage_spec=stage_spec,
                previous_merged_path=previous_merged_path,
                dry_run=args.dry_run,
            )
            stage_record = {
                "stage_index": stage_offset,
                "stage_name": stage_name,
                "stage_edit_type": str(stage_spec.get("edit_type", "")),
                "prompt": stage_prompt,
                "input_stage_dir": str(previous_stage_dir),
                "input_scene_path": str(previous_scene_path),
                **stage_summary,
            }
            case_manifest["stages"].append(stage_record)
            append_summary_row(
                output_dir / "summary.tsv",
                {
                    "index": case_index,
                    "case_id": case_id,
                    "room_type": room_type,
                    "stage_index": stage_offset,
                    "stage_name": stage_name,
                    "stage_edit_type": str(stage_spec.get("edit_type", "")),
                    "run_exit": run_exit,
                    "status": stage_summary["status"],
                    "stop_reason": stage_summary["stop_reason"],
                    "run_time_sec": run_time_sec,
                    "turn_count": stage_summary["turn_count"],
                    "satisfied_count": stage_summary["auto_eval"]["feedback_summary"]["satisfied_count"],
                    "unsatisfied_count": stage_summary["auto_eval"]["feedback_summary"]["unsatisfied_count"],
                    "pending_requirement_count": stage_summary["pending_requirement_count"],
                    "keyword_pass": stage_summary["auto_eval"]["keyword_pass"],
                    "before_after_compare_path": stage_summary["before_after_compare_path"],
                    "final_scene_path": stage_summary["final_scene_path"],
                    "final_merged_path": stage_summary["render_paths"]["merged"],
                    "final_glb_path": stage_summary["final_glb_path"],
                    "output_dir": str(stage_dir),
                    "prompt": stage_prompt,
                },
            )

            if run_exit != 0:
                failures.append({"case_id": case_id, "stage_name": stage_name, "run_exit": run_exit})
                if not args.continue_on_error:
                    stop_case = True
                    break

            previous_stage_dir = stage_dir
            previous_scene_path = Path(stage_summary["final_scene_path"])
            previous_merged_path = stage_summary["render_paths"]["merged"]

        write_json(case_dir / "case_manifest.json", case_manifest)
        benchmark_manifest["cases"].append(case_manifest)
        if stop_case:
            break

    benchmark_manifest["failures"] = failures
    write_json(output_dir / "benchmark_manifest.json", benchmark_manifest)
    if failures:
        write_json(output_dir / "failures.json", failures)
        if not args.continue_on_error:
            sys.exit(1)


if __name__ == "__main__":
    main()
