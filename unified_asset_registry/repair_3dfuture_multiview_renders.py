import argparse
import json
import shutil
import sys
from pathlib import Path

from PIL import Image
from PIL import UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.render_3dfuture_multiviews import DEFAULT_ASSETS_ROOT
from unified_asset_registry.render_3dfuture_multiviews import DEFAULT_BLENDER_BIN
from unified_asset_registry.render_3dfuture_multiviews import DEFAULT_BLENDER_SCRIPT
from unified_asset_registry.render_3dfuture_multiviews import DEFAULT_METADATA_PATH
from unified_asset_registry.render_3dfuture_multiviews import DEFAULT_OUTPUT_ROOT
from unified_asset_registry.render_3dfuture_multiviews import load_asset_ids
from unified_asset_registry.render_3dfuture_multiviews import render_asset
from unified_asset_registry.render_3dfuture_multiviews import resolve_asset_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate 3D-FUTURE multiview renders and optionally rerender only the broken assets."
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--blender-bin", type=str, default=DEFAULT_BLENDER_BIN)
    parser.add_argument("--blender-script", type=Path, default=DEFAULT_BLENDER_SCRIPT)
    parser.add_argument("--asset-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--angles", type=str, default="0,45,315")
    parser.add_argument("--elevation", type=float, default=20.0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--render-engine", choices=("BLENDER_EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--cycles-samples", type=int, default=8)
    parser.add_argument("--gpu-device-type", type=str, default="AUTO")
    parser.add_argument("--rerender-bad", action="store_true")
    parser.add_argument("--report-json", type=Path, default=None)
    return parser.parse_args()


def expected_view_paths(render_root: Path, asset_id: str, angles: str) -> list[Path]:
    return [
        render_root / asset_id / f"view_{int(float(value.strip())):03d}.png"
        for value in angles.split(",")
        if value.strip()
    ]


def validate_image(image_path: Path) -> None:
    with Image.open(image_path) as image:
        image.load()


def inspect_asset(render_root: Path, asset_id: str, angles: str) -> dict | None:
    issues = []
    image_paths = expected_view_paths(render_root, asset_id, angles)

    for image_path in image_paths:
        if not image_path.is_file():
            issues.append(
                {
                    "path": str(image_path),
                    "issue": "missing",
                }
            )
            continue
        try:
            validate_image(image_path)
        except (OSError, UnidentifiedImageError) as exc:
            issues.append(
                {
                    "path": str(image_path),
                    "issue": "unreadable",
                    "error": str(exc),
                }
            )

    if not issues:
        return None

    return {
        "asset_id": asset_id,
        "issues": issues,
    }


def rerender_asset(asset_id: str, args: argparse.Namespace) -> None:
    output_dir = args.render_root / asset_id
    if output_dir.exists():
        shutil.rmtree(output_dir)

    asset_path = resolve_asset_path(args.assets_root, asset_id)
    render_asset(
        blender_bin=args.blender_bin,
        blender_script=args.blender_script.expanduser().resolve(),
        asset_path=asset_path,
        output_dir=output_dir,
        angles=args.angles,
        elevation=args.elevation,
        resolution=args.resolution,
        render_engine=args.render_engine,
        cycles_samples=args.cycles_samples,
        gpu_device_type=args.gpu_device_type,
    )


def main() -> None:
    args = parse_args()
    args.render_root.mkdir(parents=True, exist_ok=True)

    asset_ids = load_asset_ids(
        metadata_path=args.metadata_path,
        explicit_ids=args.asset_id,
        limit=args.limit,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print(
        f"validate_target_count={len(asset_ids)} shard_index={args.shard_index}/{args.num_shards}",
        flush=True,
    )

    bad_assets = []
    for asset_id in asset_ids:
        result = inspect_asset(args.render_root, asset_id, args.angles)
        if result is None:
            continue
        bad_assets.append(result)
        issue_summary = ", ".join(
            f"{Path(issue['path']).name}:{issue['issue']}" for issue in result["issues"]
        )
        print(f"bad asset {asset_id} -> {issue_summary}", flush=True)

    repaired = []
    if args.rerender_bad:
        for item in bad_assets:
            asset_id = item["asset_id"]
            print(f"rerendering bad asset {asset_id}", flush=True)
            rerender_asset(asset_id, args)
            repaired.append(asset_id)

        still_bad = []
        for asset_id in repaired:
            result = inspect_asset(args.render_root, asset_id, args.angles)
            if result is not None:
                still_bad.append(result)
        if still_bad:
            raise RuntimeError(f"{len(still_bad)} assets remain broken after rerender.")
        print(f"repaired_assets={len(repaired)}", flush=True)

    report = {
        "checked_assets": len(asset_ids),
        "bad_assets": bad_assets,
        "bad_asset_count": len(bad_assets),
        "repaired_assets": repaired,
    }

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with args.report_json.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"saved report to {args.report_json}", flush=True)

    print(f"bad_asset_count={len(bad_assets)}", flush=True)


if __name__ == "__main__":
    main()
