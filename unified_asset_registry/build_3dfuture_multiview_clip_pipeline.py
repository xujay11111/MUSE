import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RENDER_SCRIPT = PROJECT_ROOT / "unified_asset_registry" / "render_3dfuture_multiviews.py"
DEFAULT_BUILD_SCRIPT = PROJECT_ROOT / "unified_asset_registry" / "build_3dfuture_clip_features.py"
DEFAULT_RENDER_ROOT = PROJECT_ROOT / "test_outputs" / "3dfuture_multiview_renders"
DEFAULT_FEATURE_OUTPUT = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets_clip_multiview_features.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render missing 3D-FUTURE multiview images and then build multiview CLIP features."
    )
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--render-script", type=Path, default=DEFAULT_RENDER_SCRIPT)
    parser.add_argument("--build-script", type=Path, default=DEFAULT_BUILD_SCRIPT)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_RENDER_ROOT)
    parser.add_argument("--feature-output-path", type=Path, default=DEFAULT_FEATURE_OUTPUT)
    parser.add_argument("--asset-id", action="append", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--angles", type=str, default="0,45,315")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--elevation", type=float, default=20.0)
    parser.add_argument("--render-engine", choices=("BLENDER_EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--cycles-samples", type=int, default=32)
    parser.add_argument("--gpu-device-type", type=str, default="AUTO")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--metadata-path", type=Path, default=None)
    parser.add_argument("--assets-root", type=Path, default=None)
    parser.add_argument("--pretrained-path", type=Path, default=None)
    parser.add_argument("--skip-existing-renders", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--skip-encode", action="store_true")
    return parser.parse_args()


def append_common_selection_args(cmd: list[str], args: argparse.Namespace) -> None:
    if args.asset_id:
        for asset_id in args.asset_id:
            cmd.extend(["--asset-id", asset_id])
    if args.limit > 0:
        cmd.extend(["--limit", str(args.limit)])
    cmd.extend(["--num-shards", str(args.num_shards), "--shard-index", str(args.shard_index)])
    if args.metadata_path is not None:
        cmd.extend(["--metadata-path", str(args.metadata_path)])
    if args.assets_root is not None:
        cmd.extend(["--assets-root", str(args.assets_root)])


def run_render_step(args: argparse.Namespace) -> None:
    cmd = [
        args.python_bin,
        str(args.render_script),
        "--output-root",
        str(args.render_root),
        "--angles",
        args.angles,
        "--resolution",
        str(args.resolution),
        "--elevation",
        str(args.elevation),
        "--render-engine",
        args.render_engine,
        "--cycles-samples",
        str(args.cycles_samples),
        "--gpu-device-type",
        args.gpu_device_type,
        "--max-workers",
        str(args.max_workers),
    ]
    append_common_selection_args(cmd, args)
    if args.skip_existing_renders:
        cmd.append("--skip-existing")

    print("running render step:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_encode_step(args: argparse.Namespace) -> None:
    cmd = [
        args.python_bin,
        str(args.build_script),
        "--image-mode",
        "multiview_render",
        "--render-root",
        str(args.render_root),
        "--angles",
        args.angles,
        "--batch-size",
        str(args.batch_size),
        "--output-path",
        str(args.feature_output_path),
    ]
    append_common_selection_args(cmd, args)
    if args.device is not None:
        cmd.extend(["--device", args.device])
    if args.pretrained_path is not None:
        cmd.extend(["--pretrained-path", str(args.pretrained_path)])

    print("running encode step:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    if not args.render_script.is_file():
        raise FileNotFoundError(f"Render script not found: {args.render_script}")
    if not args.build_script.is_file():
        raise FileNotFoundError(f"Feature build script not found: {args.build_script}")
    if args.skip_render and args.skip_encode:
        raise ValueError("Nothing to do: both --skip-render and --skip-encode are set.")

    if not args.skip_render:
        run_render_step(args)
    if not args.skip_encode:
        run_encode_step(args)


if __name__ == "__main__":
    main()
