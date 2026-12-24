import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RENDER_CANDIDATES = (
    "raw_model.glb",
    "raw_model.obj",
    "normalized_model.obj",
)
DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets.json"
DEFAULT_ASSETS_ROOT = Path(os.environ.get("PTH_3DFUTURE_ASSETS", "./datasets/3D-FUTURE-model"))
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "3dfuture_multiview_renders"
DEFAULT_BLENDER_SCRIPT = PROJECT_ROOT / "unified_asset_registry" / "blender_render_asset_views.py"
DEFAULT_BLENDER_BIN = (
    os.environ.get("BLENDER_EXECUTABLE")
    or shutil.which("blender")
    or str(Path.home() / ".local" / "bin" / "blender")
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render multiview preview images for 3D-FUTURE assets.")
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--blender-bin", type=str, default=DEFAULT_BLENDER_BIN)
    parser.add_argument("--blender-script", type=Path, default=DEFAULT_BLENDER_SCRIPT)
    parser.add_argument("--asset-id", action="append", default=None, help="Repeatable explicit jid to render.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--angles", type=str, default="0,45,315")
    parser.add_argument("--elevation", type=float, default=20.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--render-engine", choices=("BLENDER_EEVEE", "CYCLES"), default="CYCLES")
    parser.add_argument("--cycles-samples", type=int, default=32)
    parser.add_argument("--gpu-device-type", type=str, default="AUTO")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def load_asset_ids(
    metadata_path: Path,
    explicit_ids: list[str] | None,
    limit: int,
    num_shards: int,
    shard_index: int,
) -> list[str]:
    if num_shards <= 0:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")

    if explicit_ids:
        asset_ids = explicit_ids[: limit] if limit > 0 else explicit_ids
    else:
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        asset_ids = list(metadata.keys())
        if limit > 0:
            asset_ids = asset_ids[:limit]
    if num_shards == 1:
        return asset_ids
    return [asset_id for index, asset_id in enumerate(asset_ids) if index % num_shards == shard_index]


def resolve_asset_path(assets_root: Path, asset_id: str) -> Path:
    asset_dir = assets_root / asset_id
    for filename in RENDER_CANDIDATES:
        if (asset_dir / filename).is_file():
            return asset_dir
    raise FileNotFoundError(f"No supported render mesh found for {asset_id} under {asset_dir}")


def output_complete(output_dir: Path, angles: str) -> bool:
    expected = [output_dir / f"view_{int(float(value.strip())):03d}.png" for value in angles.split(",") if value.strip()]
    return bool(expected) and all(path.is_file() for path in expected)


def render_asset(
    blender_bin: str,
    blender_script: Path,
    asset_path: Path,
    output_dir: Path,
    angles: str,
    elevation: float,
    resolution: int,
    render_engine: str,
    cycles_samples: int,
    gpu_device_type: str,
) -> None:
    cmd = [
        blender_bin,
        "--background",
        "--python",
        str(blender_script),
        "--",
        "--asset-path",
        str(asset_path),
        "--output-dir",
        str(output_dir),
        "--angles",
        angles,
        "--elevation",
        str(elevation),
        "--resolution",
        str(resolution),
        "--render-engine",
        render_engine,
        "--cycles-samples",
        str(cycles_samples),
        "--gpu-device-type",
        gpu_device_type,
    ]
    subprocess.run(cmd, check=True)
    if not output_complete(output_dir, angles):
        raise RuntimeError(f"Blender finished but expected renders were not produced in {output_dir}")


def render_one_asset(
    asset_id: str,
    args: argparse.Namespace,
) -> tuple[str, str]:
    output_dir = args.output_root / asset_id
    if args.skip_existing and output_complete(output_dir, args.angles):
        print(f"skip existing renders for {asset_id}", flush=True)
        return asset_id, "skipped"

    asset_path = resolve_asset_path(args.assets_root, asset_id)
    print(f"rendering {asset_id} from {asset_path}", flush=True)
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
    return asset_id, "rendered"


def main() -> None:
    args = parse_args()
    blender_script = args.blender_script.expanduser().resolve()
    if not blender_script.is_file():
        raise FileNotFoundError(f"Blender script not found: {blender_script}")
    if not shutil.which(args.blender_bin) and not Path(args.blender_bin).is_file():
        raise FileNotFoundError(
            f"Blender executable not found: {args.blender_bin}. "
            "Set BLENDER_EXECUTABLE or pass --blender-bin explicitly."
        )

    asset_ids = load_asset_ids(
        args.metadata_path,
        args.asset_id,
        args.limit,
        args.num_shards,
        args.shard_index,
    )
    print(
        f"render_target_count={len(asset_ids)} shard_index={args.shard_index}/{args.num_shards}",
        flush=True,
    )

    if args.max_workers <= 0:
        raise ValueError("--max-workers must be >= 1")

    rendered = 0
    skipped = 0
    if args.max_workers == 1:
        for asset_id in asset_ids:
            _, status = render_one_asset(asset_id, args)
            if status == "rendered":
                rendered += 1
            else:
                skipped += 1
    else:
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = {executor.submit(render_one_asset, asset_id, args): asset_id for asset_id in asset_ids}
            for future in as_completed(futures):
                asset_id = futures[future]
                try:
                    _, status = future.result()
                except Exception as exc:  # noqa: BLE001
                    raise RuntimeError(f"render failed for {asset_id}: {exc}") from exc
                if status == "rendered":
                    rendered += 1
                else:
                    skipped += 1

    print(f"rendered={rendered} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()
