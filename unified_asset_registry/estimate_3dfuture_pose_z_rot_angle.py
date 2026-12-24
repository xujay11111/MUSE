import argparse
import json
import math
import pickle
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets.json"
DEFAULT_ASSETS_ROOT = PROJECT_ROOT.parent / "SceneReVis" / "3D-FUTURE-model"
DEFAULT_RENDER_ROOT = PROJECT_ROOT / "test_outputs" / "front_estimate_renders"
DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "test_outputs" / "estimate_3dfuture_pose_z_rot_angle.json"
DEFAULT_PRETRAINED_PATH = (
    PROJECT_ROOT
    / "third_party"
    / "openclip-vit-l-14-laion2b-s32b-b82k"
    / "open_clip_pytorch_model.bin"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate 3D-FUTURE pose_z_rot_angle from preview images and multiview renders."
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_RENDER_ROOT)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--asset-id", action="append", default=None)
    parser.add_argument("--sample-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--angles", type=str, default="0,45,90,135,180,225,270,315")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", type=str, default="ViT-L-14")
    parser.add_argument("--pretrained", type=str, default="laion2b_s32b_b82k")
    parser.add_argument("--pretrained-path", type=Path, default=DEFAULT_PRETRAINED_PATH if DEFAULT_PRETRAINED_PATH.is_file() else None)
    return parser.parse_args()


def select_asset_ids(metadata_path: Path, asset_ids: list[str] | None, sample_size: int, seed: int) -> list[str]:
    if asset_ids:
        return asset_ids
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    rng = random.Random(seed)
    return rng.sample(list(metadata.keys()), k=min(sample_size, len(metadata)))


def load_image(path: Path):
    with Image.open(path) as image:
        return image.convert("RGB")


def encode_images(
    preprocess,
    clip_model,
    device: str,
    image_paths: list[Path],
) -> np.ndarray:
    tensors = [preprocess(load_image(path)) for path in image_paths]
    batch = torch.stack(tensors, dim=0).to(device)
    with torch.no_grad():
        features = clip_model.encode_image(batch)
    features = features.detach().cpu().numpy().astype(np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return features / norms


def estimate_for_asset(
    asset_id: str,
    assets_root: Path,
    render_root: Path,
    angles: list[float],
    preprocess,
    clip_model,
    device: str,
) -> dict:
    preview_path = assets_root / asset_id / "image.jpg"
    if not preview_path.is_file():
        preview_path = assets_root / asset_id / "image.png"
    if not preview_path.is_file():
        raise FileNotFoundError(f"Preview image missing for {asset_id}")

    render_dir = render_root / asset_id
    render_paths = [render_dir / f"view_{int(angle):03d}.png" for angle in angles]
    missing = [str(path) for path in render_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing renders for {asset_id}: {missing}")

    preview_feature = encode_images(
        preprocess=preprocess,
        clip_model=clip_model,
        device=device,
        image_paths=[preview_path],
    )[0]
    render_features = encode_images(
        preprocess=preprocess,
        clip_model=clip_model,
        device=device,
        image_paths=render_paths,
    )

    scores = render_features @ preview_feature
    best_index = int(np.argmax(scores))
    best_angle = float(angles[best_index])
    estimated_pose = float((-math.radians(best_angle)) % (2 * math.pi))
    return {
        "asset_id": asset_id,
        "preview_path": str(preview_path),
        "render_dir": str(render_dir),
        "best_angle_deg": best_angle,
        "estimated_pose_z_rot_angle_rad": estimated_pose,
        "scores_by_angle": {
            f"{float(angle):.1f}": float(score) for angle, score in zip(angles, scores)
        },
    }


def summarize(results: list[dict]) -> dict:
    if not results:
        return {"count": 0, "best_angle_histogram": {}, "pose_radians_histogram": {}}
    angle_counter = Counter(f"{item['best_angle_deg']:.1f}" for item in results)
    pose_counter = Counter(f"{item['estimated_pose_z_rot_angle_rad']:.4f}" for item in results)
    return {
        "count": len(results),
        "best_angle_histogram": dict(angle_counter),
        "pose_radians_histogram": dict(pose_counter),
    }


def main() -> None:
    args = parse_args()
    import open_clip

    pretrained_source = str(args.pretrained_path) if args.pretrained_path is not None else args.pretrained
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=args.model_name,
        pretrained=pretrained_source,
        device=args.device,
    )
    clip_model.eval()

    angles = [float(value.strip()) for value in args.angles.split(",") if value.strip()]
    asset_ids = select_asset_ids(args.metadata_path, args.asset_id, args.sample_size, args.seed)

    results = []
    errors = []
    for asset_id in asset_ids:
        try:
            results.append(
                estimate_for_asset(
                    asset_id=asset_id,
                    assets_root=args.assets_root,
                    render_root=args.render_root,
                    angles=angles,
                    preprocess=preprocess,
                    clip_model=clip_model,
                    device=args.device,
                )
            )
            print(f"estimated pose for {asset_id}", flush=True)
        except Exception as exc:  # noqa: BLE001
            errors.append({"asset_id": asset_id, "error": str(exc)})
            print(f"failed for {asset_id}: {exc}", flush=True)

    report = {
        "angles": angles,
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "pretrained_path": str(args.pretrained_path) if args.pretrained_path is not None else None,
        "sampled_asset_ids": asset_ids,
        "results": results,
        "errors": errors,
        "summary": summarize(results),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"saved report to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
