import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from PIL import UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets.json"
DEFAULT_ASSETS_ROOT = PROJECT_ROOT.parent / "SceneReVis" / "3D-FUTURE-model"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets_clip_features.pkl"
DEFAULT_RENDER_ROOT = PROJECT_ROOT / "test_outputs" / "3dfuture_multiview_renders"
DEFAULT_PRETRAINED_PATH = (
    PROJECT_ROOT
    / "third_party"
    / "openclip-vit-l-14-laion2b-s32b-b82k"
    / "open_clip_pytorch_model.bin"
)


def parse_angles(angles: str) -> list[float]:
    return [float(value.strip()) for value in angles.split(",") if value.strip()]


def load_records(
    metadata_path: Path,
    assets_root: Path,
    render_root: Path,
    image_mode: str,
    angles: list[float],
    explicit_ids: list[str] | None,
    num_shards: int,
    shard_index: int,
    limit: int = 0,
) -> list[dict]:
    if num_shards <= 0:
        raise ValueError("--num-shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")

    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    records: list[dict] = []
    items = [(jid, metadata[jid]) for jid in explicit_ids] if explicit_ids else list(metadata.items())
    if num_shards > 1:
        items = [item for index, item in enumerate(items) if index % num_shards == shard_index]
    for index, (jid, item) in enumerate(items):
        if limit > 0 and index >= limit:
            break
        asset_dir = assets_root / jid
        summary = (item.get("summary") or "").strip() or "Indoor furniture asset."
        if image_mode == "preview_image":
            image_paths = [asset_dir / "image.jpg"]
            if not image_paths[0].is_file():
                image_paths = [asset_dir / "image.png"]
            if not image_paths[0].is_file():
                continue
        elif image_mode == "multiview_render":
            render_dir = render_root / jid
            image_paths = [render_dir / f"view_{int(angle):03d}.png" for angle in angles]
            if not all(path.is_file() for path in image_paths):
                continue
        else:
            raise ValueError(f"Unsupported image mode: {image_mode}")
        records.append(
            {
                "jid": jid,
                "summary": summary,
                "image_paths": image_paths,
            }
        )
    return records


def encode_records(
    records: list[dict],
    batch_size: int,
    device: str,
    model_name: str,
    pretrained: str,
    pretrained_path: Path | None,
    image_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    import open_clip

    pretrained_source = str(pretrained_path) if pretrained_path is not None else pretrained
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        model_name=model_name,
        pretrained=pretrained_source,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    clip_model.eval()

    img_batches: list[np.ndarray] = []
    text_batches: list[np.ndarray] = []
    kept_records: list[dict] = []
    skipped_records: list[dict] = []
    total_batches = math.ceil(len(records) / batch_size)
    view_count = len(records[0]["image_paths"])

    with torch.no_grad():
        for batch_index, start in enumerate(range(0, len(records), batch_size), start=1):
            end = min(start + batch_size, len(records))
            batch = records[start:end]

            images = []
            valid_batch = []
            for record in batch:
                try:
                    record_images = []
                    for image_path in record["image_paths"]:
                        with Image.open(image_path) as image:
                            image.load()
                            record_images.append(preprocess(image.convert("RGB")))
                except (OSError, UnidentifiedImageError) as exc:
                    skipped_records.append(
                        {
                            "jid": record["jid"],
                            "image_paths": [str(path) for path in record["image_paths"]],
                            "error": str(exc),
                        }
                    )
                    print(f"skip corrupted renders for {record['jid']}: {exc}", flush=True)
                    continue

                images.extend(record_images)
                valid_batch.append(record)

            if not valid_batch:
                print(f"batch {batch_index}/{total_batches} skipped entirely due to unreadable images", flush=True)
                continue

            image_tensor = torch.stack(images, dim=0).to(device)
            text_tensor = tokenizer([record["summary"] for record in valid_batch]).to(device)

            image_features = clip_model.encode_image(image_tensor).detach().cpu().numpy().astype(np.float16)
            text_features = clip_model.encode_text(text_tensor).detach().cpu().numpy().astype(np.float16)

            image_features = image_features.reshape(len(valid_batch), view_count, image_features.shape[-1])
            img_batches.append(image_features)
            text_batches.append(text_features)
            kept_records.extend(valid_batch)
            print(
                f"encoded batch {batch_index}/{total_batches} ({len(kept_records)}/{len(records)}) image_mode={image_mode}",
                flush=True,
            )

    if not kept_records:
        raise RuntimeError("No valid records remained after filtering unreadable images.")

    return (
        np.concatenate(img_batches, axis=0),
        np.concatenate(text_batches, axis=0),
        kept_records,
        skipped_records,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build OpenCLIP features for 3D-FUTURE preview images or multiview renders."
    )
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--assets-root", type=Path, default=DEFAULT_ASSETS_ROOT)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--render-root", type=Path, default=DEFAULT_RENDER_ROOT)
    parser.add_argument(
        "--image-mode",
        choices=("preview_image", "multiview_render"),
        default="preview_image",
    )
    parser.add_argument("--asset-id", action="append", default=None)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--angles", type=str, default="0,45,315")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-name", type=str, default="ViT-L-14")
    parser.add_argument("--pretrained", type=str, default="laion2b_s32b_b82k")
    parser.add_argument(
        "--pretrained-path",
        type=Path,
        default=DEFAULT_PRETRAINED_PATH if DEFAULT_PRETRAINED_PATH.is_file() else None,
        help="Optional local OpenCLIP weight path. When set, it is used instead of downloading by tag.",
    )
    args = parser.parse_args()
    angles = parse_angles(args.angles)

    print(f"loading metadata from {args.metadata_path}", flush=True)
    records = load_records(
        metadata_path=args.metadata_path,
        assets_root=args.assets_root,
        render_root=args.render_root,
        image_mode=args.image_mode,
        angles=angles,
        explicit_ids=args.asset_id,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        limit=args.limit,
    )
    print(
        f"loaded {len(records)} assets with image_mode={args.image_mode} from {args.assets_root} shard_index={args.shard_index}/{args.num_shards}",
        flush=True,
    )
    if not records:
        raise RuntimeError(f"No assets with usable {args.image_mode} inputs were found.")

    img_features, text_features, kept_records, skipped_records = encode_records(
        records=records,
        batch_size=args.batch_size,
        device=args.device,
        model_name=args.model_name,
        pretrained=args.pretrained,
        pretrained_path=args.pretrained_path,
        image_mode=args.image_mode,
    )

    payload = {
        "jids": [record["jid"] for record in kept_records],
        "summaries": [record["summary"] for record in kept_records],
        "image_paths": [[str(path) for path in record["image_paths"]] for record in kept_records],
        "img_features": img_features,
        "text_features": text_features,
        "model_name": args.model_name,
        "pretrained": args.pretrained,
        "pretrained_path": str(args.pretrained_path) if args.pretrained_path is not None else None,
        "image_mode": args.image_mode,
        "view_names": (
            [f"view_{int(angle):03d}.png" for angle in angles]
            if args.image_mode == "multiview_render"
            else ["image.jpg"]
        ),
        "skipped_records": skipped_records,
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("wb") as handle:
        pickle.dump(payload, handle)
    print(f"saved clip features to {args.output_path}", flush=True)
    print(
        f"img_features_shape={img_features.shape} text_features_shape={text_features.shape}",
        flush=True,
    )
    print(f"kept_records={len(kept_records)} skipped_records={len(skipped_records)}", flush=True)


if __name__ == "__main__":
    main()
