import argparse
import pickle
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.registry import DEFAULT_REGISTRY_PREFIX
from unified_asset_registry.registry import load_clip_features
from unified_asset_registry.registry import load_registry
from unified_asset_registry.registry import write_registry


DEFAULT_CLIP_FEATURES_PATH = (
    PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets_clip_multiview_features.pkl"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach 3D-FUTURE multiview CLIP sidecar features to the unified asset registry."
    )
    parser.add_argument("--registry-prefix", type=Path, default=DEFAULT_REGISTRY_PREFIX)
    parser.add_argument("--clip-features-path", type=Path, default=DEFAULT_CLIP_FEATURES_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    manifest, records, embeddings = load_registry(args.registry_prefix)
    if manifest is None:
        raise RuntimeError(f"Unified registry not found at prefix: {args.registry_prefix}")

    with args.clip_features_path.open("rb") as handle:
        clip_payload = pickle.load(handle)

    clip_lookup = {jid: index for index, jid in enumerate(clip_payload["jids"])}

    attached = 0
    missing = []
    selected_clip_image_embeddings = []
    selected_clip_text_embeddings = []
    for record in records:
        if record.source != "3d-future":
            continue
        clip_index = clip_lookup.get(record.asset_id)
        if clip_index is None:
            missing.append(record.asset_id)
            record.clip_image_feature_index = -1
            record.clip_text_feature_index = -1
            continue
        new_clip_index = len(selected_clip_image_embeddings)
        record.clip_image_feature_index = new_clip_index
        record.clip_text_feature_index = new_clip_index
        selected_clip_image_embeddings.append(np.asarray(clip_payload["img_features"][clip_index], dtype=np.float16))
        selected_clip_text_embeddings.append(np.asarray(clip_payload["text_features"][clip_index], dtype=np.float16))
        attached += 1

    existing_clip_images, existing_clip_texts = load_clip_features(args.registry_prefix)
    clip_image_embeddings = (
        np.stack(selected_clip_image_embeddings, axis=0)
        if selected_clip_image_embeddings
        else existing_clip_images
    )
    clip_text_embeddings = (
        np.stack(selected_clip_text_embeddings, axis=0)
        if selected_clip_text_embeddings
        else existing_clip_texts
    )
    paths = write_registry(
        prefix=args.registry_prefix,
        manifest={
            **manifest,
            "version": max(int(manifest.get("version", 1)), 2),
            "clip_features": {
                "source": "3d-future",
                "image_mode": clip_payload.get("image_mode"),
                "view_names": clip_payload.get("view_names"),
                "model_name": clip_payload.get("model_name"),
                "pretrained": clip_payload.get("pretrained"),
                "pretrained_path": clip_payload.get("pretrained_path"),
                "record_count": int(attached),
                "image_feature_shape": list(clip_image_embeddings.shape) if clip_image_embeddings is not None else None,
                "text_feature_shape": list(clip_text_embeddings.shape) if clip_text_embeddings is not None else None,
            },
        },
        records=records,
        embeddings=embeddings,
        clip_image_embeddings=clip_image_embeddings,
        clip_text_embeddings=clip_text_embeddings,
    )

    print(f"attached_clip_records={attached}", flush=True)
    print(f"missing_clip_records={len(missing)}", flush=True)
    print(f"saved manifest to {paths['manifest']}", flush=True)
    print(f"saved records to {paths['records']}", flush=True)
    print(f"saved clip image embeddings to {paths['clip_image_embeddings']}", flush=True)
    print(f"saved clip text embeddings to {paths['clip_text_embeddings']}", flush=True)

    if missing:
        preview = ", ".join(missing[:10])
        print(f"missing_preview={preview}", flush=True)


if __name__ == "__main__":
    main()
