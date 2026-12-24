import argparse
import json
import pickle
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "metadata" / "model_info_3dfuture_assets_clip_multiview_features.pkl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge sharded 3D-FUTURE CLIP feature pickles.")
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--shard-path", action="append", type=Path, required=True)
    return parser.parse_args()


def load_metadata_order(metadata_path: Path) -> list[str]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return list(metadata.keys())


def main() -> None:
    args = parse_args()
    ordered_jids = load_metadata_order(args.metadata_path)

    shard_payloads = []
    for shard_path in args.shard_path:
        with shard_path.open("rb") as handle:
            shard_payloads.append(pickle.load(handle))

    by_jid: dict[str, dict] = {}
    model_name = None
    pretrained = None
    pretrained_path = None
    image_mode = None
    view_names = None

    for payload in shard_payloads:
        model_name = model_name or payload.get("model_name")
        pretrained = pretrained or payload.get("pretrained")
        pretrained_path = pretrained_path or payload.get("pretrained_path")
        image_mode = image_mode or payload.get("image_mode")
        view_names = view_names or payload.get("view_names")

        for index, jid in enumerate(payload["jids"]):
            by_jid[jid] = {
                "summary": payload["summaries"][index],
                "image_paths": payload["image_paths"][index],
                "img_features": payload["img_features"][index],
                "text_features": payload["text_features"][index],
            }

    merged_jids = [jid for jid in ordered_jids if jid in by_jid]
    if not merged_jids:
        raise RuntimeError("No shard records could be merged.")

    img_features = np.stack([by_jid[jid]["img_features"] for jid in merged_jids], axis=0)
    text_features = np.stack([by_jid[jid]["text_features"] for jid in merged_jids], axis=0)
    payload = {
        "jids": merged_jids,
        "summaries": [by_jid[jid]["summary"] for jid in merged_jids],
        "image_paths": [by_jid[jid]["image_paths"] for jid in merged_jids],
        "img_features": img_features,
        "text_features": text_features,
        "model_name": model_name,
        "pretrained": pretrained,
        "pretrained_path": pretrained_path,
        "image_mode": image_mode,
        "view_names": view_names,
        "merged_from_shards": [str(path) for path in args.shard_path],
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("wb") as handle:
        pickle.dump(payload, handle)

    print(
        f"merged {len(merged_jids)} assets from {len(args.shard_path)} shards into {args.output_path}",
        flush=True,
    )
    print(
        f"img_features_shape={img_features.shape} text_features_shape={text_features.shape}",
        flush=True,
    )


if __name__ == "__main__":
    main()
