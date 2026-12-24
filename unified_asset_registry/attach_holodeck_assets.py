import argparse
import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.registry import DEFAULT_REGISTRY_PREFIX
from unified_asset_registry.registry import UnifiedAssetRecord
from unified_asset_registry.registry import load_clip_features
from unified_asset_registry.registry import load_registry
from unified_asset_registry.registry import make_asset_key
from unified_asset_registry.registry import normalize_holodeck_size_to_meters
from unified_asset_registry.registry import write_registry


DEFAULT_HOLODECK_ROOT = Path(
    os.environ.get("HOLODECK_DATASET_ROOT", "")
    or os.environ.get("MUSE_HOLODECK_DATASET_ROOT", "")
    or "./datasets/holodeck/2023_09_23"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Attach Holodeck long-tail assets to the unified asset registry."
    )
    parser.add_argument("--registry-prefix", type=Path, default=DEFAULT_REGISTRY_PREFIX)
    parser.add_argument("--holodeck-root", type=Path, default=DEFAULT_HOLODECK_ROOT)
    parser.add_argument("--source", type=str, default="holodeck-longtail")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--replace-source",
        action="store_true",
        help="Replace existing records from the same source instead of failing.",
    )
    return parser.parse_args()


def _load_json_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _load_pickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle)


def _make_holodeck_tags(annotation: dict) -> list[str]:
    tags = []
    ref_category = annotation.get("ref_category")
    if isinstance(ref_category, str) and ref_category.strip():
        tags.append(ref_category.strip())
    for key in ("onFloor", "onWall", "onObject", "onCeiling"):
        if annotation.get(key) is True:
            tags.append(key)
    return sorted(set(tags))


def _make_holodeck_caption(annotation: dict, asset_id: str) -> tuple[str, str]:
    for key in ("description", "description_auto"):
        value = annotation.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), f"annotation:{key}"
    category = annotation.get("category")
    if isinstance(category, str) and category.strip():
        return f"{category.strip()} asset.", "annotation:category_template"
    return f"Objathor asset with identifier {asset_id}.", "template"


def _make_render_path(asset_dir: Path, asset_id: str) -> tuple[str, str]:
    pkl_path = asset_dir / f"{asset_id}.pkl.gz"
    if pkl_path.is_file():
        return str(pkl_path.resolve()), "objathor_asset_pickle"
    return str(asset_dir.resolve()), "asset_dir"


def _flatten_numeric_list(values) -> list[float]:
    flattened = []
    if isinstance(values, (list, tuple)):
        for value in values:
            flattened.extend(_flatten_numeric_list(value))
    else:
        flattened.append(float(values))
    return flattened


def _resolve_holodeck_bbox_xyz(annotation: dict) -> tuple[list[float], str]:
    raw_size = annotation.get("size")
    if isinstance(raw_size, list):
        flat = _flatten_numeric_list(raw_size)
        if len(flat) == 3:
            return normalize_holodeck_size_to_meters(flat)
        if len(flat) == 6:
            extents = [abs(flat[1] - flat[0]), abs(flat[3] - flat[2]), abs(flat[5] - flat[4])]
            bbox_xyz, bbox_source = normalize_holodeck_size_to_meters(extents)
            return bbox_xyz, f"{bbox_source}:from_pairs"
        if len(flat) >= 3 and len(flat) % 3 == 0:
            array = np.asarray(flat, dtype=np.float32).reshape(-1, 3)
            bbox_xyz, bbox_source = normalize_holodeck_size_to_meters(np.median(array, axis=0).tolist())
            return bbox_xyz, f"{bbox_source}:from_rows"

    thor_metadata = annotation.get("thor_metadata")
    if isinstance(thor_metadata, dict):
        asset_metadata = thor_metadata.get("assetMetadata")
        if isinstance(asset_metadata, dict):
            bbox = asset_metadata.get("boundingBox")
            if isinstance(bbox, dict):
                if all(axis in bbox for axis in ("x", "y", "z")):
                    return normalize_holodeck_size_to_meters([bbox["x"], bbox["y"], bbox["z"]])
                mins = bbox.get("min")
                maxs = bbox.get("max")
                if isinstance(mins, dict) and isinstance(maxs, dict):
                    extents = [
                        float(maxs["x"]) - float(mins["x"]),
                        float(maxs["y"]) - float(mins["y"]),
                        float(maxs["z"]) - float(mins["z"]),
                    ]
                    bbox_xyz, bbox_source = normalize_holodeck_size_to_meters(extents)
                    return bbox_xyz, f"{bbox_source}:thor_minmax"

    raise ValueError("Unable to resolve Holodeck bbox from annotation.")


def _build_holodeck_records(
    source: str,
    holodeck_root: Path,
    limit: int,
) -> tuple[list[UnifiedAssetRecord], np.ndarray, np.ndarray]:
    annotations_path = holodeck_root / "annotations.json.gz"
    sbert_path = holodeck_root / "features" / "sbert_features.pkl"
    clip_path = holodeck_root / "features" / "clip_features.pkl"
    assets_root = holodeck_root / "assets"

    annotations = _load_json_gz(annotations_path)
    sbert_payload = _load_pickle(sbert_path)
    clip_payload = _load_pickle(clip_path)

    if sbert_payload["uids"] != clip_payload["uids"]:
        raise ValueError("Holodeck SBERT and CLIP uid order mismatch.")

    records: list[UnifiedAssetRecord] = []
    sbert_embeddings: list[np.ndarray] = []
    clip_image_embeddings: list[np.ndarray] = []

    total = len(sbert_payload["uids"])
    for index, asset_id in enumerate(sbert_payload["uids"]):
        if limit > 0 and index >= limit:
            break

        annotation = annotations.get(asset_id)
        if annotation is None:
            continue

        asset_dir = assets_root / asset_id
        if not asset_dir.is_dir():
            continue

        caption, caption_source = _make_holodeck_caption(annotation, asset_id)
        category = annotation.get("category")
        category = category.strip() if isinstance(category, str) and category.strip() else None
        try:
            bbox_xyz, bbox_source = _resolve_holodeck_bbox_xyz(annotation)
        except Exception:  # noqa: BLE001
            continue
        render_path, render_source = _make_render_path(asset_dir, asset_id)

        record = UnifiedAssetRecord(
            asset_key=make_asset_key(source, asset_id),
            asset_id=asset_id,
            source=source,
            render_path=render_path,
            bbox_xyz=bbox_xyz,
            caption=caption,
            category=category,
            tags=_make_holodeck_tags(annotation),
            metadata={
                "asset_dir": str(asset_dir.resolve()),
                "annotation_path": str(annotations_path.resolve()),
                "caption_source": caption_source,
                "category_source": "annotation:category" if category else None,
                "bbox_source": bbox_source,
                "render_source": render_source,
                "pose_z_rot_angle": annotation.get("pose_z_rot_angle"),
                "size_unit": "m",
                "requires_glb_resolution": True,
            },
        )
        records.append(record)
        sbert_embeddings.append(np.asarray(sbert_payload["text_features"][index], dtype=np.float32))
        clip_image_embeddings.append(np.asarray(clip_payload["img_features"][index], dtype=np.float16))

        if (index + 1) % 5000 == 0 or index + 1 == min(total, limit if limit > 0 else total):
            print(f"prepared {len(records)} holodeck records", flush=True)

    if not records:
        raise RuntimeError("No Holodeck records were prepared.")

    return (
        records,
        np.stack(sbert_embeddings, axis=0),
        np.stack(clip_image_embeddings, axis=0),
    )


def _filter_out_source(
    records: list[UnifiedAssetRecord],
    text_embeddings: np.ndarray,
    clip_image_embeddings: np.ndarray | None,
    clip_text_embeddings: np.ndarray | None,
    source: str,
) -> tuple[list[UnifiedAssetRecord], np.ndarray, np.ndarray | None, np.ndarray | None]:
    kept_records = [record for record in records if record.source != source]
    if len(kept_records) == len(records):
        _reconstruct_prefix_clip_indices(kept_records, clip_image_embeddings, clip_text_embeddings)
        return kept_records, text_embeddings, clip_image_embeddings, clip_text_embeddings

    kept_text_indices = [record.text_embedding_index for record in kept_records]
    filtered_text = text_embeddings[kept_text_indices] if kept_text_indices else np.zeros((0, text_embeddings.shape[1]))

    _reconstruct_prefix_clip_indices(kept_records, clip_image_embeddings, clip_text_embeddings)

    filtered_clip_images = None
    if clip_image_embeddings is not None:
        kept_clip_indices = [record.clip_image_feature_index for record in kept_records if record.clip_image_feature_index >= 0]
        filtered_clip_images = (
            clip_image_embeddings[kept_clip_indices]
            if kept_clip_indices
            else np.zeros((0,) + clip_image_embeddings.shape[1:], dtype=clip_image_embeddings.dtype)
        )
    filtered_clip_texts = None
    if clip_text_embeddings is not None:
        kept_clip_text_indices = [record.clip_text_feature_index for record in kept_records if record.clip_text_feature_index >= 0]
        filtered_clip_texts = (
            clip_text_embeddings[kept_clip_text_indices]
            if kept_clip_text_indices
            else np.zeros((0, clip_text_embeddings.shape[1]), dtype=clip_text_embeddings.dtype)
        )

    new_text_index = 0
    new_clip_index = 0
    for record in kept_records:
        if record.text_embedding_index >= 0:
            record.text_embedding_index = new_text_index
            new_text_index += 1
        if record.clip_image_feature_index >= 0:
            record.clip_image_feature_index = new_clip_index
            new_clip_index += 1
        if record.clip_text_feature_index >= 0:
            record.clip_text_feature_index = record.clip_image_feature_index

    return kept_records, filtered_text, filtered_clip_images, filtered_clip_texts


def _reconstruct_prefix_clip_indices(
    kept_records: list[UnifiedAssetRecord],
    clip_image_embeddings: np.ndarray | None,
    clip_text_embeddings: np.ndarray | None,
) -> None:
    if not kept_records or clip_image_embeddings is None:
        return
    if any(record.clip_image_feature_index >= 0 for record in kept_records):
        return
    if len(clip_image_embeddings) < len(kept_records):
        return

    assign_clip_text = clip_text_embeddings is not None and len(clip_text_embeddings) >= len(kept_records)
    for index, record in enumerate(kept_records):
        record.clip_image_feature_index = index
        record.clip_text_feature_index = index if assign_clip_text else -1


def main() -> None:
    args = parse_args()

    manifest, existing_records, existing_text_embeddings = load_registry(args.registry_prefix)
    if manifest is None:
        raise RuntimeError(f"Unified registry not found at prefix: {args.registry_prefix}")
    existing_clip_images, existing_clip_texts = load_clip_features(args.registry_prefix)

    if not args.replace_source and any(record.source == args.source for record in existing_records):
        raise RuntimeError(
            f"Source {args.source!r} already exists in registry. Use --replace-source to rebuild it."
        )

    base_records, base_text_embeddings, base_clip_images, base_clip_texts = _filter_out_source(
        records=existing_records,
        text_embeddings=existing_text_embeddings,
        clip_image_embeddings=existing_clip_images,
        clip_text_embeddings=existing_clip_texts,
        source=args.source,
    )

    new_records, new_text_embeddings, new_clip_images = _build_holodeck_records(
        source=args.source,
        holodeck_root=args.holodeck_root,
        limit=args.limit,
    )

    text_offset = len(base_records)
    clip_offset = 0 if base_clip_images is None else len(base_clip_images)
    for index, record in enumerate(new_records):
        record.text_embedding_index = text_offset + index
        record.clip_image_feature_index = clip_offset + index
        record.clip_text_feature_index = -1

    merged_records = base_records + new_records
    merged_text_embeddings = (
        np.concatenate([base_text_embeddings, new_text_embeddings], axis=0)
        if base_text_embeddings.size
        else new_text_embeddings
    )
    merged_clip_images = (
        np.concatenate([base_clip_images, new_clip_images], axis=0)
        if base_clip_images is not None and base_clip_images.size
        else new_clip_images
    )
    merged_clip_texts = base_clip_texts

    manifest = {
        **manifest,
        "version": max(int(manifest.get("version", 1)), 2),
        "record_count": len(merged_records),
        "sources": sorted({record.source for record in merged_records}),
        "clip_features": {
            **dict(manifest.get("clip_features") or {}),
            "holodeck_source": args.source,
            "combined_record_count": len(merged_records),
            "image_feature_shape": list(merged_clip_images.shape),
            "text_feature_shape": list(merged_clip_texts.shape) if merged_clip_texts is not None else None,
        },
        "holodeck_source": {
            "source": args.source,
            "record_count": len(new_records),
            "holodeck_root": str(args.holodeck_root.resolve()),
        },
    }

    paths = write_registry(
        prefix=args.registry_prefix,
        manifest=manifest,
        records=merged_records,
        embeddings=merged_text_embeddings,
        clip_image_embeddings=merged_clip_images,
        clip_text_embeddings=merged_clip_texts,
    )

    print(f"attached_holodeck_records={len(new_records)}", flush=True)
    print(f"merged_record_count={len(merged_records)}", flush=True)
    print(f"saved manifest to {paths['manifest']}", flush=True)
    print(f"saved records to {paths['records']}", flush=True)
    print(f"saved text embeddings to {paths['embeddings']}", flush=True)
    print(f"saved clip image embeddings to {paths['clip_image_embeddings']}", flush=True)
    print(f"saved clip text embeddings to {paths['clip_text_embeddings']}", flush=True)


if __name__ == "__main__":
    main()
