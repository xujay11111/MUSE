import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.registry import (
    DEFAULT_REGISTRY_PREFIX,
    DEFAULT_SBERT_MODEL_PATH,
    SbertTextEncoder,
    build_record_for_new_asset,
    upsert_record,
    write_registry,
)


def _load_extra_metadata(extra_metadata_path: Path | None) -> dict:
    if extra_metadata_path is None:
        return {}
    with extra_metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process a single new asset into the unified registry format and append it to the registry."
    )
    parser.add_argument("--registry-prefix", type=Path, default=DEFAULT_REGISTRY_PREFIX)
    parser.add_argument("--asset-id", type=str, required=True)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--source", type=str, default="custom")
    parser.add_argument("--caption", type=str, default=None)
    parser.add_argument("--category", type=str, default=None)
    parser.add_argument("--tag", action="append", default=None, help="Repeatable tag field.")
    parser.add_argument("--annotation-path", type=Path, default=None)
    parser.add_argument("--render-path", type=Path, default=None)
    parser.add_argument("--bbox-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    parser.add_argument("--extra-metadata-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_SBERT_MODEL_PATH)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override for SBERT, e.g. cpu or cuda.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print(f"loading SBERT model from {args.model_path}", flush=True)
    encoder = SbertTextEncoder(model_path=args.model_path, device=args.device)
    record, embedding = build_record_for_new_asset(
        asset_id=args.asset_id,
        asset_dir=args.asset_dir,
        source=args.source,
        encoder=encoder,
        caption=args.caption,
        category=args.category,
        tags=args.tag,
        render_path=args.render_path,
        bbox_xyz=list(args.bbox_xyz) if args.bbox_xyz is not None else None,
        annotation_path=args.annotation_path,
        extra_metadata=_load_extra_metadata(args.extra_metadata_path),
    )

    if args.dry_run:
        preview = record.to_dict()
        preview["text_embedding_shape"] = list(np.asarray(embedding).shape)
        print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
        return

    manifest, records, embeddings, index = upsert_record(
        prefix=args.registry_prefix,
        record=record,
        embedding=embedding,
        embedding_model="sentence-transformers/all-mpnet-base-v2",
    )
    paths = write_registry(
        prefix=args.registry_prefix,
        manifest=manifest,
        records=records,
        embeddings=embeddings,
    )

    preview = record.to_dict()
    preview["text_embedding_index"] = index
    preview["registry_manifest_path"] = str(paths["manifest"])
    preview["registry_records_path"] = str(paths["records"])
    preview["registry_embeddings_path"] = str(paths["embeddings"])
    print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
