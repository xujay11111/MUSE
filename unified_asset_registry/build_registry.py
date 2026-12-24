import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.registry import (
    DEFAULT_3DFUTURE_METADATA_PATH,
    DEFAULT_3DFUTURE_SBERT_PATH,
    DEFAULT_REGISTRY_PREFIX,
    UNIFIED_REGISTRY_VERSION,
    load_3dfuture_records,
    write_registry,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap a unified asset registry from the existing 3D-FUTURE asset library."
    )
    parser.add_argument("--registry-prefix", type=Path, default=DEFAULT_REGISTRY_PREFIX)
    parser.add_argument("--metadata-path", type=Path, default=DEFAULT_3DFUTURE_METADATA_PATH)
    parser.add_argument("--sbert-embeds-path", type=Path, default=DEFAULT_3DFUTURE_SBERT_PATH)
    parser.add_argument(
        "--assets-root",
        type=Path,
        default=Path(os.environ["PTH_3DFUTURE_ASSETS"]) if os.environ.get("PTH_3DFUTURE_ASSETS") else None,
        help="Optional 3D-FUTURE assets root for resolving explicit render paths.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional asset limit for smoke tests.")
    args = parser.parse_args()

    print(f"loading 3D-FUTURE records from {args.metadata_path}", flush=True)
    records, embeddings = load_3dfuture_records(
        metadata_path=args.metadata_path,
        sbert_embeds_path=args.sbert_embeds_path,
        assets_root=args.assets_root,
        limit=args.limit,
    )
    for index, record in enumerate(records):
        record.text_embedding_index = index

    manifest = {
        "version": UNIFIED_REGISTRY_VERSION,
        "embedding_model": "sentence-transformers/all-mpnet-base-v2",
        "embedding_dim": int(embeddings.shape[1]) if embeddings.size else 0,
        "record_count": len(records),
        "sources": ["3d-future"],
    }
    paths = write_registry(
        prefix=args.registry_prefix,
        manifest=manifest,
        records=records,
        embeddings=embeddings,
    )

    print(f"saved manifest to {paths['manifest']}", flush=True)
    print(f"saved records to {paths['records']}", flush=True)
    print(f"saved embeddings to {paths['embeddings']}", flush=True)
    print(f"record_count={len(records)} embedding_shape={embeddings.shape}", flush=True)


if __name__ == "__main__":
    main()
