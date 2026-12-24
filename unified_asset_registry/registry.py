from __future__ import annotations

import gzip
import json
import math
import os
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


UNIFIED_REGISTRY_VERSION = 2
DEFAULT_SBERT_MODEL_PATH = Path("third_party/sentence-transformers-all-mpnet-base-v2")
DEFAULT_REGISTRY_PREFIX = Path("metadata/unified_asset_registry")
DEFAULT_3DFUTURE_METADATA_PATH = Path("metadata/model_info_3dfuture_assets.json")
DEFAULT_3DFUTURE_SBERT_PATH = Path("metadata/model_info_3dfuture_assets_sbert_embeds.pickle")
RENDER_CANDIDATES = (
    "raw_model.glb",
    "raw_model.obj",
    "raw_model3.obj",
    "normalized_model.obj",
)


@dataclass(slots=True)
class UnifiedAssetRecord:
    asset_key: str
    asset_id: str
    source: str
    render_path: str
    bbox_xyz: list[float]
    caption: str
    category: str | None = None
    tags: list[str] = field(default_factory=list)
    text_embedding_index: int = -1
    clip_image_feature_index: int = -1
    clip_text_feature_index: int = -1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SbertTextEncoder:
    def __init__(self, model_path: Path = DEFAULT_SBERT_MODEL_PATH, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not model_path.is_dir():
            raise FileNotFoundError(f"SBERT model directory not found: {model_path}")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        self.device = device
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True).to(device)
        self.model.eval()

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        all_embeddings: list[np.ndarray] = []
        total_batches = math.ceil(len(texts) / batch_size)
        for batch_index, start in enumerate(range(0, len(texts), batch_size), start=1):
            end = min(start + batch_size, len(texts))
            encoded = self.tokenizer(
                texts[start:end],
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self._torch.inference_mode():
                outputs = self.model(**encoded)
                pooled = _mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                pooled = self._torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_embeddings.append(pooled.detach().cpu().to(self._torch.float32).numpy())
            print(
                f"[SbertTextEncoder] encoded batch {batch_index}/{total_batches} ({end}/{len(texts)})",
                flush=True,
            )
        return np.concatenate(all_embeddings, axis=0)


def _mean_pool(last_hidden_state: Any, attention_mask: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    masked = last_hidden_state * mask
    summed = masked.sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def make_asset_key(source: str, asset_id: str) -> str:
    return f"{source}::{asset_id}"


def resolve_registry_paths(prefix: Path) -> dict[str, Path]:
    prefix = Path(prefix)
    return {
        "manifest": prefix.with_name(f"{prefix.name}_manifest.json"),
        "records": prefix.with_name(f"{prefix.name}_records.jsonl"),
        "embeddings": prefix.with_name(f"{prefix.name}_text_embeddings.npy"),
        "clip_image_embeddings": prefix.with_name(f"{prefix.name}_clip_image_embeddings.npy"),
        "clip_text_embeddings": prefix.with_name(f"{prefix.name}_clip_text_embeddings.npy"),
    }


def resolve_render_path(asset_dir: Path, preferred_render_path: Path | None = None) -> tuple[Path, str]:
    if preferred_render_path is not None:
        preferred_render_path = preferred_render_path.expanduser().resolve()
        if not preferred_render_path.is_file():
            raise FileNotFoundError(f"Preferred render path not found: {preferred_render_path}")
        return preferred_render_path, preferred_render_path.name

    for filename in RENDER_CANDIDATES:
        candidate = asset_dir / filename
        if candidate.is_file():
            return candidate.resolve(), filename
    raise FileNotFoundError(f"No supported render file found in {asset_dir}")


def load_annotation(annotation_path: Path, asset_id: str) -> dict[str, Any]:
    annotation_path = annotation_path.expanduser()
    suffixes = annotation_path.suffixes
    if suffixes[-2:] == [".json", ".gz"]:
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    elif suffixes[-1:] == [".json"]:
        with annotation_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    elif suffixes[-2:] == [".pkl", ".gz"]:
        with gzip.open(annotation_path, "rb") as handle:
            payload = pickle.load(handle)
    else:
        raise ValueError(f"Unsupported annotation path: {annotation_path}")

    if isinstance(payload, dict) and asset_id in payload and isinstance(payload[asset_id], dict):
        return payload[asset_id]
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported annotation payload type: {type(payload)!r}")
    return payload


def infer_caption(
    asset_id: str,
    asset_dir: Path,
    annotation: dict[str, Any] | None = None,
    override_caption: str | None = None,
) -> tuple[str, str]:
    if override_caption:
        return override_caption.strip(), "override"

    if annotation is not None:
        for key in ("description", "description_auto", "summary", "caption"):
            value = annotation.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip(), f"annotation:{key}"

    blip_path = asset_dir / "blip2_t5xl.txt"
    if blip_path.is_file():
        text = blip_path.read_text(encoding="utf-8").strip()
        if text:
            return text, "blip2_t5xl.txt"

    return f"Indoor household asset with identifier {asset_id}.", "template"


def infer_category(
    annotation: dict[str, Any] | None = None,
    override_category: str | None = None,
) -> tuple[str | None, str | None]:
    if override_category:
        return override_category.strip(), "override"
    if annotation is None:
        return None, None
    for key in ("category", "semanticType", "category_name"):
        value = annotation.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), f"annotation:{key}"
    return None, None


def infer_tags(
    annotation: dict[str, Any] | None = None,
    override_tags: list[str] | None = None,
) -> list[str]:
    if override_tags:
        return sorted({tag.strip() for tag in override_tags if tag.strip()})
    if annotation is None:
        return []
    tags: list[str] = []
    for key in ("style", "color", "material", "characteristics"):
        value = annotation.get(key)
        if isinstance(value, list):
            tags.extend(str(item).strip() for item in value if str(item).strip())
    return sorted(set(tags))


def infer_bbox_xyz(
    asset_dir: Path,
    render_path: Path,
    annotation: dict[str, Any] | None = None,
    override_bbox_xyz: list[float] | None = None,
) -> tuple[list[float], str]:
    if override_bbox_xyz is not None:
        return [float(value) for value in override_bbox_xyz], "override"

    if annotation is not None:
        if "size" in annotation:
            size = annotation["size"]
            if isinstance(size, dict):
                if all(axis in size for axis in ("x", "y", "z")):
                    return [float(size["x"]), float(size["y"]), float(size["z"])], "annotation:size_dict"
            if isinstance(size, list) and len(size) == 3:
                return [float(size[0]), float(size[1]), float(size[2])], "annotation:size_list"

        thor_metadata = annotation.get("thor_metadata")
        if isinstance(thor_metadata, dict):
            asset_metadata = thor_metadata.get("assetMetadata")
            if isinstance(asset_metadata, dict):
                bbox = asset_metadata.get("boundingBox")
                if isinstance(bbox, dict):
                    if all(axis in bbox for axis in ("x", "y", "z")):
                        return [float(bbox["x"]), float(bbox["y"]), float(bbox["z"])], "annotation:thor_bbox"
                    mins = bbox.get("min")
                    maxs = bbox.get("max")
                    if isinstance(mins, dict) and isinstance(maxs, dict):
                        return [
                            float(maxs["x"]) - float(mins["x"]),
                            float(maxs["y"]) - float(mins["y"]),
                            float(maxs["z"]) - float(mins["z"]),
                        ], "annotation:thor_bbox_minmax"

        vertices = annotation.get("vertices")
        if isinstance(vertices, list) and vertices:
            extents = _bbox_from_vertex_dicts(vertices)
            if extents is not None:
                return extents, "annotation:vertices"

    bbox_vertices_path = asset_dir / "bbox_vertices.npy"
    if bbox_vertices_path.is_file():
        vertices = np.load(bbox_vertices_path)
        mins = vertices.min(axis=0)
        maxs = vertices.max(axis=0)
        return (maxs - mins).astype(float).tolist(), "bbox_vertices.npy"

    import trimesh

    loaded = trimesh.load(str(render_path), force="scene", process=False)
    bounds = loaded.bounds
    if bounds is None:
        raise ValueError(f"Bounds unavailable for mesh: {render_path}")
    extents = bounds[1] - bounds[0]
    if not np.all(np.isfinite(extents)):
        raise ValueError(f"Non-finite extents for mesh: {render_path}")
    return extents.astype(float).tolist(), "mesh_bounds"


def _bbox_from_vertex_dicts(vertices: list[dict[str, Any]]) -> list[float] | None:
    coords = []
    for vertex in vertices:
        if not isinstance(vertex, dict):
            return None
        if not all(axis in vertex for axis in ("x", "y", "z")):
            return None
        coords.append([float(vertex["x"]), float(vertex["y"]), float(vertex["z"])])
    if not coords:
        return None
    array = np.asarray(coords, dtype=np.float32)
    mins = array.min(axis=0)
    maxs = array.max(axis=0)
    return (maxs - mins).astype(float).tolist()


def _expand_path_vars(value: Any, *, repo_root: str) -> Any:
    if isinstance(value, str):
        if "$" not in value:
            return value
        expanded = value
        if "${MUSE_REPO_ROOT}" in expanded and not os.environ.get("MUSE_REPO_ROOT"):
            expanded = expanded.replace("${MUSE_REPO_ROOT}", repo_root)
        return os.path.expandvars(expanded)
    if isinstance(value, dict):
        return {k: _expand_path_vars(v, repo_root=repo_root) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_path_vars(item, repo_root=repo_root) for item in value]
    return value


def load_registry(prefix: Path) -> tuple[dict[str, Any] | None, list[UnifiedAssetRecord], np.ndarray]:
    paths = resolve_registry_paths(prefix)
    if not paths["manifest"].is_file():
        return None, [], np.zeros((0, 0), dtype=np.float32)

    repo_root = str(Path(__file__).resolve().parents[1])
    manifest = _expand_path_vars(json.loads(paths["manifest"].read_text(encoding="utf-8")), repo_root=repo_root)
    records: list[UnifiedAssetRecord] = []
    if paths["records"].is_file():
        with paths["records"].open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                if isinstance(payload.get("render_path"), str):
                    payload["render_path"] = _expand_path_vars(payload["render_path"], repo_root=repo_root)
                if isinstance(payload.get("metadata"), dict):
                    payload["metadata"] = _expand_path_vars(payload["metadata"], repo_root=repo_root)
                records.append(UnifiedAssetRecord(**payload))

    if paths["embeddings"].is_file():
        embeddings = np.load(paths["embeddings"])
    else:
        embeddings = np.zeros((0, int(manifest.get("embedding_dim", 0))), dtype=np.float32)

    return manifest, records, embeddings


def write_registry(
    prefix: Path,
    manifest: dict[str, Any],
    records: list[UnifiedAssetRecord],
    embeddings: np.ndarray,
    clip_image_embeddings: np.ndarray | None = None,
    clip_text_embeddings: np.ndarray | None = None,
) -> dict[str, Path]:
    paths = resolve_registry_paths(prefix)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    paths["manifest"].write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with paths["records"].open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
    np.save(paths["embeddings"], embeddings.astype(np.float32))
    if clip_image_embeddings is not None:
        np.save(paths["clip_image_embeddings"], clip_image_embeddings.astype(np.float16))
    if clip_text_embeddings is not None:
        np.save(paths["clip_text_embeddings"], clip_text_embeddings.astype(np.float16))
    return paths


def load_clip_features(prefix: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    paths = resolve_registry_paths(prefix)
    clip_image_embeddings = None
    clip_text_embeddings = None
    if paths["clip_image_embeddings"].is_file():
        clip_image_embeddings = np.load(paths["clip_image_embeddings"])
    if paths["clip_text_embeddings"].is_file():
        clip_text_embeddings = np.load(paths["clip_text_embeddings"])
    return clip_image_embeddings, clip_text_embeddings


def normalize_holodeck_size_to_meters(size_values: list[float]) -> tuple[list[float], str]:
    values = [float(value) for value in size_values]
    if not values:
        raise ValueError("size_values must not be empty")
    if max(values) > 10.0:
        return [value / 100.0 for value in values], "annotation:size_cm_to_m"
    return values, "annotation:size_m"


def upsert_record(
    prefix: Path,
    record: UnifiedAssetRecord,
    embedding: np.ndarray,
    embedding_model: str,
) -> tuple[dict[str, Any], list[UnifiedAssetRecord], np.ndarray, int]:
    manifest, records, embeddings = load_registry(prefix)
    embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)

    if manifest is None:
        manifest = {
            "version": UNIFIED_REGISTRY_VERSION,
            "embedding_model": embedding_model,
            "embedding_dim": int(embedding.shape[1]),
            "record_count": 0,
            "sources": [],
        }
    else:
        if manifest.get("embedding_model") != embedding_model:
            raise ValueError(
                f"Embedding model mismatch: registry={manifest.get('embedding_model')} new={embedding_model}"
            )
        expected_dim = int(manifest.get("embedding_dim", 0))
        if expected_dim != int(embedding.shape[1]):
            raise ValueError(f"Embedding dim mismatch: registry={expected_dim} new={embedding.shape[1]}")

    asset_key_to_index = {item.asset_key: index for index, item in enumerate(records)}
    if record.asset_key in asset_key_to_index:
        index = asset_key_to_index[record.asset_key]
        record.text_embedding_index = index
        records[index] = record
        embeddings[index] = embedding[0]
    else:
        index = len(records)
        record.text_embedding_index = index
        records.append(record)
        if embeddings.size == 0:
            embeddings = embedding
        else:
            embeddings = np.concatenate([embeddings, embedding], axis=0)

    manifest["record_count"] = len(records)
    manifest["sources"] = sorted({item.source for item in records})
    return manifest, records, embeddings, index


def build_record_for_new_asset(
    asset_id: str,
    asset_dir: Path,
    source: str,
    encoder: SbertTextEncoder | None = None,
    caption: str | None = None,
    category: str | None = None,
    tags: list[str] | None = None,
    render_path: Path | None = None,
    bbox_xyz: list[float] | None = None,
    annotation_path: Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
    text_embedding: np.ndarray | None = None,
) -> tuple[UnifiedAssetRecord, np.ndarray]:
    asset_dir = asset_dir.expanduser().resolve()
    annotation = None
    if annotation_path is not None:
        annotation = load_annotation(annotation_path.expanduser().resolve(), asset_id=asset_id)

    resolved_render_path, render_source = resolve_render_path(asset_dir, preferred_render_path=render_path)
    resolved_caption, caption_source = infer_caption(
        asset_id=asset_id,
        asset_dir=asset_dir,
        annotation=annotation,
        override_caption=caption,
    )
    resolved_category, category_source = infer_category(annotation=annotation, override_category=category)
    resolved_tags = infer_tags(annotation=annotation, override_tags=tags)
    resolved_bbox_xyz, bbox_source = infer_bbox_xyz(
        asset_dir=asset_dir,
        render_path=resolved_render_path,
        annotation=annotation,
        override_bbox_xyz=bbox_xyz,
    )

    if text_embedding is None:
        if encoder is None:
            raise ValueError("Either encoder or text_embedding must be provided.")
        text_embedding = encoder.encode([resolved_caption])[0]
    else:
        text_embedding = np.asarray(text_embedding, dtype=np.float32).reshape(-1)

    metadata = dict(extra_metadata or {})
    metadata.update(
        {
            "asset_dir": str(asset_dir),
            "caption_source": caption_source,
            "category_source": category_source,
            "bbox_source": bbox_source,
            "render_source": render_source,
        }
    )
    if annotation_path is not None:
        metadata["annotation_path"] = str(annotation_path.expanduser().resolve())

    record = UnifiedAssetRecord(
        asset_key=make_asset_key(source, asset_id),
        asset_id=asset_id,
        source=source,
        render_path=str(resolved_render_path),
        bbox_xyz=[float(value) for value in resolved_bbox_xyz],
        caption=resolved_caption,
        category=resolved_category,
        tags=resolved_tags,
        metadata=metadata,
    )
    return record, text_embedding.astype(np.float32)


def load_3dfuture_records(
    metadata_path: Path = DEFAULT_3DFUTURE_METADATA_PATH,
    sbert_embeds_path: Path = DEFAULT_3DFUTURE_SBERT_PATH,
    assets_root: Path | None = None,
    limit: int = 0,
) -> tuple[list[UnifiedAssetRecord], np.ndarray]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    with sbert_embeds_path.open("rb") as handle:
        payload = pickle.load(handle)

    embedding_lookup = {
        jid: np.asarray(embed, dtype=np.float32)
        for jid, embed in zip(payload["jids"], payload["embeds"])
    }

    records: list[UnifiedAssetRecord] = []
    embeddings: list[np.ndarray] = []
    for index, (jid, item) in enumerate(metadata.items()):
        if limit > 0 and index >= limit:
            break

        render_path = ""
        render_source = None
        if assets_root is not None:
            try:
                resolved_render_path, render_source = resolve_render_path(assets_root / jid)
                render_path = str(resolved_render_path)
            except FileNotFoundError:
                render_path = ""
                render_source = None

        tags = []
        for key in ("style", "color", "material", "characteristics"):
            value = item.get(key)
            if isinstance(value, list):
                tags.extend(str(tag).strip() for tag in value if str(tag).strip())

        record = UnifiedAssetRecord(
            asset_key=make_asset_key("3d-future", jid),
            asset_id=jid,
            source="3d-future",
            render_path=render_path,
            bbox_xyz=[float(value) for value in item["size"]],
            caption=(item.get("summary") or "Indoor furniture asset.").strip(),
            category=None,
            tags=sorted(set(tags)),
            metadata={"render_source": render_source, "source_metadata": "model_info_3dfuture_assets.json"},
        )
        records.append(record)
        embeddings.append(embedding_lookup[jid])

    return records, np.asarray(embeddings, dtype=np.float32)
