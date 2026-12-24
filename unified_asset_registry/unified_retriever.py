from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from unified_asset_registry.registry import DEFAULT_REGISTRY_PREFIX
from unified_asset_registry.registry import DEFAULT_SBERT_MODEL_PATH
from unified_asset_registry.registry import SbertTextEncoder
from unified_asset_registry.registry import UnifiedAssetRecord
from unified_asset_registry.registry import load_clip_features
from unified_asset_registry.registry import load_registry


DEFAULT_OPENCLIP_MODEL_NAME = "ViT-L-14"
DEFAULT_OPENCLIP_PRETRAINED = "laion2b_s32b_b82k"
DEFAULT_OPENCLIP_PRETRAINED_PATH = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "openclip-vit-l-14-laion2b-s32b-b82k"
    / "open_clip_pytorch_model.bin"
)


@dataclass(slots=True)
class UnifiedAssetCandidate:
    asset_key: str
    asset_id: str
    source: str
    render_path: str
    caption: str
    bbox_xyz: list[float]
    sbert_score: float
    clip_score: float
    size_error: float
    final_score: float
    category: str | None
    tags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_key": self.asset_key,
            "asset_id": self.asset_id,
            "source": self.source,
            "render_path": self.render_path,
            "caption": self.caption,
            "bbox_xyz": list(self.bbox_xyz),
            "sbert_score": self.sbert_score,
            "clip_score": self.clip_score,
            "size_error": self.size_error,
            "final_score": self.final_score,
            "category": self.category,
            "tags": list(self.tags),
        }


def compute_absolute_size_error(
    asset_sizes: np.ndarray,
    target_size: list[float] | tuple[float, float, float] | np.ndarray | None,
    eps: float = 1e-3,
) -> np.ndarray:
    if target_size is None:
        return np.zeros((asset_sizes.shape[0],), dtype=np.float32)

    target = np.asarray(target_size, dtype=np.float32).reshape(3)
    denom = np.maximum(target, eps)
    deltas = np.abs(asset_sizes.astype(np.float32) - target[None, :]) / denom[None, :]
    return deltas.mean(axis=1).astype(np.float32)


class UnifiedAssetRetriever:
    def __init__(
        self,
        registry_prefix: Path = DEFAULT_REGISTRY_PREFIX,
        sbert_model_path: Path = DEFAULT_SBERT_MODEL_PATH,
        device: str | None = None,
        sbert_weight: float = 1.0,
        clip_weight: float = 0.0,
        size_penalty_weight: float = 4.0,
        use_clip: bool = True,
    ) -> None:
        self.registry_prefix = Path(registry_prefix)
        self.sbert_model_path = Path(sbert_model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sbert_weight = float(sbert_weight)
        self.clip_weight = float(clip_weight)
        self.size_penalty_weight = float(size_penalty_weight)
        self.use_clip = use_clip

        manifest, records, text_embeddings = load_registry(self.registry_prefix)
        if manifest is None:
            raise RuntimeError(f"Unified registry not found at prefix: {self.registry_prefix}")
        clip_image_embeddings, _clip_text_embeddings = load_clip_features(self.registry_prefix)

        self.manifest = manifest
        self.records = records
        self.record_count = len(records)
        self._record_sources = [record.source for record in records]
        self._asset_sizes = np.asarray([record.bbox_xyz for record in records], dtype=np.float32)

        self._text_embeddings = torch.from_numpy(text_embeddings.astype(np.float32)).to(self.device)
        self._text_embeddings = F.normalize(self._text_embeddings, p=2, dim=-1)

        self._clip_image_embeddings = None
        if clip_image_embeddings is not None and len(clip_image_embeddings) > 0:
            clip_tensor = torch.from_numpy(clip_image_embeddings.astype(np.float32)).to(self.device)
            self._clip_image_embeddings = F.normalize(clip_tensor, p=2, dim=-1)

        self._sbert_encoder: SbertTextEncoder | None = None
        self._clip_model = None
        self._clip_tokenizer = None

    def _ensure_sbert_encoder(self) -> SbertTextEncoder:
        if self._sbert_encoder is None:
            self._sbert_encoder = SbertTextEncoder(model_path=self.sbert_model_path, device=self.device)
        return self._sbert_encoder

    def _ensure_clip_text_encoder(self):
        if self._clip_model is not None and self._clip_tokenizer is not None:
            return self._clip_model, self._clip_tokenizer

        import open_clip

        pretrained_source = (
            str(DEFAULT_OPENCLIP_PRETRAINED_PATH)
            if DEFAULT_OPENCLIP_PRETRAINED_PATH.is_file()
            else DEFAULT_OPENCLIP_PRETRAINED
        )
        self._clip_model, _, _ = open_clip.create_model_and_transforms(
            model_name=DEFAULT_OPENCLIP_MODEL_NAME,
            pretrained=pretrained_source,
            device=self.device,
        )
        self._clip_model.eval()
        self._clip_tokenizer = open_clip.get_tokenizer(DEFAULT_OPENCLIP_MODEL_NAME)
        return self._clip_model, self._clip_tokenizer

    def encode_query_sbert(self, description: str) -> torch.Tensor:
        encoder = self._ensure_sbert_encoder()
        embedding = encoder.encode([description])[0]
        return torch.from_numpy(embedding.astype(np.float32)).to(self.device)

    def encode_query_clip_text(self, description: str) -> torch.Tensor | None:
        if not self.use_clip or self._clip_image_embeddings is None:
            return None
        clip_model, clip_tokenizer = self._ensure_clip_text_encoder()
        with torch.no_grad():
            tokens = clip_tokenizer([description]).to(self.device)
            text_feature = clip_model.encode_text(tokens)
            text_feature = F.normalize(text_feature.float(), p=2, dim=-1)[0]
        return text_feature

    def retrieve(
        self,
        description: str,
        target_size: list[float] | None = None,
        top_k: int = 20,
        allowed_sources: set[str] | None = None,
    ) -> list[UnifiedAssetCandidate]:
        if not description.strip():
            return []

        query_sbert = self.encode_query_sbert(description)
        sbert_scores = torch.matmul(self._text_embeddings, query_sbert).detach().cpu().numpy()

        clip_scores = np.zeros((self.record_count,), dtype=np.float32)
        if self.use_clip and self._clip_image_embeddings is not None:
            query_clip = self.encode_query_clip_text(description)
            if query_clip is not None:
                clip_similarities = torch.einsum("nvd,d->nv", self._clip_image_embeddings, query_clip)
                clip_scores = clip_similarities.max(dim=-1).values.detach().cpu().numpy().astype(np.float32)

        size_errors = compute_absolute_size_error(self._asset_sizes, target_size)
        final_scores = (
            self.sbert_weight * sbert_scores
            + self.clip_weight * clip_scores
            - self.size_penalty_weight * size_errors
        )

        if allowed_sources:
            mask = np.asarray([source in allowed_sources for source in self._record_sources], dtype=bool)
        else:
            mask = np.ones((self.record_count,), dtype=bool)
        if not np.any(mask):
            return []

        masked_indices = np.where(mask)[0]
        masked_scores = final_scores[masked_indices]
        top_k = min(top_k, len(masked_indices))
        top_indices_local = np.argpartition(masked_scores, -top_k)[-top_k:]
        top_indices = masked_indices[top_indices_local]
        top_indices = top_indices[np.argsort(final_scores[top_indices])[::-1]]

        candidates = []
        for index in top_indices:
            record = self.records[int(index)]
            candidates.append(
                UnifiedAssetCandidate(
                    asset_key=record.asset_key,
                    asset_id=record.asset_id,
                    source=record.source,
                    render_path=record.render_path,
                    caption=record.caption,
                    bbox_xyz=list(record.bbox_xyz),
                    sbert_score=float(sbert_scores[index]),
                    clip_score=float(clip_scores[index]),
                    size_error=float(size_errors[index]),
                    final_score=float(final_scores[index]),
                    category=record.category,
                    tags=list(record.tags),
                )
            )
        return candidates

    def retrieve_single(
        self,
        description: str,
        target_size: list[float] | None = None,
        top_k: int = 20,
        allowed_sources: set[str] | None = None,
    ) -> UnifiedAssetCandidate | None:
        candidates = self.retrieve(
            description=description,
            target_size=target_size,
            top_k=top_k,
            allowed_sources=allowed_sources,
        )
        return candidates[0] if candidates else None

    def sample_all_assets(
        self,
        scene: dict[str, Any],
        is_greedy_sampling: bool = True,
        top_k: int = 20,
    ) -> dict[str, Any]:
        sampled_scene = copy.deepcopy(scene)
        all_objects = []
        object_locations = []

        if "groups" in scene:
            for group_idx, group in enumerate(scene.get("groups", [])):
                for obj_idx, obj in enumerate(group.get("objects", [])):
                    all_objects.append(obj)
                    object_locations.append(("group", group_idx, obj_idx))
        elif "objects" in scene:
            for obj_idx, obj in enumerate(scene.get("objects", [])):
                all_objects.append(obj)
                object_locations.append(("objects", obj_idx))

        sampled_objects = []
        cache: dict[tuple[str, tuple[float, float, float]], UnifiedAssetCandidate] = {}
        for obj in all_objects:
            new_obj = copy.deepcopy(obj)
            jid = str(obj.get("jid") or "").strip()
            if jid and jid not in {"<NEED_RETRIEVAL>", ""}:
                sampled_objects.append(new_obj)
                continue

            desc = str(obj.get("desc") or "").strip()
            size = obj.get("size") or [1.0, 1.0, 1.0]
            size_key = tuple(float(v) for v in size[:3])
            cache_key = (desc, size_key)
            candidate = cache.get(cache_key)
            if candidate is None:
                candidates = self.retrieve(desc, target_size=list(size_key), top_k=top_k)
                if not candidates:
                    sampled_objects.append(new_obj)
                    continue
                if is_greedy_sampling or len(candidates) == 1:
                    candidate = candidates[0]
                else:
                    scores = np.asarray([item.final_score for item in candidates], dtype=np.float32)
                    scores = scores - scores.max()
                    probs = np.exp(scores)
                    probs = probs / probs.sum()
                    chosen_index = int(np.random.choice(len(candidates), p=probs))
                    candidate = candidates[chosen_index]
                cache[cache_key] = candidate

            new_obj["jid"] = candidate.asset_id
            if candidate.source != "3d-future":
                new_obj["uid"] = candidate.asset_id
            new_obj["asset_source"] = candidate.source
            new_obj["retrieved_size"] = list(candidate.bbox_xyz)
            new_obj["render_path"] = candidate.render_path
            new_obj["selection_breakdown"] = {
                "sbert_score": candidate.sbert_score,
                "clip_score": candidate.clip_score,
                "size_error": candidate.size_error,
                "final_score": candidate.final_score,
            }
            sampled_objects.append(new_obj)

        if "groups" in scene:
            for group in sampled_scene.get("groups", []):
                group["objects"] = []
            for index, location in enumerate(object_locations):
                group_idx = location[1]
                sampled_scene["groups"][group_idx]["objects"].append(sampled_objects[index])
        elif "objects" in scene:
            sampled_scene["objects"] = sampled_objects

        return sampled_scene
