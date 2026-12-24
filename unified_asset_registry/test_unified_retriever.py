import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from unified_asset_registry.registry import UnifiedAssetRecord
from unified_asset_registry.registry import write_registry
from unified_asset_registry.unified_retriever import compute_absolute_size_error
from unified_asset_registry.unified_retriever import UnifiedAssetRetriever


class UnifiedRetrieverTests(unittest.TestCase):
    def test_compute_absolute_size_error(self) -> None:
        asset_sizes = np.array(
            [
                [1.0, 2.0, 3.0],
                [2.0, 2.0, 2.0],
            ],
            dtype=np.float32,
        )
        errors = compute_absolute_size_error(asset_sizes, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(errors, np.array([0.0, (1.0 + 0.0 + (1.0 / 3.0)) / 3.0], dtype=np.float32))

    def test_retrieve_ranks_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = Path(temp_dir) / "registry"
            records = [
                UnifiedAssetRecord(
                    asset_key="3d-future::a",
                    asset_id="a",
                    source="3d-future",
                    render_path="/tmp/a.obj",
                    bbox_xyz=[1.0, 1.0, 1.0],
                    caption="chair a",
                    text_embedding_index=0,
                    clip_image_feature_index=0,
                    clip_text_feature_index=0,
                ),
                UnifiedAssetRecord(
                    asset_key="holodeck-longtail::b",
                    asset_id="b",
                    source="holodeck-longtail",
                    render_path="/tmp/b.pkl.gz",
                    bbox_xyz=[2.0, 2.0, 2.0],
                    caption="chair b",
                    text_embedding_index=1,
                    clip_image_feature_index=1,
                    clip_text_feature_index=-1,
                ),
            ]
            manifest = {
                "version": 2,
                "embedding_model": "sentence-transformers/all-mpnet-base-v2",
                "embedding_dim": 3,
                "record_count": 2,
                "sources": ["3d-future", "holodeck-longtail"],
                "clip_features": {"image_feature_shape": [2, 3, 3], "text_feature_shape": [1, 3]},
            }
            write_registry(
                prefix=prefix,
                manifest=manifest,
                records=records,
                embeddings=np.array([[1.0, 0.0, 0.0], [0.4, 0.0, 0.0]], dtype=np.float32),
                clip_image_embeddings=np.array(
                    [
                        [[1.0, 0.0, 0.0]] * 3,
                        [[0.1, 0.0, 0.0]] * 3,
                    ],
                    dtype=np.float16,
                ),
                clip_text_embeddings=np.array([[1.0, 0.0, 0.0]], dtype=np.float16),
            )

            retriever = UnifiedAssetRetriever(
                registry_prefix=prefix,
                use_clip=False,
                device="cpu",
            )
            retriever.encode_query_sbert = lambda description: np_to_torch([1.0, 0.0, 0.0])

            candidates = retriever.retrieve("chair", target_size=[1.0, 1.0, 1.0], top_k=2)
            self.assertEqual(candidates[0].asset_id, "a")
            self.assertEqual(candidates[1].asset_id, "b")


def np_to_torch(values: list[float]):
    import torch

    return torch.tensor(values, dtype=torch.float32)


if __name__ == "__main__":
    unittest.main()
