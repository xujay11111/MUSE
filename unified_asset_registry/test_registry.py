import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from unified_asset_registry.registry import (
    UnifiedAssetRecord,
    build_record_for_new_asset,
    load_clip_features,
    load_registry,
    normalize_holodeck_size_to_meters,
    upsert_record,
    write_registry,
)


_CUBE_OBJ = """o cube
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0 0 1
v 1 0 1
v 1 1 1
v 0 1 1
f 1 2 3
f 1 3 4
f 5 6 7
f 5 7 8
f 1 5 8
f 1 8 4
f 2 6 7
f 2 7 3
f 1 2 6
f 1 6 5
f 4 3 7
f 4 7 8
"""


class UnifiedAssetRegistryTests(unittest.TestCase):
    def test_build_new_asset_record_and_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            asset_dir = root / "asset_a"
            asset_dir.mkdir(parents=True)
            (asset_dir / "raw_model.obj").write_text(_CUBE_OBJ, encoding="utf-8")
            (asset_dir / "blip2_t5xl.txt").write_text("Small white side table.", encoding="utf-8")

            record, embedding = build_record_for_new_asset(
                asset_id="asset_a",
                asset_dir=asset_dir,
                source="custom",
                text_embedding=np.array([0.1, 0.2, 0.3], dtype=np.float32),
            )

            self.assertEqual(record.asset_key, "custom::asset_a")
            self.assertEqual(record.caption, "Small white side table.")
            self.assertEqual(record.metadata["caption_source"], "blip2_t5xl.txt")
            self.assertEqual(record.bbox_xyz, [1.0, 1.0, 1.0])
            self.assertEqual(embedding.shape, (3,))

            manifest, records, embeddings, index = upsert_record(
                prefix=root / "registry",
                record=record,
                embedding=embedding,
                embedding_model="unit-test-model",
            )
            write_registry(root / "registry", manifest, records, embeddings)

            loaded_manifest, loaded_records, loaded_embeddings = load_registry(root / "registry")
            self.assertIsNotNone(loaded_manifest)
            self.assertEqual(index, 0)
            self.assertEqual(loaded_manifest["record_count"], 1)
            self.assertEqual(len(loaded_records), 1)
            self.assertEqual(loaded_records[0].text_embedding_index, 0)
            np.testing.assert_allclose(loaded_embeddings, np.array([[0.1, 0.2, 0.3]], dtype=np.float32))

    def test_upsert_updates_existing_record(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = Path(temp_dir) / "registry"
            record = UnifiedAssetRecord(
                asset_key="custom::same_id",
                asset_id="same_id",
                source="custom",
                render_path="/tmp/a.obj",
                bbox_xyz=[1.0, 1.0, 1.0],
                caption="first",
            )
            manifest, records, embeddings, _ = upsert_record(
                prefix=prefix,
                record=record,
                embedding=np.array([1.0, 0.0], dtype=np.float32),
                embedding_model="unit-test-model",
            )
            write_registry(prefix, manifest, records, embeddings)

            updated = UnifiedAssetRecord(
                asset_key="custom::same_id",
                asset_id="same_id",
                source="custom",
                render_path="/tmp/b.obj",
                bbox_xyz=[2.0, 2.0, 2.0],
                caption="second",
            )
            manifest, records, embeddings, index = upsert_record(
                prefix=prefix,
                record=updated,
                embedding=np.array([0.0, 1.0], dtype=np.float32),
                embedding_model="unit-test-model",
            )
            self.assertEqual(index, 0)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].caption, "second")
            np.testing.assert_allclose(embeddings, np.array([[0.0, 1.0]], dtype=np.float32))

    def test_write_and_load_clip_sidecar_features(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = Path(temp_dir) / "registry"
            record = UnifiedAssetRecord(
                asset_key="3d-future::asset_a",
                asset_id="asset_a",
                source="3d-future",
                render_path="/tmp/a.obj",
                bbox_xyz=[1.0, 1.0, 1.0],
                caption="chair",
                text_embedding_index=0,
                clip_image_feature_index=0,
                clip_text_feature_index=0,
            )
            manifest = {
                "version": 2,
                "embedding_model": "unit-test-model",
                "embedding_dim": 2,
                "record_count": 1,
                "sources": ["3d-future"],
                "clip_features": {
                    "record_count": 1,
                    "image_feature_shape": [1, 3, 4],
                    "text_feature_shape": [1, 4],
                },
            }
            text_embeddings = np.array([[1.0, 2.0]], dtype=np.float32)
            clip_image_embeddings = np.arange(12, dtype=np.float16).reshape(1, 3, 4)
            clip_text_embeddings = np.arange(4, dtype=np.float16).reshape(1, 4)

            write_registry(
                prefix=prefix,
                manifest=manifest,
                records=[record],
                embeddings=text_embeddings,
                clip_image_embeddings=clip_image_embeddings,
                clip_text_embeddings=clip_text_embeddings,
            )

            loaded_manifest, loaded_records, loaded_text_embeddings = load_registry(prefix)
            loaded_clip_images, loaded_clip_texts = load_clip_features(prefix)

            self.assertEqual(loaded_manifest["clip_features"]["record_count"], 1)
            self.assertEqual(loaded_records[0].clip_image_feature_index, 0)
            self.assertEqual(loaded_records[0].clip_text_feature_index, 0)
            np.testing.assert_allclose(loaded_text_embeddings, text_embeddings)
            np.testing.assert_allclose(loaded_clip_images, clip_image_embeddings)
            np.testing.assert_allclose(loaded_clip_texts, clip_text_embeddings)

    def test_normalize_holodeck_size_to_meters(self) -> None:
        bbox_xyz, source = normalize_holodeck_size_to_meters([15, 10, 7])
        self.assertEqual(source, "annotation:size_cm_to_m")
        self.assertEqual(bbox_xyz, [0.15, 0.1, 0.07])

        bbox_xyz_small, source_small = normalize_holodeck_size_to_meters([1.5, 0.8, 0.4])
        self.assertEqual(source_small, "annotation:size_m")
        self.assertEqual(bbox_xyz_small, [1.5, 0.8, 0.4])


if __name__ == "__main__":
    unittest.main()
