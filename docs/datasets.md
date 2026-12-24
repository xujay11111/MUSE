# Datasets, External Artifacts, and Release Policy

This document describes what is shipped inside the public `MUSE` GitHub repository, the provenance of AuthorBench source scenes, and what external assets (~1.7 GB embeddings + third-party 3D datasets) are needed for live or full-scale rendering workflows.

## Tier Overview

| Tier | What Runs | External Datasets Needed |
| --- | --- | --- |
| **Tier 1** | `scripts/check_release_hygiene.py`, `scripts/audit_authorbench.py`, `scripts/score_authorbench.py`, `pytest tests`, `scripts/test_viga_closed_loop.py --use-mock`, `studio/server.py --mock` | **None** (100% self-contained) |
| **Tier 2** | Live OpenAI-compatible closed-loop authoring (`scripts/test_viga_closed_loop.py`, `studio/server.py --enable-real-runs`) | OpenAI-compatible VLM/LLM API key; optional 3D-FUTURE meshes + Blender 4.x for photorealistic rendering |
| **Tier 3** | Full AuthorBench paper reproduction & unified asset retrieval | 3D-FRONT, 3D-FUTURE meshes, Holodeck/Objathor assets & materials, ~1.7 GB retrieval embeddings, Blender 4.x |

## Included in GitHub (<30 MB)

- Full MUSE runtime (`VIGA_agent/`, `unified_asset_registry/`, `utils/`, `eval/`, `src/muse/`)
- Standalone decoupled AuthorBench scorer (`src/muse/scorer/`, `scripts/score_authorbench.py`)
- Interactive **MUSE Studio** (`studio/server.py`, `studio/public/`) + 3 lightweight offline replay samples (`studio/samples/`)
- Public **AuthorBench** and navigation benchmark splits (`benchmarks/split_prompts/*.json`)
- **110 lightweight, copyright-free source scenes (`benchmarks/scenes/`, ~2.65 MB)**: geometry-only `scene.json` layouts (bounding boxes, poses, room envelopes, canonical categories, UIDs — zero third-party meshes or textures) enabling full public loading and scoring of AuthorBench without external scene downloads
- Lightweight metadata (`metadata/invalid_threed_front_rooms.txt`, `metadata/unified_asset_registry_manifest.json`)
- Minimal sample inputs (`sample_inputs/`), tests (`tests/`), CI workflow (`.github/workflows/ci.yml`), dataset validator (`scripts/audit_authorbench.py`), and release hygiene checker (`scripts/check_release_hygiene.py`)

## AuthorBench Source-Scene Provenance

AuthorBench editing scenes are normalized into lightweight geometry-only `scene.json` layouts from two upstream 3D indoor-scene datasets (no upstream meshes, FBX/GLB files, or textures are redistributed):

1. **Imaginarium**:
   - Provides **101** residential and office layouts (`benchmarks/scenes/imaginarium/*/scene.json`) across `bedroom` (54), `living_room` (19), `dining_room` (15), `office` (6), `kitchen` (4), and `study_room` (3).
2. **Edit-As-Act (E2A)**:
   - Provides **7** metric-calibrated residential/office layouts (`benchmarks/scenes/e2a/*/scene.json`: `bedroom`, `kids_room`, `dining_room`, `kitchen`, `living_room`, `office`, `computer_room`) with standardized metric dimensions (`calibration_scale_factor` recorded per scene), canonical categories, and cardinal 4-wall room envelopes.
3. **Construction Room Shells (`benchmarks/scenes/construction/`)**:
   - `kitchen_01.json` and `office_01.json` provide the empty calibrated 4-wall room envelopes (`2.80 m` ceiling height) used by the kitchen and office construction cases.

## External Artifacts Not Bundled in Git

To keep the repository lightweight and compliant with third-party licenses, the following artifacts are excluded from Git and configured via environment variables (`setup_env.example.sh` / `.env.example`):

### 1. Retrieval Metadata & Embeddings (HuggingFace: `jay332821/MUSE-AuthorBench`)

All precomputed retrieval catalogs, text/CLIP/SigLIP embeddings, and support-surface tables (together with a full mirror of AuthorBench splits and geometry-only source scenes) are hosted as a single HuggingFace Dataset: **[`jay332821/MUSE-AuthorBench`](https://huggingface.co/datasets/jay332821/MUSE-AuthorBench)** (~946 MiB compressed).

Download directly into `${MUSE_METADATA_ROOT}` (default: `./metadata/`):

```bash
pip install -U huggingface_hub
hf download jay332821/MUSE-AuthorBench \
  --repo-type dataset \
  --include "metadata/*" \
  --local-dir .
tar -xzf metadata/support_surfaces.tar.gz -C metadata/
```

All asset paths inside the released metadata use portable environment-variable placeholders (`${PTH_3DFUTURE_ASSETS}`, `${HOLODECK_DATASET_ROOT}`, `${OBJATHOR_ASSETS_BASE_DIR}`, `${MUSE_REPO_ROOT}`) that `unified_asset_registry.registry.load_registry()` expands automatically at load time once you source `setup_env.local.sh`.

| File / Directory | Approx. Size | Used By |
| --- | --- | --- |
| `model_info_3dfuture_assets.json` | 12 MB | 3D-FUTURE asset metadata lookup |
| `model_info_3dfuture_assets_scaled.json` | 15 MB | Scaled bounding-box metadata |
| `model_info_3dfuture_assets_prompts.json` & `*_simple_descs.json` | 8.3 MB | Text descriptions for asset retrieval |
| `model_info_3dfuture_assets_embeds.pickle` | 174 MB | SigLIP / 3D-FUTURE embeddings (`utils/sample.py`) |
| `model_info_3dfuture_assets_sbert_embeds.pickle` | 52 MB | Sentence-BERT 3D-FUTURE embeddings |
| `model_info_3dfuture_assets_clip_multiview_features.pkl` | 108 MB | Multi-view CLIP features |
| `unified_asset_registry_records.jsonl` | 65 MB | Unified registry catalog (66,655 assets) |
| `unified_asset_registry_text_embeddings.npy` | 196 MB | MPNet text embeddings (`unified_retriever.py`) |
| `unified_asset_registry_clip_image_embeddings.npy` | 293 MB | Multi-view CLIP image embeddings |
| `unified_asset_registry_clip_text_embeddings.npy` | 25 MB | CLIP text embeddings |
| `support_surfaces.tar.gz` → `support_surfaces/` | 3.9 MB (compressed) | Precomputed support-surface tables for tabletop placement |

You can also rebuild the unified registry indices from raw upstream datasets using the scripts in `unified_asset_registry/` (`build_registry.py`, `attach_holodeck_assets.py`, `build_3dfuture_multiview_clip_pipeline.py`).

### 2. Third-Party 3D Datasets

Obtain directly from official upstream sources under their original licenses:

1. **3D-FRONT & 3D-FUTURE** (Alibaba Tianchi):
   - Point `PTH_3DFUTURE_ASSETS` to your extracted `3D-FUTURE-model/` directory.
2. **Holodeck / Objathor Assets** (AllenAI):
   - Point `OBJATHOR_ASSETS_BASE_DIR` to your `objathor-assets/` directory.
   - Point `HOLODECK_DATASET_ROOT` to your Holodeck `2023_09_23/` directory.
   - Optionally point `MUSE_HOLODECK_MATERIALS_DIR` to `${HOLODECK_DATASET_ROOT}/materials` for procedural floor/wall material textures in `VIGA_agent/surface_agent.py`.
3. **Imaginarium & Edit-As-Act (optional raw meshes)**:
   - Only needed if you want photorealistic Blender renders of upstream source meshes. All geometric/semantic AuthorBench evaluation and editing runs work directly from the bundled geometry-only `benchmarks/scenes/` files.
4. **Blender 4.x** (optional, for photorealistic multi-view renders and GLB exports):
   - Install Blender 4.0+ and set `BLENDER_EXECUTABLE` (or place `blender` on `PATH`).

## License Notes

- 3D-FRONT, 3D-FUTURE, Imaginarium, and Edit-As-Act raw 3D meshes are distributed under their respective upstream licenses and are not redistributed in this repository; `benchmarks/scenes/` contains only lightweight normalized layout geometry and metadata.
- Objaverse / Objathor assets carry per-object Creative Commons licenses; check upstream license metadata before redistribution.
- Never commit `.env`, `setup_env.local.sh`, API keys, or local session dumps (`studio/sessions/`, `studio/runs/`). Run `python3 scripts/check_release_hygiene.py` before committing.
