# Project Structure

This repository packages MUSE as a self-contained open-source research codebase separating core code, standalone evaluation, interactive tooling, and lightweight benchmark protocols from large third-party 3D datasets.

## Directory Overview

- `VIGA_agent/`: Core closed-loop MUSE authoring runtime (`brief_parser.py`, `scene_initializer.py`, `planner.py`, `executor.py`, `hard_requirement_verifier.py`, `feedback_agent.py`, `memory_updater.py`, `surface_agent.py`, `physics.py`, `renderer.py`, `closed_loop.py`, `memory/`, `skills/`).
- `unified_asset_registry/`: Unified asset registry schema, builders, and hybrid text/CLIP retriever (`registry.py`, `unified_retriever.py`, `build_registry.py`, `attach_holodeck_assets.py`).
- `utils/`: Runtime utilities (`path_config.py`, `scene_ids.py`, `scene_editor.py`, `blender_wrapper.py`, `blender_renderer.py`, `main_bpy.py`, `visualization_3d.py`, `image_merger.py`, `sample.py`, `objaverse_retriever.py`, `objaverse_glb_manager.py`).
- `eval/`: Geometry, collision, voxel, and VLM evaluation modules (`myeval.py`, `voxel_eval.py`, `vlm_scene_eval.py`).
- `studio/`: Interactive **MUSE Studio** web interface (`server.py`, `public/`, and 3 self-contained offline replay cases in `samples/`).
- `scripts/`: Command-line entrypoints:
  - `scripts/test_viga_closed_loop.py` — Single-case or custom closed-loop runner (`--use-mock` and live API)
  - `scripts/run_viga_continuous_creation_benchmark.py` — Multi-stage continuous creation / curriculum benchmark runner
  - `scripts/score_authorbench.py` — Standalone AuthorBench scorer CLI
  - `scripts/audit_authorbench.py` — AuthorBench dataset and source-scene validator
  - `scripts/build_authorbench_eval_subset.py` — Deterministic AuthorBench evaluation subset builder
  - `scripts/check_release_hygiene.py` — Automated path, secret, and file-size check
  - `scripts/check_env.py` — Dependency availability checker
- `src/muse/`: Installable Python package (`muse.io`, `muse.scene_formats`, `muse.authorbench`, `muse.paths`, and standalone `muse.scorer`).
- `benchmarks/`:
  - `benchmarks/split_prompts/` — AuthorBench and navigation curriculum benchmark JSON files
  - `benchmarks/scenes/` — 110 lightweight geometry-only source scenes
- `metadata/`: Lightweight filtering lists and manifest schema (`invalid_threed_front_rooms.txt`, `unified_asset_registry_manifest.json`).
- `sample_inputs/`: Minimal reproducible smoke-test fixtures.
- `tests/`: Unit test suite (`pytest tests`).
- `docs/`: Dataset policy, benchmark format documentation, FAQ, and claim-to-script reproducibility notes.
