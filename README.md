<div align="center">

<h1>MUSE: Agentic 3D Scene Authoring via Memory-Grounded Incremental Requirement Satisfaction</h1>

<p>
  <strong>ICLR 2027</strong>
</p>

<p>
  <a href="https://xujay11111.github.io/muse_githubio/">Ruijie Xu</a><sup>1,*</sup>,&nbsp;
  Xinnan Zhu<sup>1,*</sup>,&nbsp;
  Jiayu Ying<sup>1</sup>,&nbsp;
  Daoguo Dong<sup>2</sup>,&nbsp;
  Yuzhou Ji<sup>3</sup>,&nbsp;
  Xin Tan<sup>1,#</sup>
</p>

<p>
  <sup>1</sup>East China Normal University &nbsp;&middot;&nbsp;
  <sup>2</sup>Fudan University &nbsp;&middot;&nbsp;
  <sup>3</sup>Shanghai Jiao Tong University<br/>
  <sub><sup>*</sup>Equal contribution &nbsp;&middot;&nbsp; <sup>#</sup>Corresponding author</sub>
</p>

<p>
  <a href="https://xujay11111.github.io/muse_githubio/"><img src="https://img.shields.io/badge/Project_Page-MUSE-2f6fda?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2606.14168"><img src="https://img.shields.io/badge/arXiv-2606.14168-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/jay332821/MUSE-AuthorBench"><img src="https://img.shields.io/badge/Dataset-HuggingFace-ffd21e?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace Dataset"></a>
  <a href="#benchmarks"><img src="https://img.shields.io/badge/Benchmark-AuthorBench-16a34a?style=for-the-badge" alt="AuthorBench"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate?style=for-the-badge" alt="MIT License"></a>
</p>

<p>
  <a href="https://xujay11111.github.io/muse_githubio/">
    <img src="https://xujay11111.github.io/muse_githubio/static/video/muse_demo_poster.jpg" alt="MUSE Overview" width="92%">
  </a>
</p>

</div>

---

## News

- **[2026-12]** 🎉 **MUSE** has been accepted to **ICLR 2027**!
- **[2026-12]** 🚀 Released the open-source codebase, interactive **MUSE Studio** workbench, **AuthorBench** benchmark splits with 110 lightweight geometry-only source scenes, and the standalone AuthorBench scorer (`muse.scorer`).

## Overview

**MUSE** formulates controllable 3D indoor scene construction and preservation-aware editing as **incremental requirement satisfaction** over explicit requirement state and persistent memory:

- **Architect**: compiles natural-language instructions into structured, verifiable requirements.
- **Sculptor**: executes focused local scene operations while guarding anchors, preserved objects, and stable regions.
- **Inspector**: verifies every step and deterministically updates **Working Memory**, **Scene Memory**, and **Skill Memory**.

This repository ships:
- Core MUSE closed-loop authoring runtime (`VIGA_agent/`)
- Standalone, zero-dependency-on-runtime AuthorBench scorer (`src/muse/scorer/`)
- **AuthorBench** benchmarks + 110 lightweight geometry-only source scenes (`benchmarks/`)
- Unified 3D-FUTURE + Holodeck/Objaverse asset registry & retriever (`unified_asset_registry/`)
- Interactive **MUSE Studio** local web workbench with offline replay samples (`studio/`)
- Geometry, physics, and rendering utilities (`utils/`, `eval/`)

The repository is intentionally kept lean (<30 MB) and free of machine-specific paths, credentials, or bundled third-party 3D meshes. External datasets and retrieval embeddings are documented in [docs/datasets.md](docs/datasets.md).

## Repository Structure

```text
MUSE/
├── VIGA_agent/                # Core MUSE closed-loop agent (brief parser, planner, executor, verifier, memory, surface agent)
├── unified_asset_registry/    # Unified 3D-FUTURE + Holodeck/Objaverse asset registry & retriever
├── utils/                     # Scene IDs, scene editor, path config, Blender rendering wrapper, retrieval helpers
├── eval/                      # Geometry, voxel, and VLM evaluation utilities (myeval.py, voxel_eval.py, vlm_scene_eval.py)
├── studio/                    # MUSE Studio interactive web UI (FastAPI backend + HTML/JS/Three.js frontend + offline samples)
│   ├── server.py
│   ├── public/
│   └── samples/               # 3 self-contained offline replay cases (zero external assets required)
├── scripts/                   # CLI entrypoints:
│   ├── test_viga_closed_loop.py                  # Closed-loop authoring CLI (--use-mock & real API)
│   ├── run_viga_continuous_creation_benchmark.py # Multi-stage continuous creation / curriculum runner
│   ├── score_authorbench.py                      # Standalone AuthorBench scorer CLI
│   ├── audit_authorbench.py                      # AuthorBench dataset & scene validator
│   ├── build_authorbench_eval_subset.py          # Deterministic eval-subset builder
│   ├── check_release_hygiene.py                  # Secret, path, and file-size hygiene gate
│   └── check_env.py                              # Environment dependency checker
├── src/muse/                  # Public Python package (muse.io, muse.scene_formats, muse.authorbench, muse.scorer)
├── benchmarks/
│   ├── scenes/                # 110 lightweight geometry-only source scenes (no third-party meshes)
│   └── split_prompts/         # AuthorBench splits and navigation curriculum benchmarks
├── metadata/                  # Lightweight filtering lists & registry manifest schema
├── sample_inputs/             # Minimal smoke-test scene & prompt fixtures
├── docs/                      # Dataset policy, benchmark schema, reproducibility guides, FAQ
└── tests/                     # Unit test suite (pytest)
```

> **Note:** `VIGA_agent/` is retained as the internal Python package name for import compatibility across the closed-loop runtime and scripts; it implements the MUSE framework. The external AuthorBench scorer under `src/muse/scorer/` is completely decoupled from `VIGA_agent/`.

## Installation

Python 3.10+ (recommended: Python 3.11) is required.

```bash
git clone https://github.com/xujay11111/MUSE.git
cd MUSE
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

- `requirements.txt` installs `requirements-lite.txt` (core runtime, standalone scorer, MUSE Studio, OpenAI-compatible API clients, and lightweight geometry utilities).
- `requirements-full.txt` adds GPU-oriented serving and embedding libraries (`torch`, `transformers`, `open-clip-torch`, `vllm`) for full-scale reproduction.
- `requirements-dev.txt` adds `pytest` and `ruff`.

## Quick Start

### 1. Offline Smoke Test, Standalone Scoring & MUSE Studio (Zero External Assets)

Run immediately on a fresh clone with **no API keys, no Blender, and no external 3D datasets**:

```bash
# Verify repository hygiene, benchmark integrity, and tests
python3 scripts/check_release_hygiene.py
python3 scripts/audit_authorbench.py
python3 -m pytest tests

# Run a zero-asset closed-loop mock smoke test
python3 scripts/test_viga_closed_loop.py \
  --use-mock \
  --case study_add_bookshelf \
  --output-root outputs/mock_smoke

# Run the standalone AuthorBench scorer on a bundled scene
python3 scripts/score_authorbench.py \
  --benchmark benchmarks/split_prompts/authorbench_eval.json \
  --case-id edit_0292_bedroom_imaginarium_bedroom_21_scale_simple \
  --pred-scene benchmarks/scenes/imaginarium/bedroom_21/scene.json \
  --output-dir outputs/scorer_smoke \
  --print-json
```

Launch **MUSE Studio** locally with built-in offline replay cases:

```bash
python3 studio/server.py --mock --port 8012
# Open http://127.0.0.1:8012
```

### 2. Live Closed-Loop Run with an OpenAI-Compatible API

```bash
cp setup_env.example.sh setup_env.local.sh
# Fill in OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL
source setup_env.local.sh

python3 scripts/test_viga_closed_loop.py \
  --case custom_prompt \
  --prompt "Create a warm study with a wooden desk, office chair, and bookshelf. Keep the desk centered." \
  --initial-scene sample_inputs/study_add_bookshelf_case.json \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --model "$OPENAI_MODEL" \
  --max-turns 6 \
  --output-root outputs/live_study_demo
```

Or enable live background runs inside **MUSE Studio**:

```bash
python3 studio/server.py \
  --mock \
  --enable-real-runs \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --model "$OPENAI_MODEL" \
  --port 8012
```

### 3. AuthorBench Evaluation & Full Paper Reproduction

Full paper-scale generation and photorealistic rendering require external third-party 3D datasets, precomputed retrieval metadata/embeddings, and Blender 4.x (see [docs/datasets.md](docs/datasets.md)). Precomputed retrieval indices, embeddings, and support-surface tables are hosted on HuggingFace at **[jay332821/MUSE-AuthorBench](https://huggingface.co/datasets/jay332821/MUSE-AuthorBench)**:

```bash
# Download precomputed retrieval metadata & support surfaces from HuggingFace (~946 MiB)
pip install -U huggingface_hub
hf download jay332821/MUSE-AuthorBench --repo-type dataset --include "metadata/*" --local-dir .
tar -xzf metadata/support_surfaces.tar.gz -C metadata/

# Install full stack & verify local environment
pip install -r requirements-full.txt
source setup_env.local.sh
python3 scripts/check_env.py

# Score a directory of predicted scenes with the standalone AuthorBench scorer
python3 scripts/score_authorbench.py \
  --benchmark benchmarks/split_prompts/authorbench_eval.json \
  --pred-dir outputs/my_method_predictions \
  --output-dir outputs/my_method_scores \
  --method-label my_method
```

Useful cross-baseline scorer flags:
- `--y-convention center` for baselines exporting center-Y coordinates (e.g., Holodeck)
- `--geometric-uid-fallback` for editing baselines that regenerate object UIDs
- `--models-base-path "$PTH_3DFUTURE_ASSETS"` to enable mesh-level physics checks (requires `trimesh`)

Run multi-stage continuous creation / navigation curriculum suites (add `--dry-run` to inspect commands):

```bash
python3 scripts/run_viga_continuous_creation_benchmark.py \
  --benchmark-file benchmarks/split_prompts/navigation_curriculum_benchmark_v1.json \
  --output-dir outputs/continuous_benchmark_run \
  --asset-source unified \
  --enable-physics
```

## Benchmarks

Benchmark splits are shipped under [benchmarks/split_prompts](benchmarks/split_prompts) together with 110 lightweight geometry-only source scenes under [benchmarks/scenes](benchmarks/scenes):

- **AuthorBench:**
  - `authorbench_eval.json` — Stratified evaluation split (144 construction + 240 editing tasks across 63 scenes)
  - `authorbench_full.json` — Full AuthorBench pool (144 construction + 1,049 editing tasks)
  - `authorbench_editing.json` — Editing pool (1,049 tasks)
- **Navigation Curriculum:**
  - `navigation_curriculum_benchmark_v1.json` / `navigation_curriculum_benchmark_v2_100cases.json`

See [benchmarks/split_prompts/README.md](benchmarks/split_prompts/README.md), [docs/benchmark_format.md](docs/benchmark_format.md), and [docs/reproducibility/claim_to_script.md](docs/reproducibility/claim_to_script.md) for schema details and claim-to-script mappings.

## Environment Variables

All local paths are resolved through environment variables (never hardcoded):

| Variable | Purpose |
| --- | --- |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` | OpenAI-compatible VLM/LLM endpoint for live runs |
| `MUSE_DATA_ROOT`, `MUSE_ASSET_ROOT`, `MUSE_METADATA_ROOT` | Base directories for external datasets, 3D meshes, and retrieval metadata |
| `PTH_3DFUTURE_ASSETS` | Path to external `3D-FUTURE-model/` mesh directory |
| `OBJATHOR_ASSETS_BASE_DIR` | Path to external Objaverse / Objathor asset cache |
| `HOLODECK_DATASET_ROOT` | Path to external Holodeck dataset root (`2023_09_23`) |
| `MUSE_HOLODECK_MATERIALS_DIR` | Optional explicit path to Holodeck floor/wall material textures |
| `BLENDER_EXECUTABLE` | Path to Blender 4.x executable for photorealistic multi-view rendering |

## Citation

If you find MUSE or AuthorBench useful in your research, please consider citing our paper:

```bibtex
@inproceedings{xu2027muse,
  title={MUSE: Agentic 3D Scene Authoring via Memory-Grounded Incremental Requirement Satisfaction},
  author={Ruijie Xu and Xinnan Zhu and Jiayu Ying and Daoguo Dong and Yuzhou Ji and Xin Tan},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  url={https://arxiv.org/abs/2606.14168}
}
```

## Acknowledgements

We gratefully acknowledge the open-source projects, datasets, and research frameworks that inspired and supported MUSE:

- **VIGA** for inspiring the closed-loop, vision-grounded agentic 3D authoring paradigm and modular codebase heritage.
- **[SceneReVis](https://github.com/Runder-sun/SceneReVis)** ([Project Page](https://scenerevis.github.io/)) for foundational visual-feedback 3D scene revision ideas, rendering/evaluation utilities, and interactive studio design.
- **[Holodeck](https://github.com/allenai/Holodeck)**, **3D-FRONT / 3D-FUTURE**, and **[Objaverse / Objathor](https://objaverse.allenai.org/)** for 3D indoor asset libraries, materials, and retrieval tooling.
- **Imaginarium** and **[Edit-As-Act](https://github.com/SeongRaeNoh/Edit-As-Act)** for artist-crafted indoor scenes and scene-grounded editing formulations used in AuthorBench.
- **[Blender](https://www.blender.org/)** and **[Three.js](https://threejs.org/)** for photorealistic offline rendering and interactive 3D web visualization.

## License

This repository is released under the [MIT License](LICENSE). Third-party 3D datasets (3D-FRONT, 3D-FUTURE, Objaverse, Holodeck, Imaginarium, Edit-As-Act) remain subject to their respective upstream licenses.
