# FAQ

## What can I run immediately without external datasets or GPU?

Right after `pip install -r requirements.txt && pip install -e .`, you can run:

- Zero-asset closed-loop mock smoke test (`scripts/test_viga_closed_loop.py --use-mock`)
- Standalone AuthorBench scorer (`scripts/score_authorbench.py`) on any exported scene JSON
- AuthorBench split validation and deterministic subset building (`scripts/audit_authorbench.py`, `scripts/build_authorbench_eval_subset.py`)
- Interactive **MUSE Studio** offline replay (`studio/server.py --mock --port 8012`)
- Full unit test suite (`python3 -m pytest tests`)

## Which external assets are needed for full-scale generation and rendering?

Large licensed third-party 3D datasets and retrieval embeddings are kept outside Git and configured via environment variables:

- **3D-FRONT / 3D-FUTURE** meshes (`PTH_3DFUTURE_ASSETS`)
- **Holodeck / Objathor** assets and materials (`HOLODECK_DATASET_ROOT`, `OBJATHOR_ASSETS_BASE_DIR`)
- Retrieval embeddings and metadata indices (`MUSE_METADATA_ROOT`)
- **Blender 4.x** for photorealistic multi-view rendering (`BLENDER_EXECUTABLE`)

See [datasets.md](datasets.md) for the complete external asset guide.

## Which requirements file should I install?

- `requirements.txt` (points to `requirements-lite.txt`): default lightweight install for core runtime, standalone scoring, and MUSE Studio.
- `requirements-full.txt`: adds GPU-oriented serving and embedding libraries (`torch`, `transformers`, `open-clip-torch`, `vllm`).
- `requirements-dev.txt`: adds `pytest` and `ruff`.

## Why is the core agent package named `VIGA_agent/`?

`VIGA_agent/` is retained as the internal Python package name for import compatibility across the closed-loop runtime and CLI scripts; it implements the MUSE framework. The external AuthorBench scorer under `src/muse/scorer/` is completely decoupled from `VIGA_agent/`.
