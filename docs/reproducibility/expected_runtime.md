# Expected Runtime and Resource Profile

This guide summarizes the compute and asset requirements across the entrypoints shipped in this repository.

## Tier 1: Lightweight Local Checks & Offline Demo (CPU-Only, Seconds)

These commands run immediately after `pip install -r requirements.txt && pip install -e .` with no GPU, no API key, no Blender, and no external 3D datasets:

- `python3 scripts/check_release_hygiene.py` — Verify repository hygiene (paths, secrets, file sizes).
- `python3 scripts/audit_authorbench.py` — Validate AuthorBench split schemas, lightweight source scenes, and subset determinism.
- `python3 -m pytest tests` — Run the unit test suite (I/O, scene formats, AuthorBench, standalone scorer, runtime & Studio).
- `python3 scripts/test_viga_closed_loop.py --use-mock --case study_add_bookshelf --output-root outputs/mock_smoke` — Run a zero-asset closed-loop mock smoke test.
- `python3 scripts/score_authorbench.py --benchmark benchmarks/split_prompts/authorbench_eval.json --pred-dir <pred_dir> --output-dir <out_dir>` — Independently score exported scene predictions.
- `python3 studio/server.py --mock --port 8012` — Launch **MUSE Studio** locally with built-in offline replay cases.

## Tier 2: Live Single-Scene Authoring (API Key Required, Minutes)

- `python3 scripts/check_env.py` — Verify local environment dependencies and configured asset paths.
- `python3 scripts/test_viga_closed_loop.py --case custom_prompt --prompt "..." --base-url "$OPENAI_BASE_URL" --api-key "$OPENAI_API_KEY" --model "$OPENAI_MODEL" --max-turns 6` — Run live closed-loop authoring against any OpenAI-compatible VLM/LLM endpoint.
- `python3 studio/server.py --mock --enable-real-runs --port 8012` — Enable interactive live background runs inside **MUSE Studio**.

## Tier 3: Full Benchmark & Photorealistic Rendering (GPU + External Datasets)

- `python3 scripts/run_viga_continuous_creation_benchmark.py --benchmark-file benchmarks/split_prompts/navigation_curriculum_benchmark_v1.json --output-dir outputs/continuous_run --asset-source unified --enable-physics` — Run multi-stage continuous creation / curriculum suites (add `--dry-run` to preview commands).
- Full AuthorBench construction and editing runs with photorealistic multi-view rendering require `pip install -r requirements-full.txt`, precomputed retrieval metadata from [`jay332821/MUSE-AuthorBench`](https://huggingface.co/datasets/jay332821/MUSE-AuthorBench), upstream third-party 3D datasets (`PTH_3DFUTURE_ASSETS`, `HOLODECK_DATASET_ROOT`, `OBJATHOR_ASSETS_BASE_DIR`), and Blender 4.x (`BLENDER_EXECUTABLE`). See [docs/datasets.md](../datasets.md) for setup details.
