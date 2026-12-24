# Claim-to-Script Map

This note maps the main MUSE paper claims to runnable entrypoints in this repository.

## Claim 1: MUSE performs controllable 3D scene authoring via memory-grounded incremental requirement satisfaction.

- Main CLI entry: `scripts/test_viga_closed_loop.py`
- Core closed loop: `VIGA_agent/closed_loop.py`
- Requirement compilation: `VIGA_agent/brief_parser.py`
- Incremental execution & asset selection: `VIGA_agent/planner.py`, `VIGA_agent/executor.py`, `VIGA_agent/asset_selector.py`
- Verification and feedback: `VIGA_agent/hard_requirement_verifier.py`, `VIGA_agent/feedback_agent.py`, `VIGA_agent/physics.py`
- Persistent working & long-term memory: `VIGA_agent/memory_updater.py`, `VIGA_agent/long_term_memory.py`, `VIGA_agent/memory/`, `VIGA_agent/skills/`
- Room floor/wall surface synthesis: `VIGA_agent/surface_agent.py`

> `VIGA_agent` is retained as the internal Python module name for import compatibility; it implements the MUSE agent described in the paper.

Zero-asset quick verification:

```bash
python3 scripts/test_viga_closed_loop.py --use-mock --case study_add_bookshelf --output-root outputs/mock_smoke
```

## Claim 2: AuthorBench evaluates both constrained construction and preservation-aware editing at requirement level.

- **AuthorBench splits & source scenes**:
  - Full split (144 construction + 1,049 editing): `benchmarks/split_prompts/authorbench_full.json`
  - Stratified evaluation split (144 construction + 240 editing): `benchmarks/split_prompts/authorbench_eval.json`
  - Editing pool (1,049 tasks): `benchmarks/split_prompts/authorbench_editing.json`
  - Bundled lightweight source scenes (110 geometry-only `scene.json` files): `benchmarks/scenes/`
- Deterministic eval-subset builder: `scripts/build_authorbench_eval_subset.py`
- Dataset & source-scene validator: `scripts/audit_authorbench.py`
- Multi-stage benchmark runner: `scripts/run_viga_continuous_creation_benchmark.py`

Quick verification:

```bash
python3 scripts/audit_authorbench.py
python3 scripts/build_authorbench_eval_subset.py
```

## Claim 3: Goal satisfaction, preservation, and physical plausibility are evaluated independently of the internal loop verifier.

- **Standalone decoupled AuthorBench scorer** (zero imports from `VIGA_agent/`):
  - CLI entrypoint: `scripts/score_authorbench.py`
  - Standalone package: `src/muse/scorer/` (`schema.py`, `geometry.py`, `matcher.py`, `predicates.py`, `physics.py`, `evaluator.py`)
  - Unit test suite: `tests/test_scorer.py`
- Outputs `case_metrics.json`, `summary.json`, and `summary.tsv` covering `Obj_GF`, `Rel_GF`, `Surf_GF`, `Zone_GF`, `Macro_GF`, `All-Goal`, `PR`, `UCR`, `joint_edit_success`, 3D OBB `OOB`/`Col.` (including introduced editing deltas), and explicit `invalid_cases` reporting.

Example usage:

```bash
# Score a directory of predicted scenes against AuthorBench
python3 scripts/score_authorbench.py \
  --benchmark benchmarks/split_prompts/authorbench_eval.json \
  --pred-dir outputs/my_method \
  --output-dir outputs/my_method/metrics

# Score a single predicted scene
python3 scripts/score_authorbench.py \
  --benchmark benchmarks/split_prompts/authorbench_eval.json \
  --case-id construct_bedroom_bedroom_basic_01 \
  --pred-scene outputs/my_method/bedroom_01.json \
  --output-dir outputs/my_method/single_eval
```

Additional auxiliary geometry/aesthetic evaluators:

- Mesh/collision & out-of-bounds geometry evaluator: `eval/myeval.py`
- Voxel occupancy / overlap evaluator: `eval/voxel_eval.py`
- VLM aesthetic/semantic judge template: `eval/vlm_scene_eval.py`

## Claim 4: Downstream navigation benchmarks are packaged alongside AuthorBench.

- Navigation benchmark definitions:
  - `benchmarks/split_prompts/navigation_curriculum_benchmark_v1.json`
  - `benchmarks/split_prompts/navigation_curriculum_benchmark_v2_100cases.json`

## Claim 5: MUSE exposes an interactive inspection and replay studio.

- Backend server & web UI: `studio/server.py`, `studio/public/`
- Self-contained offline replay samples: `studio/samples/`

Launch locally with:

```bash
python3 studio/server.py --mock --port 8012
```
