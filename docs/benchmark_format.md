# Benchmark Format

This document describes the public benchmark files shipped under
`benchmarks/split_prompts/` and the lightweight source scenes under
`benchmarks/scenes/`.

## Main Files

### AuthorBench

- `benchmarks/split_prompts/authorbench_full.json` (144 construction + 1,049 editing = 1,193 cases)
- `benchmarks/split_prompts/authorbench_eval.json` (144 construction + 240 editing = 384 cases)
- `benchmarks/split_prompts/authorbench_editing.json` (1,049 residential/office editing cases)
- `benchmarks/scenes/` (110 lightweight geometry-only `scene.json` files: 108 residential/office editing scenes + 2 construction shells `construction/kitchen_01.json`, `construction/office_01.json`)

### Downstream Navigation Splits

- `benchmarks/split_prompts/navigation_curriculum_benchmark_v1.json`
- `benchmarks/split_prompts/navigation_curriculum_benchmark_v2_100cases.json`

## AuthorBench Layout

The AuthorBench JSON files are organized as top-level objects with fields:

- `benchmark_name`
- `version`
- `description`
- `room_types` (`bedroom`, `living_room`, `dining_room`, `office`, `kitchen`, `study_room`)
- `metrics`
- `construction_cases`
- `editing_cases`
- `summary`

### Construction Cases

Construction cases describe initial scene authoring tasks:

- `case_id`
- `room_type`
- `prompt` (all required inventory, wall/support/relation/window constraints, and `zone` groupings stated explicitly)
- `goal_checks` (`count`, `absent`, `wall`, `support`, `relation`, `zone`)
- `complexity_tier`
- `initial_scene_path` (for `kitchen` and `office` room-shell cases, pointing to `benchmarks/scenes/construction/{kitchen_01,office_01}.json`)

### Editing Cases

Editing cases extend the construction protocol with preservation-aware editing metadata:

- `case_id`
- `room_type`
- `prompt` (multi-instance targets, rotation references, and preserved objects include explicit spatial cues and UIDs)
- `edit_complexity` (`E1_atomic`, `E2_grounded`, `E3_structured`, `E4_compound`)
- `operation_subtype`
- `quantity_burden` (`Q0_single_target`, `Q1_two_to_three_targets`, `Q2_four_plus_targets`)
- `target_objects` (carrying `uid`, `keyword`, and optional `spatial_cue` / `disambiguated` when `>= 2` instances exist)
- `goal_checks` (`exists`, `count`, `uid_absent`, `max_count_delta`, `position_unchanged`, `scale`, `rotate`, `relation`, `support`, `wall`, `absent`)
- `preserve_checks` (each `preserve_object` carries an explicit `uid`, `keyword`, `attributes`, and `tolerance`)
- `initial_scene_id`
- `initial_scene_path` (relative path inside `benchmarks/scenes/...`)
- `source` (`e2a` or `imaginarium`)
- `scene_complexity` (`S1_simple`, `S2_medium`, `S3_dense`, `S4_extreme`)

### Lightweight Source Scene Format (`benchmarks/scenes/`)

Each exported `scene.json` is strictly geometry- and metadata-only (zero mesh/texture files and zero machine-local paths):

- `room_type`, `room_id`, `layout_mode`, `source`, optional `scene_complexity` and `calibration_scale_factor`
- `room_envelope`: `bounds_bottom` (`y=0.0`) and `bounds_top` (`y=height`)
- `floor`: `{id, polygon}`
- `walls`: 4 cardinal walls (`north`, `east`, `south`, `west`) with consistent `id`, `direction`, `segment`, `polygon`, and `outward_normal`
- `objects`: furniture/decor objects with `uid`, canonical `category`, `label`, `desc`, bottom-Y `pos`, metric `size`, unit quaternion `rot`, `placement`, and `editable`

## Eval Subset & Validation

The deterministic builder in `muse.authorbench` and
`scripts/build_authorbench_eval_subset.py` reconstructs
`authorbench_eval.json` from `authorbench_full.json`
deterministically.

Run `python3 scripts/audit_authorbench.py` to validate dataset schema and
source-scene consistency, and run `python3 scripts/score_authorbench.py` to
evaluate predicted scenes using the standalone `muse.scorer` package.

## Navigation Benchmarks

The navigation benchmark files define downstream navigation-oriented evaluation
cases packaged alongside AuthorBench.
