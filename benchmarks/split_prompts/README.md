# AuthorBench Splits Layout

AuthorBench public benchmark splits and source scenes:

- **Full split**: `authorbench_full.json` (**144 construction + 1,049 editing = 1,193 cases**)
- **Editing pool**: `authorbench_editing.json` (1,049 editing cases across 108 residential/office scenes)
- **Evaluation subset**: `authorbench_eval.json` (**144 construction + 240 editing = 384 cases** across 63 unique editing scenes)
- **Lightweight source scenes**: `../scenes/` (**110 geometry-only `scene.json` files** — 108 residential/office editing scenes under `e2a/` and `imaginarium/` plus 2 construction room shells `construction/kitchen_01.json` and `construction/office_01.json`, ~2.65 MB total, zero mesh files)

Downstream navigation splits:

- `navigation_curriculum_benchmark_v1.json`
- `navigation_curriculum_benchmark_v2_100cases.json`

## Rebuilding, Validating & Scoring Splits

```bash
# Deterministically rebuild the stratified evaluation subset
python3 scripts/build_authorbench_eval_subset.py \
  --input-full benchmarks/split_prompts/authorbench_full.json \
  --output benchmarks/split_prompts/authorbench_eval.json

# Validate benchmark schema, source scenes, and subset determinism
python3 scripts/audit_authorbench.py

# Score predictions independently with the standalone AuthorBench scorer
python3 scripts/score_authorbench.py \
  --benchmark benchmarks/split_prompts/authorbench_eval.json \
  --pred-dir outputs/my_method \
  --output-dir outputs/my_method/metrics
```

## Editing Difficulty Taxonomy (E1–E4)

Editing tasks are organized along four `edit_complexity` tiers (`E1_atomic` through `E4_compound`), orthogonal to `scene_complexity` (`S1_simple`–`S4_extreme`):

| `edit_complexity` | `complexity_tier` | Full Pool | Eval Split | Operation Subtypes Included |
| --- | --- | ---: | ---: | --- |
| `E1_atomic` | `easy` | 281 | 60 | `add`, `remove_unique`, `scale_simple`, `simple_against_wall` |
| `E2_grounded` | `medium` | 281 | 60 | `add_with_relation`, `attach_or_against_wall`, `move_relation`, `place_on_support`, `place_under_support`, `scale_axis_or_ratio` |
| `E3_structured` | `hard` | 211 | 60 | `edit_with_forbid`, `edit_with_preserve`, `replace`, `replace_then_relation`, `replace_then_support_wall`, `rotate_face`, `rotate_parallel`, `scale_with_relation_or_preserve` |
| `E4_compound` | `complex` | 276 | 60 | `add_support_relation`, `multi_object_quantity`, `preserve_forbid_compound`, `remove_add`, `replace_add_move`, `transform_compound` |

## Eval Subset Stratification

`authorbench_eval.json` retains all 144 construction cases and deterministically samples **240 editing cases** via `muse.authorbench.build_eval_subset_payload()` on the `4 x 6` `(edit_complexity, room_type)` grid (`10` cases per cell, prioritizing transform-first subtype coverage, scene diversity, source diversity, harder `scene_complexity`, and `case_id`).
