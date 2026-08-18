# H1.17b - Color-balanced transient coherence baseline

- Run ID: `research_h117b_color_balanced_transient_20260818_151150`
- Started: `2026-08-18 15:11:50`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_transient_20260818_151150`
- Hypothesis: L48 cross-region coherence failures generalize across directed color relations.
- Prediction: The independent 32B paired behavior gate passes before residual intervention.
- Classification: `confirmatory`

## Process

Seed 20260918 and all 30 directed color relations were frozen before inference.

## Results

| Model | Status | Controlled accuracy | Real accuracy | Real completed | Real failures | Intervention flip |
|---|---:|---:|---:|---:|---:|---:|
| qwen3_vl_32b_instruct | ok | 0.31666666666666665 | n/a | n/a | 0 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_32b_instruct`
- Completed summaries: `1/1`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_transient_20260818_151150/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_transient_20260818_151150/summary_all_models.json`

## Interpretation

Attribute accuracy was `9/60` with 100% parse; spatial accuracy was `29/60` with a 59/60 right-answer bias. This arm establishes the independent transient baseline for the paired H1.17b behavior gate and is not interpreted in isolation.
