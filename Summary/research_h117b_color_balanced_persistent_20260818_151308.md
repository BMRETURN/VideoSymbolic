# H1.17b - Color-balanced persistent coherence ceiling

- Run ID: `research_h117b_color_balanced_persistent_20260818_151308`
- Started: `2026-08-18 15:13:08`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_persistent_20260818_151308`
- Hypothesis: L48 cross-region coherence failures generalize across directed color relations.
- Prediction: The independent 32B paired behavior gate passes before residual intervention.
- Classification: `confirmatory`

## Process

Seed 20260918 and all 30 directed color relations were frozen before inference.

## Results

| Model | Status | Controlled accuracy | Real accuracy | Real completed | Real failures | Intervention flip |
|---|---:|---:|---:|---:|---:|---:|
| qwen3_vl_32b_instruct | ok | 0.75 | n/a | n/a | 0 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_32b_instruct`
- Completed summaries: `1/1`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_persistent_20260818_151308/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h117b_color_balanced_persistent_20260818_151308/summary_all_models.json`

## Interpretation

Attribute accuracy was `60/60` with exactly ten predictions per color; spatial accuracy was `30/60` with a constant-right output. Paired against the transient arm, the attribute effect is 51 repairs, zero regressions, and two-sided exact `p=8.88e-16`, so the pre-registered behavior gate passes.
