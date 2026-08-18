# H1.7a - Held-out transient CMA confirmation

- Run ID: `research_h17_heldout_transient_20260818_095631`
- Started: `2026-08-18 09:56:31`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h17_heldout_transient_20260818_095631`
- Hypothesis: A transient pointer does not sustain the discovery-selected middle-layer identity-selection gate.
- Prediction: This arm has weaker L19H23 and L19 selection CMA than the paired persistent arm.
- Classification: `confirmatory`

## Process

Evaluate 24 held-out paired groups and retain per-example CMA on the fixed H1.6 grid.

## Results

| Model | Status | Controlled accuracy | Real accuracy | Real completed | Real failures | Intervention flip |
|---|---:|---:|---:|---:|---:|---:|
| qwen2_5_vl | ok | 0.4791666666666667 | n/a | n/a | 0 | n/a |

## Integrity Checks

- Requested models: `qwen2_5_vl`
- Completed summaries: `1/1`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h17_heldout_transient_20260818_095631/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h17_heldout_transient_20260818_095631/summary_all_models.json`

## Interpretation

Analyze only after both arms complete using the pre-registered H1.7 endpoints.
