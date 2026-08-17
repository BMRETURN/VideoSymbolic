# H5.0 - NarrativeTrack external-validity smoke

- Run ID: `research_h5_narrativetrack_smoke_20260818_005837`
- Started: `2026-08-18 00:58:37`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h5_narrativetrack_smoke_20260818_005837`
- Hypothesis: The real-video evaluation path can measure temporal entity consistency without answer leakage or parser ambiguity.
- Prediction: All 20 sampled videos decode, at least 90% of outputs parse, and metrics are separated by NarrativeTrack metadata.
- Classification: `engineering validation`

## Process

Evaluate a deterministic, stratified 20-sample subset of binary and multiple-choice NarrativeTrack questions with Qwen2.5-VL-7B-Instruct.

## Results

| Model | Status | Controlled accuracy | Real accuracy | Real completed | Real failures | Intervention flip |
|---|---:|---:|---:|---:|---:|---:|
| qwen2_5_vl | ok | n/a | 0.3125 | 16 | 4 | n/a |

## Integrity Checks

- Requested models: `qwen2_5_vl`
- Completed summaries: `1/1`
- Failed models: `qwen2_5_vl`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h5_narrativetrack_smoke_20260818_005837/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h5_narrativetrack_smoke_20260818_005837/summary_all_models.json`

## Interpretation

Do not treat this small smoke as a benchmark result or mechanism validation.
