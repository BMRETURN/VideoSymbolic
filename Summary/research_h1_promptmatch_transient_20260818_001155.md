# H1.5a - Prompt-matched transient marker

- Run ID: `research_h1_promptmatch_transient_20260818_001155`
- Started: `2026-08-18 00:11:55`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_transient_20260818_001155`
- Hypothesis: Attribute binding degrades when the visual identity pointer disappears, independent of prompt wording.
- Prediction: This transient arm should underperform the paired persistent arm on attribute tracking.
- Classification: `confirmatory`

## Process

Use the same neutral prompt, seed, trajectories, labels and inference settings as H1.5b. Show the target ring only for the first four frames. Evaluate 2B and 7B behavior only.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.5 | 32 | n/a |
| qwen2_5_vl | ok | 0.5 | 32 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen2_5_vl`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_transient_20260818_001155/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_transient_20260818_001155/summary_all_models.json`

## Interpretation

Analyze only after both H1.5 arms finish; pair by sample_id.

## Paired result

This transient arm is analyzed jointly with `research_h1_promptmatch_persistent_20260818_001155`. Qwen2.5-VL-7B obtains 8/16 attribute and 8/16 spatial; Qwen3-VL-2B obtains 8/16 attribute and 8/16 spatial. Both models answer `right` on every spatial sample. See `Summary/H1.5_promptmatched_joint_analysis.md` for paired tests.
