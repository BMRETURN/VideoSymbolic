# H1.5b - Prompt-matched persistent marker

- Run ID: `research_h1_promptmatch_persistent_20260818_001155`
- Started: `2026-08-18 00:11:55`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_persistent_20260818_001155`
- Hypothesis: Attribute binding improves when the visual identity pointer remains visible, independent of prompt wording.
- Prediction: This persistent arm should exceed the paired transient arm by at least 20 points on attribute tracking.
- Classification: `confirmatory`

## Process

Use the same neutral prompt, seed, trajectories, labels and inference settings as H1.5a. Keep the target ring visible in every frame. Evaluate 2B and 7B behavior only.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.375 | 32 | n/a |
| qwen2_5_vl | ok | 0.71875 | 32 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen2_5_vl`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_persistent_20260818_001155/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_promptmatch_persistent_20260818_001155/summary_all_models.json`

## Interpretation

Pair by sample_id and report exact McNemar tests for attribute and spatial tasks separately.

## Paired result

- Qwen2.5-VL-7B attribute: transient 8/16 -> persistent 15/16; persistent-only=7, transient-only=0, exact p=0.0156. The confirmatory endpoint passes.
- Qwen3-VL-2B attribute: transient 8/16 -> persistent 4/16; persistent-only=0, transient-only=4, exact p=0.125. The effect does not generalize downward in scale.
- Spatial: both models remain 8/16 in both arms with identical per-sample correctness and constant `right` predictions.

Interpretation: a persistent visual identity pointer selectively enables feature binding in 7B, while the same pointer is not reliably exploited by 2B. The marker effect is feature-specific rather than a general visual salience gain.
