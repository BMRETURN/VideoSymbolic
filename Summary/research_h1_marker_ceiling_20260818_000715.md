# H1.3 - Persistent-marker visual ceiling

- Run ID: `research_h1_marker_ceiling_20260818_000715`
- Started: `2026-08-18 00:07:15`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_marker_ceiling_20260818_000715`
- Hypothesis: The models understand the black-ring target cue when it remains visible at answer time.
- Prediction: With the ring present in every frame, both position and attribute should be directly readable; Qwen2.5-VL-7B should exceed 80% overall and use both spatial labels.
- Classification: `confirmatory-control`

## Process

Keep the black ring on the target for all 16 frames. Use 4 fps inference, static camera, no occlusion, linear motion, and late color reveal. Evaluate Qwen3-VL-2B-Instruct and Qwen2.5-VL-7B-Instruct. This tests cue recognition and task ceiling, not temporal memory.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.6875 | 32 | n/a |
| qwen2_5_vl | ok | 0.90625 | 32 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen2_5_vl`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_marker_ceiling_20260818_000715/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_marker_ceiling_20260818_000715/summary_all_models.json`

## Interpretation

A low ceiling invalidates the current ring-based task; redesign the cue before any mechanism claim.

## Post-run analysis

- Qwen2.5-VL-7B reached 29/32 (90.6%), passing the preregistered ceiling. Attribute was 16/16 and spatial was 13/16; both left and right were generated.
- Qwen3-VL-2B reached 22/32 (68.8%), with 11/16 on each task. It recognizes the cue partially but retains a 13/16 right-answer bias.
- Compared descriptively with the transient easy run, 7B rises from 59.4% to 90.6% and 2B from 28.1% to 68.8%. Because seeds differ, these deltas are not yet paired causal estimates.

Conclusion: the ring cue, prompt, colors, and final positions are observable, especially for 7B. The central bottleneck is consistent with maintaining target identity after the marker disappears. A same-seed persistent-vs-transient ablation is now justified.
