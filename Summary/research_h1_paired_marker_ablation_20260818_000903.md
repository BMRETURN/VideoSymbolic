# H1.4 - Paired persistent-marker ablation

- Run ID: `research_h1_paired_marker_ablation_20260818_000903`
- Started: `2026-08-18 00:09:03`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_paired_marker_ablation_20260818_000903`
- Hypothesis: Removing the target marker before the answer phase causes a temporal identity-maintenance gap.
- Prediction: On the exact H1.2 trajectories and labels, persistent-marker accuracy should exceed transient-marker accuracy by at least 20 points for 7B.
- Classification: `confirmatory-control`

## Process

Regenerate seed 20260819 with the same trajectories, colors, labels, fps, static camera, no occlusion, and linear motion as H1.2, changing only the marker from four initial frames to all frames and using the truthful matched prompt. Compare predictions by sample_id with the saved transient run.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.5 | 32 | n/a |
| qwen2_5_vl | ok | 0.8125 | 32 | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen2_5_vl`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_paired_marker_ablation_20260818_000903/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_paired_marker_ablation_20260818_000903/summary_all_models.json`

## Interpretation

Report paired discordant counts and exact McNemar p; the prompt wording also changes truthfully with marker persistence and is a documented limitation.

## Post-run paired analysis

Both models gain exactly 7/32 (+21.9 points), passing the preregistered effect-size rule:

| Model | Transient | Persistent | Persistent-only correct | Transient-only correct | Exact p |
|---|---:|---:|---:|---:|---:|
| Qwen3-VL-2B-Instruct | 9/32 | 16/32 | 7 | 0 | 0.0156 |
| Qwen2.5-VL-7B-Instruct | 19/32 | 26/32 | 7 | 0 | 0.0156 |

The effect is entirely task-specific:

- Attribute binding: 2B improves 1/16 -> 8/16 and 7B improves 9/16 -> 16/16. For each model, persistent-only=7, transient-only=0, exact p=0.0156.
- Spatial tracking: 2B remains 8/16 and 7B remains 10/16, with identical per-sample correctness under both marker conditions.

Interpretation: keeping the identity pointer visible restores target-feature retrieval but does not affect left/right selection. This supports a dissociation between temporal identity-to-feature binding and spatial answer selection. The transient and persistent prompts truthfully differ, so a prompt-matched replication is required before attributing the effect solely to visual memory.
