# H1.1 - 7B capacity discriminator

- Run ID: `research_h1_capacity_7b_20260818_000031`
- Started: `2026-08-18 00:00:31`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_capacity_7b_20260818_000031`
- Hypothesis: The chance-level 2B result is caused by insufficient temporal-binding capacity rather than an unobservable task.
- Prediction: A capacity explanation predicts Qwen2.5-VL-7B improves clean behavioral accuracy by at least 10 percentage points over the 2B result (46.9%) and does not collapse to a constant spatial answer.
- Classification: `exploratory`

## Process

Repeat the exact temporal-binding-v2 seed, frame rate, videos, prompts, RSA, sampled CMA, and small intervention used in the 2B pilot. Change only the model to Qwen2.5-VL-7B-Instruct. Strict intervention requires a correct baseline and an actual answer change.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen2_5_vl | ok | 0.59375 | 32 | 0.2857142857142857 |

## Integrity Checks

- Requested models: `qwen2_5_vl`
- Completed summaries: `1/1`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_capacity_7b_20260818_000031/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_capacity_7b_20260818_000031/summary_all_models.json`

## Interpretation

If 7B remains near chance, simplify task observability before testing 32B. If 7B succeeds, deepen the scale/circuit hypothesis.

## Post-run analysis

- Qwen2.5-VL-7B reached 19/32 (59.4%), versus 15/32 (46.9%) for Qwen3-VL-2B on identical samples. This meets the preregistered +10-point discriminator.
- The paired table is: both correct 13, only 2B correct 2, only 7B correct 6, neither correct 11. Two-sided exact McNemar p is approximately 0.29, so the pilot is underpowered and does not establish a scale effect.
- Spatial accuracy is 10/16, but predictions remain strongly biased (`right` 14/16). Attribute accuracy is 9/16.
- Strict intervention succeeds on 2/7 baseline-correct samples. Both successes are `left -> right`; no `right -> left` intervention succeeds. This asymmetry is consistent with amplifying the model's right-answer prior rather than manipulating a symmetric identity code.
- The exploratory CMA peaks follow retrieval layer 12 -> selection layer 19 -> feature layer 27. This qualitative stage ordering matches H1 and is absent in the 2B pilot, but it is based on six discovery groups and sampled heads without negative controls.
- Mention-token RSA peaks at target ID r=0.150 (L12) and attribute r=0.188 (L15). These values are lower than the 2B RSA peaks despite better behavior, further warning that RSA magnitude is not a capability metric.

Conclusion: weak evidence favors a capacity contribution, and stage ordering is a promising candidate finding. Before 32B/full scans, calibrate an easy observable condition and test left/right-symmetric intervention controls across seeds.
