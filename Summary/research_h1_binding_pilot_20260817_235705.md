# H1 - Temporal entity-binding circuit pilot

- Run ID: `research_h1_binding_pilot_20260817_235705`
- Started: `2026-08-17 23:57:05`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_binding_pilot_20260817_235705`
- Hypothesis: Identity, position, and visual attributes are causally separable in a sparse set of attention heads, and identity-selection effects peak later than identity-retrieval effects.
- Prediction: Condition-specific top heads exceed matched random-head controls and show retrieval-before-selection layer ordering across at least two model families.
- Classification: `exploratory`

## Process

Run a leakage-resistant 16-group temporal-binding-v2 pilot on Qwen3-VL-2B-Instruct. Measure behavior and RSA, sample eight layers and eight heads uniformly for three CMA contrasts, then run a small directional intervention. This is signal discovery only; formal claims require the preregistered negative controls and held-out seeds.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.46875 | 32 | 0.5833333333333334 |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct`
- Completed summaries: `1/1`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_binding_pilot_20260817_235705/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h1_binding_pilot_20260817_235705/summary_all_models.json`

## Interpretation

A positive CMA or flip rate in this pilot selects the next experiment; it is not confirmatory causal evidence.

## Post-run audit

- Behavior is at chance: spatial 8/16 and attribute 7/16. The model answered `right` for all 16 spatial questions.
- The raw 7/12 intervention target rate is not a causal flip. Every patched answer remained `right`; samples whose requested counterfactual happened to be `right` were counted by the legacy metric.
- Under the corrected definition, a sample is eligible only if baseline equals the original label, and success additionally requires patched output to change to the counterfactual label. Strict result: 0/5 eligible samples.
- RSA found target-ID information at the mention token (best r=0.200 at layer 5) and attribute information (best r=0.364 at layer 5), but the last-token representations were weak and no behavioral/causal effect followed.
- CMA maxima were small: 0.0625 for identity retrieval/selection and 0.0208 for feature retrieval over six discovery groups. With no negative-control advantage and no strict intervention success, these are not evidence of localized binding heads.

Conclusion: Qwen3-VL-2B-Instruct does not reliably solve temporal-binding-v2 under this setup. The next discriminating experiment is the same protocol on Qwen2.5-VL-7B; if 7B also remains at chance, task observability/frame sampling must be simplified before further mechanism scans.
