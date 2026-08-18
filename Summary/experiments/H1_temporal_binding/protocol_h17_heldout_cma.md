# H1.7 Protocol: Held-Out Identity-Selection Gate Confirmation

## Status

Pre-registered before execution on 2026-08-18.

## Confirmatory question

Does the H1.6 middle-layer identity-selection candidate replicate on unseen videos when CMA effects are retained per example?

## Design

- Model: Qwen2.5-VL-7B-Instruct.
- Held-out generator seed: `20260901` (not used in H1.4-H1.6).
- 24 paired groups; 48 behavioral questions per arm.
- Transient/persistent arms differ only in whether the target ring disappears after frame 3.
- Same neutral prompt, trajectories, labels, 4 fps sampling, static camera, no occlusion, and linear motion.
- CMA screen: 24 groups, eight uniformly spaced language layers and eight uniformly spaced heads.
- Discovery-selected head: L19H23 for `temporal_id_selection`.
- Discovery-selected late layer: L27 for `feature_retrieval`.

## Pre-registered endpoints

### Behavioral endpoint

Supported if persistent-marker attribute accuracy exceeds transient-marker accuracy by at least 20 percentage points and exact paired McNemar `p < 0.05`. Spatial accuracy must change by at most 5 percentage points.

### Primary mechanism endpoint

For each paired group, compute persistent minus transient CMA at L19H23 under `temporal_id_selection`. Supported if:

1. mean difference is at least `0.03`;
2. the 95% paired bootstrap confidence interval excludes zero; and
3. L19H23 ranks in the top 10 persistent selection heads on the fixed 64-head grid.

### Layer-level endpoint

Average selection CMA across the eight sampled L19 heads for each group. Supported if the persistent-minus-transient mean is at least `0.005` and its 95% paired bootstrap confidence interval excludes zero.

### Secondary endpoints

- Persistent-minus-transient selection-grid mean exceeds the feature-grid mean difference.
- L27 feature-retrieval layer mean is positive under persistent pointers and exceeds its transient counterpart.
- Report discovery-versus-confirmation head-rank correlation and top-k overlap, without making them pass/fail criteria.

## Statistical procedure

- Pair all effects by `group_id`.
- Use 100,000 deterministic paired bootstrap resamples with seed `20260901`.
- Use exact two-sided McNemar tests for paired behavioral correctness.
- Do not substitute head-level observations for independent examples.

## Interpretation guardrails

- H1.7 can confirm the held-out candidate, but cannot establish specificity over random or shuffled donors.
- If the primary head fails but the L19 layer succeeds, interpret the mechanism as distributed middle-layer gating rather than a stable single head.
- If both fail, retire the L19H23 claim and broaden rather than selecting a new peak from this confirmation set.
- Random-head, bottom-head, shuffled-donor, and reverse-patching controls remain mandatory in H1.8 before a circuit claim.
