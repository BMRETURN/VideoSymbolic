# H1.14b Protocol: Held-Out Residual Handoff Confirmation

## Status

Pre-registered before running residual token patches on `binding_0024` through `binding_0047`, 2026-08-18.

## Confirmatory claim

The temporal identity pointer undergoes a depth-wise handoff in the decoder residual stream: it is naturally necessary in video-token positions at L12, becomes mixed at L19, and is naturally necessary in post-video text positions at L27.

## Held-out data

- Qwen2.5-VL-7B-Instruct.
- H1.10 groups `binding_0024` through `binding_0047` only.
- These 24 groups were not loaded or evaluated by the H1.14a runner.
- Persistent recipients, matched transient donors, direct `alpha=1` replacement.
- Same residual-stream implementation and 12 frozen conditions as H1.14a.

## Statistics

- Unit: paired video group.
- Harm vector: `baseline_correct - patched_correct`.
- 100,000 deterministic paired-bootstrap resamples, seed `20260910`.
- All comparisons use the same groups and operate on per-group harm differences.

## Confirmatory endpoints

1. **L12 video dominance:** `harm(L12 video_all) - harm(L12 post_video_text) >= 0.15`, with 95% paired-bootstrap CI above zero.
2. **L27 text dominance:** `harm(L27 post_video_text) - harm(L27 video_all) >= 0.15`, with CI above zero.
3. **Video-to-text crossover:** `(L12 video - L12 text) + (L27 text - L27 video) >= 0.30`, with CI above zero.
4. **Full-sequence positive control:** L12, L19, and L27 full-sequence conditions each agree with the transient reference on 100% of groups and have at least 95% parse rate.

All four must pass for a confirmed residual handoff claim.

## Ordered-transition audit

Report whether mean harms satisfy both strict orders:

- video: L12 > L19 > L27;
- post-video text: L12 < L19 < L27.

Also report paired CIs for L12-video minus L19-video and L27-text minus L19-text. This audit refines where the handoff occurs but does not change the four confirmation endpoints.

## Additional audits

- L19 final-token residual condition remains a negative-localization comparator.
- L19 early-quarter and late-three-quarter video conditions test whether the small middle-layer video effect is temporally concentrated.
- At least three predicted answer classes and 95% parse rate are required for every condition contributing to the claim.

## Guardrails

- H1.14a and H1.14b are never pooled for confirmatory confidence intervals.
- Full-sequence reproduction is a reachability check, not a localized mechanism result.
- A crossover without parse/class diversity is invalid.
- Confirmation is specific to Qwen2.5-VL-7B and the controlled task until cross-model and real-video validation are complete.
