# H1.17 Protocol: L48 Cross-Region Coherence Restoration

## Status

Pre-registered after H1.16b exposed five L48 partial-patch failures and before running any joint-region or pre-video-prefix intervention, 2026-08-18.

## Question

Are the L48 off-palette outputs caused by an incoherent combination of donor video state and recipient downstream text state, rather than by ordinary damage from patching a large residual region?

## Data and frozen evidence

- Reuse the 48 independent-seed groups from H1.16b (`20260915`); their 32B behavior gate already passed.
- Reuse, without recomputation, the frozen H1.16b outcomes for L48 `video_all`, `post_video_text`, and `full_sequence`.
- The five observed gray cases define an error-audit subset only. They cannot establish color-relation generality in H1.17.

## New interventions

At L48, partition each aligned prefill sequence at the first video-token position:

1. `pre_video_context`: all positions before the first video token;
2. `video_and_downstream`: every position from the first video token through the final prompt token.

These two non-overlapping regions must cover the full sequence. Patch each region separately from the matched transient donor into the persistent recipient at `alpha=1`. Record donor-recipient maximum absolute residual difference in the pre-video region before generation.

## Confirmatory endpoints

1. **Causal-prefix negative control:** pre-video-only replacement preserves the persistent parsed answer for at least 95% of groups and produces no off-palette outputs.
2. **Joint-region reachability:** video-and-downstream replacement matches the transient parsed answer for 100% of groups with parse rate at least 95%.
3. **Coherence restoration:** joint-region transient agreement exceeds the per-group maximum agreement of the two existing partial patches (`video_all`, `post_video_text`) by at least 0.05, with 100,000-resample paired-bootstrap CI above zero using seed `20260917`.
4. **Gray-case resolution:** all five frozen gray cases become their transient reference answer under joint-region replacement, while pre-video-only replacement remains the persistent answer.
5. **Prefix invariance audit:** the maximum absolute transient-persistent L48 residual difference over pre-video positions is at most `1e-6` for every group.

All five endpoints must pass to support L48 cross-region coherence restoration on this seed.

## Guardrails

- H1.17 tests a newly introduced joint condition, but the gray subset was discovered on these groups. A positive result motivates, rather than substitutes for, an independent color-balanced replication.
- `video_and_downstream` is a coherence intervention, not a localized memory claim; it includes structural video-boundary tokens and the post-video query.
- Failure of prefix invariance invalidates the simple partition interpretation and requires explicit three-region patching.
- Off-palette means the generated text contains none of the six registered color answers; it is not silently counted as a seventh class.
