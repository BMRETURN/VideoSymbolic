# H1.8 Protocol: Identity-Selection Gate Specificity Controls

## Status

Pre-registered before control analysis and intervention execution on 2026-08-18.

## Goal

Test whether the held-out L19H23 effect is specific to a discovery-selected head and a semantically appropriate donor, rather than generic activation movement or the model's right-answer bias.

## Head controls

All control heads are selected using H1.6 discovery data only.

- Candidate: L19H23.
- Same-layer bottom controls: L19H0, L19H12, L19H27, the three lowest discovery scores at L19.
- Same-layer random controls: L19H15, L19H19, L19H8, sampled with seed `20260902` after excluding the candidate and bottom controls.
- Confirmation data: the untouched per-example H1.7 marker contrast.

Primary head-specificity endpoints:

1. candidate marker contrast minus bottom-control mean is at least `0.10`, with paired-bootstrap 95% CI above zero;
2. candidate marker contrast minus random-control mean is at least `0.05`, with paired-bootstrap 95% CI above zero.

## Donor controls

Use the H1.7 persistent videos and patch only L19H23 at the final prompt token.

- `matched_forward`: clean baseline, its paired `swap_id` donor; target `a1 -> a1_star`.
- `matched_reverse`: `swap_id` baseline, its paired clean donor; target `a1_star -> a1`.
- `shuffled_same_label`: clean baseline, another group's `swap_id` donor whose counterfactual selection label equals the current target label.
- `shuffled_opposite_label`: clean baseline, another group's `swap_id` donor whose counterfactual selection label equals the current source label.

Donors are rotated deterministically within label strata and never use the current group.

Donor endpoints:

1. matched reverse mean effect is at least `0.10`, with bootstrap CI above zero;
2. shuffled-same-label mean is at least `0.10`, with bootstrap CI above zero, supporting a content-general selection code;
3. shuffled-same minus shuffled-opposite mean is at least `0.10`, with paired-bootstrap CI above zero, supporting semantic rather than arbitrary donor specificity.

## Statistics

- Unit of analysis: video group, not head.
- 24 groups, 100,000 deterministic bootstrap resamples, seed `20260902`.
- Report both original answer directions separately as an audit.

## Guardrails

- Failure of shuffled-same retention favors an entity-specific rather than abstract code; it does not by itself invalidate matched causal mediation.
- Failure of opposite-label separation invalidates the semantic-selection interpretation.
- Generation-level behavioral repair remains separate; these controls operate on answer-logit mediation.
