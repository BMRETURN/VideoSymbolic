# H1.13 Protocol: Distributed Layer-Level Necessity

## Status

Pre-registered before implementing or running set/layer reverse transplants on 2026-08-18.

## Question

Did H1.12 fail because natural pointer information is redundant across more L19 heads, or because the final prompt token/L19 locus is not naturally necessary for attribute generation?

## Data and direction

- Qwen2.5-VL-7B-Instruct on the 48 H1.10 pairs.
- Persistent videos are recipients; matched transient videos are donors.
- Direct `alpha=1` replacement at the final attribute-prompt token only.
- Persistent baseline is 45/48 correct.

## Frozen conditions

- `l19_pair`: L19H15 and L19H23; engineering replication of H1.12.
- `l19_scanned8`: H0, H4, H8, H12, H15, H19, H23, H27, the full H1.7 L19 grid.
- `l19_random8`: H6, H9, H10, H11, H16, H20, H29, H30, sampled from unscanned L19 heads with seed `20260908`.
- `l19_full32`: every L19 head.
- `l18_full32`: every L18 head, neighboring-layer control.
- `l20_full32`: every L20 head, neighboring-layer control.

The random set was frozen before any H1.13 output. All conditions patch every listed head simultaneously in a single prefill forward pass.

## Outcomes

- damage, repair, and net harm as defined in H1.12;
- exact paired sign tests and paired bootstrap contrasts;
- answer-transition and parse-rate audits.

## Confirmatory endpoints

1. **Full L19 necessity:** at least 8 damages, at most 1 repair, net harm at least `0.15`, and one-sided exact `p < 0.01`.
2. **Distributed-over-pair:** L19 full32 minus H15/H23 pair harm has paired-bootstrap 95% CI above zero.
3. **Layer specificity:** L19 full32 minus the per-group mean of L18/L20 full32 harm has paired-bootstrap 95% CI above zero.
4. **Discovery-set specificity:** scanned8 minus random8 harm has paired-bootstrap 95% CI above zero.

## Interpretation

- Full L19 necessity plus distributed-over-pair supports within-layer redundant natural coding.
- Lack of layer specificity favors a broader depth-localized state rather than L19 exclusivity.
- If full L19 also causes zero or negligible damage, reject the final-token L19 natural-necessity locus; subsequent experiments must patch earlier prompt/video-token positions or attention paths rather than amplify more strongly.

## Guardrails

- No amplified alpha is permitted.
- Whole-layer damage must preserve parse rate and multiple answer classes to exclude generic corruption.
- Neighbor layers use the same number of heads and identical replacement direction.
- H1.13 cannot establish real-video external validity.
