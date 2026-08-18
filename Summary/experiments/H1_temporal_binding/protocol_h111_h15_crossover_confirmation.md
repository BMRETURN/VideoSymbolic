# H1.11 Protocol: H15/H23 Functional Crossover Confirmation

## Status

Pre-registered before running any L19H15 `alpha=4` generation intervention on the H1.7 seed, 2026-08-18.

## Motivation

H1.10 selected L19H15 as the strongest generation-rescue control: 15 repairs versus 12 for L19H23. On the earlier H1.7 seed, H15 was evaluated only at `alpha=1` during H1.9; its `alpha=4` generation behavior and donor specificity remain unobserved. This permits a cross-seed confirmation without generating another dataset.

The established H1.7 selection-logit marker contrasts are descriptive context: H23=`0.17969`, H15=`0.08333`. H1.11 asks whether the weaker selection-logit head is nevertheless the stronger attribute-generation actuator.

## Data and model

- Qwen2.5-VL-7B-Instruct.
- 24 H1.7 transient/persistent group pairs, seed `20260901`.
- Unchanged neutral attribute prompt, six-color parser, 4 fps, greedy generation.
- H23 `alpha=4` comparison is the frozen H1.9 output; it is not rerun or selected anew.

## New intervention conditions

All new conditions patch L19H15 only, once at the final prefill token.

- `h15_matched_a4`: paired persistent donor, `alpha=4`.
- `h15_shuffled_same_a4`: non-self persistent donor with the same selection label, `alpha=4`.
- `h15_shuffled_opposite_a4`: non-self persistent donor with the opposite selection label, `alpha=4`.
- `h15_matched_a1`: paired persistent donor, `alpha=1`, calibration only.

Donor assignment is identical to H1.9/H1.10 and prefers a different target color for shuffled donors.

## Confirmatory endpoints

1. **H15 rescue replication:** at least 5 repairs, no more than 1 regression, net gain at least `0.15`, and one-sided exact paired sign-test `p < 0.05`.
2. **H15 over H23 generation:** H15-minus-H23 per-group correctness change is at least `0.05`, with paired-bootstrap 95% CI above zero.
3. **H15 semantic donor specificity:** matched-minus-opposite per-group correctness change is at least `0.10`, with paired-bootstrap 95% CI above zero.

## Interpretation

- All three endpoints support a functional crossover: H23 is stronger for selection logits, while H15 is stronger for attribute generation.
- Rescue plus semantic specificity without H15-over-H23 supports redundant L19 behavioral access, not specialization.
- Failure of rescue rejects H15 cross-seed stability and leaves H1.10 H15 superiority as a seed-specific discovery.

## Guardrails

- H15 was selected using H1.10 only; no H1.7 H15 `alpha=4` output may be inspected before completion.
- H1.9 H23 outputs are immutable and compared group-by-group.
- Failed parses count as incorrect; repairs and regressions are both reported.
- Same-selection transfer remains secondary because H1.10 showed that attribute repair may require content-matched states.
