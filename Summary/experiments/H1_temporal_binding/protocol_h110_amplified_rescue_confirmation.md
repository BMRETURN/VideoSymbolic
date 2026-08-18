# H1.10 Protocol: Held-Out Amplified Rescue Confirmation

## Status

Pre-registered before generating the new videos or implementing the H1.10 condition profile on 2026-08-18.

## Question

Does the exploratory `alpha=4` persistent-state transplant from H1.9 replicate on independent videos, and is it specific to L19H23 and a semantically appropriate donor at the same intervention strength?

## Data and model

- Model: Qwen2.5-VL-7B-Instruct.
- Independent generator seed: `20260904`; H1.7/H1.9 used `20260901`.
- 48 paired transient/persistent groups with the unchanged neutral prompt and temporal-binding-v2 generator.
- Attribute answer generation is the primary task. Spatial behavior is retained only as a dataset audit.
- 4 fps, greedy decoding, maximum 8 new tokens, six-color parser.

Both marker arms must finish before intervention analysis. Report the paired persistent-minus-transient attribute effect to verify that the new set retains the behavioral phenomenon.

## Frozen intervention conditions

Every generation hook modifies only the final prompt token during the initial prefill and must fire exactly once.

Confirmatory strength is fixed to `alpha=4`, where the transplanted state is `recipient + 4 * (donor - recipient)`.

- Candidate matched: L19H23 with its paired persistent donor.
- Candidate shuffled same selection: L19H23 with a non-self donor sharing `a1_selection`.
- Candidate shuffled opposite selection: L19H23 with a non-self donor having the opposite `a1_selection`.
- Bottom controls: L19H0, L19H12, L19H27 with their matched donor.
- Random controls: L19H15, L19H19, L19H8 with their matched donor.
- Calibration only: matched L19H23 at `alpha=1`.

Donor assignment remains deterministic and prefers a different target color. No `alpha=2` condition is run.

## Outcomes

- repair: baseline transient answer is incorrect and patched answer is correct;
- regression: baseline answer is correct and patched answer is incorrect;
- correctness change per group in `{-1, 0, 1}`;
- answer-transition and color-distribution audits.

## Confirmatory endpoints

1. **Amplified rescue replication:** candidate matched `alpha=4` has net gain of at least `0.10`, at most 2 regressions, and one-sided exact paired sign-test `p < 0.05`.
2. **Same-strength head specificity:** candidate correctness change minus the per-group mean of all six `alpha=4` control heads is at least `0.05`, with paired-bootstrap 95% CI above zero.
3. **Same-strength semantic specificity:** matched candidate correctness change minus opposite-selection donor change is at least `0.05`, with paired-bootstrap 95% CI above zero.

All three must pass for a generation-level L19H23 sufficiency claim.

## Secondary endpoints

- Same-selection shuffled donor net gain and retention relative to the matched effect.
- Alpha=1 candidate effect on the new set, reported only as calibration.
- Comparison of repaired color pairs with H1.9.

## Guardrails

- H1.9 is discovery for alpha=4; it is never pooled into confirmatory p-values.
- Any same-strength control matching the candidate weakens single-head specificity even if the candidate repairs behavior.
- Failed parses count as incorrect.
- Color collapse or regressions invalidate a semantic-repair interpretation.
- Failure distinguishes distributed/redundant behavioral access from the already confirmed selection-prompt logit circuit; it does not nullify H1.7-H1.8.
