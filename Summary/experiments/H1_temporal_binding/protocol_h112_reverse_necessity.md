# H1.12 Protocol: Reverse-Transplant Generation Necessity

## Status

Pre-registered before implementing or executing any persistent-recipient reverse transplant on 2026-08-18.

## Question

Are the persistent-pointer states at L19H15 and L19H23 necessary for correct attribute generation, individually or jointly?

## Data and model

- Qwen2.5-VL-7B-Instruct.
- 48 H1.10 persistent videos as recipients; paired transient videos from the same latent trajectories as donors.
- Persistent no-patch attribute baseline is 45/48.
- Neutral attribute prompt, 4 fps, greedy decoding, six-color parser.

## Intervention

At the final attribute-prompt token, directly replace (`alpha=1`) a persistent recipient head state with the matched transient state. The hook fires once during prefill and never during autoregressive decoding.

Frozen conditions:

- `reverse_h15`: replace L19H15.
- `reverse_h23`: replace L19H23.
- `reverse_joint_h15_h23`: replace both heads in the same forward pass.
- Controls: replace L19H0, L19H12, L19H27, L19H19, or L19H8 individually.

H15 and H23 were fixed by H1.7-H1.11. Controls exclude H15 and H23 and were fixed before H1.12 outputs.

## Outcomes

- `damage`: persistent baseline is correct and patched generation is incorrect;
- `repair`: persistent baseline is incorrect and patched generation is correct;
- `net_harm = (damage - repair) / 48`;
- failed parses count as incorrect;
- report every answer transition and predicted-color distribution.

## Confirmatory endpoints

1. **H15 necessity:** at least 5 damages, at most 1 repair, and one-sided exact sign-test `p < 0.05` for damage over repair.
2. **H23 necessity:** the same criterion.
3. **Joint necessity:** net harm at least `0.15`, at least 8 damages, at most 1 repair, and one-sided exact `p < 0.01`.
4. **Joint head specificity:** joint per-group harm minus the mean harm of the five controls has paired-bootstrap 95% CI above zero.

## Redundancy and synergy audit

Compare joint harm with the stronger single head group-by-group.

- CI above zero: synergistic necessity.
- CI spanning zero: unresolved/additive overlap.
- CI upper bound at or below zero: redundant access, where the joint replacement is not more damaging than the stronger single replacement.

This audit is interpretive and does not alter the four confirmation endpoints.

## Guardrails

- Direct replacement only; amplified alpha cannot support a necessity claim.
- A control head producing equal damage weakens head-specific necessity even if the control-mean endpoint passes.
- Reverse damage must not be described as general model degradation unless outputs collapse or parsing fails.
- H1.12 tests generation-level necessity on synthetic videos, not real-video external validity.
