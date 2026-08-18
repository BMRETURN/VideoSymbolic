# H1.9 Protocol: Generation-Level Persistent-Pointer Rescue

## Status

Pre-registered before implementing or executing the generation intervention on 2026-08-18.

## Question

Is the persistent-marker state carried by L19H23 sufficient to repair attribute-binding answers on matched transient-marker videos during greedy generation?

## Data and model

- Model: Qwen2.5-VL-7B-Instruct.
- Recipients: all 24 H1.7 transient-marker clean videos, seed `20260901`.
- Donors: the paired H1.7 persistent-marker clean videos generated from the same latent trajectories.
- Prompt: the unchanged neutral `prompt_feature` asking for the target color.
- Sampling: 4 fps; deterministic greedy generation; maximum 8 new tokens.
- Answer space: red, blue, green, purple, orange, yellow.

## Intervention

Capture the input to `self_attn.o_proj` at the final prompt token under the attribute prompt. For a head, replace the transient recipient state with the persistent donor state. The hook is applied once, during the initial prefill forward pass, and is disabled for every autoregressive decoding step. This prevents repeated generation-token steering.

The confirmatory intervention is direct replacement (`alpha=1`) at L19H23 with the matched persistent donor. Here `alpha` parameterizes `recipient + alpha * (donor - recipient)`.

## Fixed controls

Head controls remain frozen from H1.8:

- Candidate: L19H23.
- Bottom: L19H0, L19H12, L19H27.
- Random: L19H15, L19H19, L19H8.

Each control head receives its own matched persistent donor at `alpha=1`.

Donor controls for L19H23:

- `matched`: the same group's persistent video.
- `shuffled_same_selection`: another persistent group with the same `a1_selection` and a different target color where possible.
- `shuffled_opposite_selection`: another persistent group with the opposite `a1_selection` and a different target color where possible.

Assignments are deterministic, never self-donors, and are saved in the output.

## Outcomes

For every condition:

- `repair`: transient baseline is wrong and patched generation is correct;
- `regression`: transient baseline is correct and patched generation is wrong;
- `net_gain = (repairs - regressions) / 24`;
- patched accuracy and parsed-answer rate.

The persistent no-patch arm is retained as an oracle ceiling and engineering check, not as an intervention endpoint.

## Confirmatory endpoints

All refer to `alpha=1`.

1. **Behavioral rescue:** matched L19H23 produces at least 5 repairs, no more than 1 regression, and a one-sided exact paired sign-test p-value below 0.05 for repair over regression. The two-sided value is also reported.
2. **Head specificity:** the candidate's per-group correctness change minus the mean change of the six fixed control heads has a 95% paired-bootstrap CI above zero.
3. **Semantic donor specificity:** matched-donor correctness change minus opposite-selection-donor change has a 95% paired-bootstrap CI above zero.

Shuffled-same-selection transfer is a secondary mechanistic endpoint: positive net gain would support an abstract selection code, while failure would favor content-matched sufficiency.

## Pre-Specified Exploratory Analysis

- Run matched L19H23 at `alpha=2` and `alpha=4` to measure a dose response.
- These amplified interventions cannot satisfy the confirmatory rescue endpoint and must be labeled exploratory.
- Report every answer transition to expose collapse toward a single color.

## Guardrails

- Baseline errors and regressions are both counted; target hits alone are invalid.
- Failed parses count as incorrect.
- No head, alpha, donor, sample, or prompt may be selected after observing H1.9 results.
- A null result limits single-token single-head sufficiency; it does not erase H1.7-H1.8 logit-level causal specificity.
- Any apparent rescue dominated by one predicted color is treated as output-bias steering, not identity-binding repair.
