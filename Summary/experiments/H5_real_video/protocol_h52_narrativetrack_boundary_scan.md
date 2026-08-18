# H5.2 Protocol: NarrativeTrack Natural-Video Handoff Boundary Scan

## Status

Pre-registered after H5.1 rejected direct transfer of the controlled L48-to-L52 boundary and before any H5.2 model inference, 2026-08-18.

## Question

At which earlier decoder-layer interval does Qwen3-VL-32B shift from original-order information being causally recoverable through video-token residuals to being recoverable through post-video text residuals on natural videos?

## Population and role

- Reuse exactly the 27 H5.1 reversal-sensitive NarrativeTrack groups, defined before H5.2 as groups whose parsed original-order and reversed-order answers differ.
- Reuse H5.1 prompts, answer spaces, original/reversed baseline answers, 16-frame uniform sampling, and exact reverse-order perturbation.
- This is a **discovery-only boundary-selection experiment**. The selected interval cannot confirm a real-video handoff claim on these reused groups.
- A later H5.3 experiment must use new unique videos excluded from H5.1 to test the selected interval confirmatorily.

## Model and interventions

- Model: `Qwen3-VL-32B-Instruct`, greedy decoding, maximum 16 new tokens.
- Donor: original frame order. Recipient: exact reversed frame order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- Frozen scanned layers: `L0, L4, L8, L12, L16, L24, L32, L40, L44`.
- At every scanned layer, patch either all video-token positions or all post-video text positions.
- At `L0` and `L44`, additionally patch the joint region from the first video token through the final prompt token as an engineering reachability control.
- Merge H5.1 `L48` video-only and post-video-text outcomes as a pre-existing late-layer anchor; do not rerun L48.

## Integrity gates

1. All 27 frozen groups complete every H5.2 condition with zero probe failures and exactly one hook application.
2. Every group preserves its H5.1 QA ID, video path, prompt, answer space, original answer, and reversed answer.
3. Original and reversed inputs have identical input IDs, attention masks, video grids, and tensor shapes.
4. Both endpoint joint controls have at least 95% original-answer agreement and at least 95% parse rate.

Failure of a gate makes the boundary scan technically inconclusive. No group replacement or threshold relaxation is permitted.

## Frozen discovery estimand

For each layer `l`, define

`D_l = P(original-answer agreement | video patch at l) - P(original-answer agreement | text patch at l)`.

Report video agreement, text agreement, `D_l`, and paired-bootstrap 95% confidence intervals using 100,000 resamples with seed `20260922`. Also report each adjacent decline `D_left - D_right` over the ordered layers including the existing L48 anchor.

## Frozen boundary-selection rule

1. A **strong candidate interval** is an adjacent pair whose left endpoint has `D >= +0.20` and whose right endpoint has `D <= -0.20`.
2. If multiple strong intervals exist, select the interval with the largest paired mean decline `D_left - D_right`; break exact ties in favor of the shallower interval.
3. If no strong interval exists, select the adjacent pair with the largest paired mean decline as a **weak candidate**; break ties in favor of the shallower interval.
4. Confidence intervals and monotonicity are descriptive and do not alter this selection rule.

## Exploratory analyses

- Monotonicity of video agreement, text agreement, and dominance across depth.
- Boundary curves by question format, semantic dimension, and original-answer correctness, explicitly labeled low-powered.
- Layers where neither partial patch restores the original answer but an available joint control does, as a bridge to the independent coherence hypothesis.
- Invalid/off-answer-space generations and per-group transition trajectories.

## Guardrails

- Original-answer agreement is a causal restoration diagnostic, not task accuracy.
- Joint replacement is a reachability control, not evidence that the entire joint region is necessary.
- H5.2 selects a boundary for H5.3; it does not provide independent confirmation or population-level generality.
- The L48 anchor is reused exactly from H5.1 and is not counted as a new run.
