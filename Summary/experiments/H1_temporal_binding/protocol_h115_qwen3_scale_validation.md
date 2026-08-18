# H1.15 Protocol: Qwen3-VL Cross-Scale Validation

## Status

Pre-registered before evaluating Qwen3-VL-2B/32B on the H1.10 videos, 2026-08-18.

## Question

Is the confirmed video-to-text residual handoff specific to Qwen2.5-VL-7B, or does it emerge with scale in Qwen3-VL and explain unstable pointer use at 2B?

## Models and data

- Qwen3-VL-2B-Instruct, 28 text layers, 16 heads.
- Qwen3-VL-32B-Instruct, 64 text layers, 64 heads.
- Existing H1.10 seed `20260904`, all 48 paired transient/persistent groups.
- Same neutral prompts, 4 fps sampling, greedy generation, and strict color parser.
- No synthetic videos are regenerated.

## Phase A: paired behavior

For each model, report transient and persistent attribute/spatial accuracy, discordant counts, exact paired p-values, parse rates, and prediction distributions.

A model qualifies for residual handoff confirmation only if all behavior gates pass:

1. persistent attribute accuracy at least 70%;
2. persistent-minus-transient attribute gain at least 15 percentage points;
3. two-sided exact McNemar/sign-test `p < 0.05`;
4. attribute parse rate at least 95% in both arms.

Failure of the gate is a scale result, not an engineering failure, provided parse and runtime audits pass.

## Phase B: gated residual handoff

For every qualifying model, use persistent recipients and matched transient donors with direct `alpha=1` decoder-input residual replacement.

Relative-depth layer triplets are frozen before behavior results:

- Qwen3-VL-2B: L12, L19, L27.
- Qwen3-VL-32B: L28, L44, L63.

At each layer evaluate `video_all`, `post_video_text`, and `full_sequence`. Use the first 24 groups as a cross-model screen and reserve the second 24 for confirmation if the screen has valid full-sequence controls and a crossover with the same sign as Qwen2.5-VL-7B.

## Cross-model endpoints

1. **Behavioral scale interaction:** Qwen3-32B paired attribute gain exceeds Qwen3-2B gain; report paired bootstrap CI across groups.
2. **32B pointer-use gate:** Qwen3-32B passes all four behavior gates.
3. **2B limitation classification:** if 2B fails the gate with valid parses, classify whether failure is low persistent ceiling, small paired gain, or both.
4. **Residual generality:** for each qualifying model, separately confirm early video dominance, late text dominance, and their crossover on its held-out half using the H1.14b statistics scaled to the frozen layer triplet.

## Guardrails

- Qwen3 Thinking checkpoints are excluded from H1.15 because their unfinished reasoning/parser behavior is a separate H4 question.
- A 2B null cannot be called missing handoff unless full-sequence reachability is valid; otherwise it is only missing behavioral pointer use.
- Layer indices are fixed by relative depth, not selected from Qwen3 outputs.
- Qwen2.5 and Qwen3 samples are paired by identical group IDs; aggregate model accuracies alone are insufficient for scale interaction.
- 32B inference must use multi-GPU automatic device mapping; OOM or incomplete outputs invalidate rather than shrink the sample.
