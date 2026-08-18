# H1.15b Protocol Addendum: Qwen3-VL-32B Residual Handoff

## Status

Operational details frozen after the preregistered behavior gate and before any Qwen3-VL-32B residual intervention, 2026-08-18.

## Eligibility

Qwen3-VL-32B-Instruct passed all four H1.15 behavior gates. Qwen3-VL-2B-Instruct failed with complete parses and is excluded from residual intervention under the original gating rule.

## Intervention

- Persistent video as recipient and its group-matched transient video as donor.
- Direct `alpha=1` replacement of decoder-layer input residuals during prefill.
- Frozen Qwen3-VL-32B layers: L28, L44, and L63.
- Exactly three token regions per layer: all video tokens, all post-video text tokens, and the full sequence.
- H1.14's exploratory middle-layer temporal slices are excluded from H1.15.

## Split and decision rule

1. Run `binding_0000` through `binding_0023` as the screen.
2. The screen unlocks confirmation only if all three full-sequence conditions reproduce their transient references with at least 95% parse rate, early video harm exceeds early text harm, late text harm exceeds late video harm, and the resulting crossover has the same positive sign as H1.14.
3. If unlocked, run only `binding_0024` through `binding_0047` for confirmation.
4. Held-out endpoints reuse H1.14b without modification: early video-minus-text at least 0.15 with CI above zero; late text-minus-video at least 0.15 with CI above zero; crossover difference-in-differences at least 0.30 with CI above zero; valid full-sequence reachability.
5. Use 100,000 paired bootstrap resamples with seed `20260912` for the screen report and seed `20260913` for held-out confirmation.

## Guardrails

- Screen estimates cannot be pooled with held-out estimates.
- Full-sequence replacement is a reachability control, not a localized mechanism.
- A positive behavior gate plus an invalid reachability control is inconclusive, not a mechanism null.
- Layer indices and token regions cannot be changed after inspecting the screen.
