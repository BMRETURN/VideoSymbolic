# H5.4 Protocol: Qwen3-VL-8B Relative-Depth Handoff Transfer

## Status

Pre-registered after H5.3 independently confirmed the Qwen3-VL-32B natural-video handoff and L44 coherence, and before any Qwen3-VL-8B inference on the H5.3 sample, 2026-08-18.

## Question

Do architecture-aware video-to-text causal handoff and transition-zone coherence transfer from Qwen3-VL-32B to Qwen3-VL-8B when decoder layers are aligned by relative depth?

## Fixed data and model axis

- Reuse exactly the 100 unique NarrativeTrack videos and QA prompts frozen by H5.3.
- This is a cross-model replication on a fixed stimulus set, not a second data-independent replication.
- Model: local `Qwen3-VL-8B-Instruct`, 36 language decoder layers, greedy decoding, maximum 16 new tokens.
- Use the same decoded 16-frame original arrays and exact reversed arrays as H5.3; verify hashes against the H5.3 selection run.

## Relative-depth mapping

- 32B L40 (`40/64=0.625`) maps to 8B L22 (`22/36=0.611`): early video-dominant candidate.
- 32B L44 (`44/64=0.6875`) maps to 8B L25 (`25/36=0.694`): transition/coherence candidate.
- 32B L48 (`48/64=0.75`) maps exactly to 8B L27 (`27/36=0.75`): late text-dominant candidate.
- Qwen3-VL-8B has the same three DeepStack visual additions after language layers 0, 1, and 2; use L3 joint replacement as the architecture-valid early reachability control.

## Behavioral gate

Run original/reversed baselines on all 100 fixed videos. Mechanistic intervention requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both answer formats.
4. All input layouts, tensor shapes, QA identities, video paths, and sampled-frame hashes match the fixed H5.3 stimuli.

If this gate fails, report the 8B behavioral result and do not interpret residual outcomes confirmatorily.

## Interventions

- Population: the pre-defined 8B reversal-sensitive groups only; filtering never uses correctness or patch success.
- Donor: original frame order. Recipient: reversed frame order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- At L22, L25, and L27, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- At L3, patch joint video-plus-downstream as a reachability control.

## Confirmatory handoff endpoints

Use 100,000 paired-bootstrap resamples with seed `20260927`.

1. **Joint reachability:** L3/L22/L25/L27 joint agreement and parse rate are each at least 95%.
2. **L22 video dominance:** L22 video agreement minus text agreement is at least `0.15` and its 95% CI is above zero.
3. **L27 text dominance:** L27 text agreement minus video agreement is at least `0.15` and its CI is above zero.
4. **Relative-depth switch:** `(L22 video - text) - (L27 video - text)` is at least `0.40` and its CI is above zero.

All behavioral/integrity gates and all four endpoints must pass to claim cross-scale transfer of the natural-video handoff.

## Confirmatory L25 coherence endpoints

1. At least four groups have neither L25 partial reproduce the original answer while the L25 joint patch does; these span at least three dimensions and both formats.
2. L25 joint agreement minus per-group best partial agreement is at least `0.08`, with its paired-bootstrap CI above zero.
3. L25 joint agreement and parse rate are each at least 95%.

All behavioral/integrity gates and all three endpoints must pass to claim cross-scale transition-zone coherence.

## Secondary and exploratory analyses

- L25 video-minus-text dominance and whether it lies in `[-0.20,+0.20]`; this is secondary because H5.3 rejected an exact hybrid state at L44.
- 8B versus 32B answer instability, accuracy, sensitive-group overlap, and paired correctness transitions on the same 100 videos.
- Relative-depth condition curves by format and dimension, labeled low-powered.
- If direct transfer fails despite adequate behavioral activation, a later discovery scan may locate the 8B boundary; H5.4 thresholds and layers will not be changed.

## Guardrails

- Reusing H5.3 videos supports a paired model comparison but not an additional dataset replication.
- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- L3 and joint patches are reachability controls, not localized-memory claims.
- A failed direct relative-depth transfer is informative about scale-dependent topology and must not be repaired by post-result layer substitution within H5.4.
