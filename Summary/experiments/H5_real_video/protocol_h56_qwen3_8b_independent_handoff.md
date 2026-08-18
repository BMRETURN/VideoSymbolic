# H5.6 Protocol: Independent Qwen3-VL-8B Early Handoff Confirmation

## Status

Pre-registered after H5.5 discovered an early Qwen3-VL-8B handoff and L16 coherence zone on the H5.3 stimulus set, and before any Qwen3-VL-8B inference on the H5.1 stimulus set, 2026-08-18.

## Question

Does Qwen3-VL-8B independently reproduce the H5.5 video-dominant L13, coherence-rich L16, and text-dominant L19 mechanism on natural videos that were not used to discover those layers?

## Fixed data and model axis

- Reuse exactly the 100 unique NarrativeTrack videos, QA prompts, and decoded 16-frame arrays frozen by H5.1.
- These videos are disjoint from the 100 videos used by H5.3-H5.5 and have never been evaluated with Qwen3-VL-8B.
- Model: local `Qwen3-VL-8B-Instruct`, 36 language decoder layers, greedy decoding, maximum 16 new tokens.
- For every video, use its original sampled frame array and exact temporal reverse. Verify QA identity, paths, prompts, answer spaces, and frame hashes against H5.1.

## Behavioral gate

Run original and reversed baselines on all 100 fixed videos. Mechanistic interpretation requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both binary and multiple-choice formats.
4. All input layouts, tensor shapes, QA identities, video paths, and sampled-frame hashes match H5.1.

If this gate fails, report the behavioral result and do not interpret the intervention endpoints confirmatorily.

## Interventions

- Population: all and only Qwen3-VL-8B reversal-sensitive groups selected by the frozen baseline rule; correctness and patch outcomes are not selection criteria.
- Donor: original frame order. Recipient: exact reversed order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- At L13, L16, and L19, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- At L3, patch joint video-plus-downstream as the first complete-state reachability control after the three DeepStack visual additions.

## Confirmatory handoff endpoints

Use 100,000 paired-bootstrap resamples with seed `20260929`.

1. **Joint reachability:** L3/L13/L16/L19 joint original-answer agreement and parse rate are each at least 95%.
2. **L13 video dominance:** L13 video agreement minus text agreement is at least `0.15` and its 95% CI is above zero.
3. **L19 text dominance:** L19 text agreement minus video agreement is at least `0.15` and its 95% CI is above zero.
4. **Early-depth switch:** `(L13 video - text) - (L19 video - text)` is at least `0.40` and its 95% CI is above zero.

All behavioral and integrity gates plus all four endpoints must pass to independently confirm the Qwen3-VL-8B early handoff.

## Confirmatory L16 coherence endpoints

1. At least four groups have neither L16 partial reproduce the original answer while the L16 joint patch does; these groups span at least three semantic dimensions and both answer formats.
2. L16 joint agreement minus the per-group best partial agreement is at least `0.08`, with its paired-bootstrap 95% CI above zero.
3. L16 joint original-answer agreement and parse rate are each at least 95%.

All behavioral and integrity gates plus all three endpoints must pass to independently confirm the L16 coherence zone.

## Scale-topology synthesis

Only if both H5.6 confirmatory claims pass, compare the independently confirmed 8B chain L13/L16/L19 (`36%/44%/53%` of 36 layers) with the independently confirmed 32B chain L40/L44/L48 (`63%/69%/75%` of 64 layers). This supports a scale-dependent transition-timing result, not layerwise circuit homology.

## Secondary analyses

- L16 video-minus-text dominance and whether it lies in `[-0.20,+0.20]`.
- Accuracy, temporal-reversal accuracy change, and answer instability relative to the H5.1 Qwen3-VL-32B baseline on the same videos.
- Sensitive-group overlap, answer agreement, and paired correctness transitions between 8B and 32B.
- Endpoint profiles by answer format and semantic dimension, explicitly labeled low-powered.

## Guardrails

- H5.5 remains discovery-only; H5.6 uses no H5.5 video and does not pool discovery and confirmation samples for inference.
- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- Joint patches are reachability and coherence controls, not localized-memory evidence.
- A failed endpoint remains a failure; thresholds, layers, population, and bootstrap specification will not be changed after inference.
- The 8B-versus-32B comparison is between two independently confirmed layer chains on two fixed video sets, but it contains only two model scales and therefore establishes a scale-associated topology difference rather than a universal scaling law.
