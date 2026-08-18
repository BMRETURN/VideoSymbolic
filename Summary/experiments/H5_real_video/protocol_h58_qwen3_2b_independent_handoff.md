# H5.8 Protocol: Independent Qwen3-VL-2B Handoff Confirmation

## Status

Pre-registered after H5.7 discovered the Qwen3-VL-2B L9/L12/L15 chain and rejected the simple monotonic scale prediction, and before any Qwen3-VL-2B inference on the H5.1 videos, 2026-08-18.

## Question

Does Qwen3-VL-2B independently reproduce video-dominant L9, coherence-rich L12, and text-dominant L15, thereby supporting a nonlinear three-scale topology in which 2B and 8B transition at similar relative depth while 32B transitions substantially later?

## Fixed data and model axis

- Reuse exactly the 100 unique NarrativeTrack videos, QA prompts, and decoded 16-frame arrays frozen by H5.1.
- These videos are disjoint from the H5.7 discovery set and have never been evaluated with Qwen3-VL-2B.
- Model: local `Qwen3-VL-2B-Instruct`, 28 language decoder layers, greedy decoding, maximum 16 new tokens.
- For every video, use its original sampled frame array and exact temporal reverse. Verify QA identity, paths, prompts, answer spaces, and frame hashes against H5.1.

## Behavioral gate

Run original and reversed baselines on all 100 fixed videos. Mechanistic interpretation requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both binary and multiple-choice formats.
4. All input layouts, tensor shapes, QA identities, video paths, and sampled-frame hashes match H5.1.

If this gate fails, report the behavioral result and do not interpret intervention endpoints confirmatorily.

## Interventions

- Population: all and only Qwen3-VL-2B reversal-sensitive groups selected by the frozen baseline rule; correctness and patch outcomes are not selection criteria.
- Donor: original frame order. Recipient: exact reversed order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- At L9, L12, and L15, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- At L3, patch joint video-plus-downstream as the first complete-state reachability control after the three DeepStack additions.

## Confirmatory handoff endpoints

Use 100,000 paired-bootstrap resamples with seed `20261001`.

1. **Joint reachability:** L3/L9/L12/L15 joint original-answer agreement and parse rate are each at least 95%.
2. **L9 video dominance:** L9 video agreement minus text agreement is at least `0.15` and its 95% CI is above zero.
3. **L15 text dominance:** L15 text agreement minus video agreement is at least `0.15` and its 95% CI is above zero.
4. **Full sign switch:** `(L9 video - text) - (L15 video - text)` is at least `0.40` and its 95% CI is above zero.

All behavioral and integrity gates plus all four endpoints must pass to independently confirm the Qwen3-VL-2B handoff.

## Confirmatory L12 coherence endpoints

1. At least four groups have neither L12 partial reproduce the original answer while the L12 joint patch does; these groups span at least three semantic dimensions and both answer formats.
2. L12 joint agreement minus the per-group best partial agreement is at least `0.08`, with its paired-bootstrap 95% CI above zero.
3. L12 joint original-answer agreement and parse rate are each at least 95%.

All behavioral and integrity gates plus all three endpoints must pass to independently confirm the L12 coherence zone.

## Three-scale topology endpoint

This endpoint is eligible only if both 2B confirmatory claims pass.

- Frozen chains: 2B L9/L12/L15 over 28 layers, 8B L13/L16/L19 over 36 layers, and 32B L40/L44/L48 over 64 layers.
- **Low-scale plateau:** the absolute 2B-versus-8B relative-depth difference is at most `0.05` for video-dominant, coherence, and text-dominant stages.
- **32B deferral:** the 32B relative depth exceeds the deeper of the 2B and 8B stages by at least `0.15` for all three stages.
- If both structural criteria pass, report a confirmed nonlinear three-scale topology under these models and tasks. Do not call it a universal parameter scaling law.

## Secondary analyses

- L12 video-minus-text dominance and whether it lies in `[-0.20,+0.20]`.
- Accuracy, temporal-reversal accuracy change, and answer instability relative to 8B and 32B on the same H5.1 videos.
- Sensitive-group overlap, answer agreement, and paired correctness transitions across the three model scales.
- Endpoint profiles by answer format and semantic dimension, explicitly labeled low-powered.

## Guardrails

- H5.7 remains discovery-only; H5.8 uses no H5.7 video and does not pool the two samples for inference.
- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- Joint patches are reachability and coherence controls, not localized-memory evidence.
- A failed endpoint remains a failure; thresholds, layers, population, and bootstrap specification will not be changed after inference.
- Three checkpoints from one model family do not establish universality across architectures, training recipes, tasks, or parameter scales.
