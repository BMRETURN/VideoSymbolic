# H5.10 Protocol: Independent Qwen2.5-VL-7B Handoff Confirmation

## Status

Pre-registered after H5.9 discovered the Qwen2.5-VL-7B L12/L15/L18 chain, and before any Qwen2.5-VL-7B inference on the H5.1 videos, 2026-08-18.

## Question

Does Qwen2.5-VL-7B independently reproduce video-dominant L12, coherence-rich L15, and text-dominant L18, confirming that mechanism form transfers across Qwen generations while relative-depth topology differs from similarly sized Qwen3-VL-8B?

## Fixed data and model axis

- Reuse exactly the 100 unique NarrativeTrack videos, QA prompts, and decoded 16-frame arrays frozen by H5.1.
- These videos are disjoint from H5.9 discovery and have never been evaluated with Qwen2.5-VL-7B.
- Model: local `Qwen2.5-VL-7B-Instruct`, 28 language decoder layers, greedy decoding, maximum 16 new tokens.
- For every video, use its original sampled frame array and exact temporal reverse. Verify QA identity, paths, prompts, answer spaces, and frame hashes against H5.1.

## Behavioral gate

Run original and reversed baselines on all 100 fixed videos. Mechanistic interpretation requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both binary and multiple-choice formats.
4. All input layouts, tensor shapes, QA identities, video paths, and sampled-frame hashes match H5.1.

If this gate fails, report the behavioral result and do not interpret intervention endpoints confirmatorily.

## Interventions

- Population: all and only Qwen2.5-VL-7B reversal-sensitive groups selected by the frozen baseline rule; correctness and patch outcomes are not selection criteria.
- Donor: original frame order. Recipient: exact reversed order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- At L12, L15, and L18, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- At L0, patch joint video-plus-downstream as the complete-state reachability control; Qwen2.5-VL has no post-layer DeepStack additions.

## Confirmatory handoff endpoints

Use 100,000 paired-bootstrap resamples with seed `20261003`.

1. **Joint reachability:** L0/L12/L15/L18 joint original-answer agreement and parse rate are each at least 95%.
2. **L12 video dominance:** L12 video agreement minus text agreement is at least `0.15` and its 95% CI is above zero.
3. **L18 text dominance:** L18 text agreement minus video agreement is at least `0.15` and its 95% CI is above zero.
4. **Full sign switch:** `(L12 video - text) - (L18 video - text)` is at least `0.40` and its 95% CI is above zero.

All behavioral and integrity gates plus all four endpoints must pass to independently confirm the Qwen2.5-VL-7B handoff.

## Confirmatory L15 coherence endpoints

1. At least four groups have neither L15 partial reproduce the original answer while the L15 joint patch does; these groups span at least three semantic dimensions and both answer formats.
2. L15 joint agreement minus the per-group best partial agreement is at least `0.08`, with its paired-bootstrap 95% CI above zero.
3. L15 joint original-answer agreement and parse rate are each at least 95%.

All behavioral and integrity gates plus all three endpoints must pass to independently confirm the L15 coherence zone.

## Cross-generation endpoints

These endpoints are eligible only if both Qwen2.5 confirmatory claims pass.

- **Mechanism-form invariance:** the independently confirmed Qwen2.5 sequence contains video dominance, an eligible neither-partial-but-joint coherence zone, and later text dominance, matching the ordered causal form confirmed in Qwen3-VL.
- **Topology non-invariance:** compare Qwen2.5 L12/L15/L18 over 28 layers with Qwen3-8B L13/L16/L19 over 36 layers. The absolute relative-depth difference must be at least `0.05` for video-dominant, coherence, and text-dominant stages.
- Both must pass to claim cross-generation form invariance with topology non-invariance. This does not attribute the shift to a specific architectural or training change.

## Secondary analyses

- L15 video-minus-text dominance and whether it lies in `[-0.20,+0.20]`.
- Accuracy, temporal-reversal accuracy change, and answer instability relative to Qwen3-VL-2B/8B/32B on the same H5.1 videos.
- Sensitive-group overlap and answer agreement across models.
- Endpoint profiles by answer format and semantic dimension, explicitly labeled low-powered.

## Guardrails

- H5.9 remains discovery-only; H5.10 uses no H5.9 video and does not pool discovery and confirmation samples.
- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- Joint patches are reachability and coherence controls, not localized-memory evidence.
- A failed endpoint remains a failure; thresholds, layers, population, and bootstrap specification will not change after inference.
- Cross-generation differences conflate architecture, tokenizer/processor, training data, and post-training; no single-factor causal attribution is permitted.
