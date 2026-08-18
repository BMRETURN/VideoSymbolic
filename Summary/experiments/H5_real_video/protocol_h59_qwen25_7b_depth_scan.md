# H5.9 Protocol: Qwen2.5-VL-7B Cross-Generation Handoff Scan

## Status

Pre-registered after H5.8 confirmed the nonlinear Qwen3-VL three-scale topology, and before any Qwen2.5-VL-7B inference on NarrativeTrack, 2026-08-18.

## Question

Are a causally reachable video-to-text answer-state handoff and transition-zone coherence also present in Qwen2.5-VL-7B, or are the H5.3-H5.8 findings specific to Qwen3-VL's architecture and training generation?

## Role and fixed data

- Discovery-only experiment on exactly the 100 unique NarrativeTrack videos and QA prompts frozen by H5.3.
- These videos have never been evaluated with Qwen2.5-VL-7B. H5.1 remains reserved for independent H5.10 confirmation of any H5.9 selection.
- Model: local `Qwen2.5-VL-7B-Instruct`, 28 language decoder layers, greedy decoding, maximum 16 new tokens.
- Use the same decoded 16-frame original arrays and exact temporal reversals as H5.3; verify QA identity, paths, prompts, answer spaces, and frame hashes against H5.3.

## Behavioral gate

Run original and reversed baselines on all 100 fixed videos. Mechanistic selection requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both binary and multiple-choice formats.
4. All input layouts, tensor shapes, QA identities, paths, and sampled-frame hashes match H5.3.

If this gate fails, report the behavioral result and mark all mechanistic selections non-actionable.

## Frozen scan

- Population: all and only Qwen2.5-VL-7B reversal-sensitive groups selected by the baseline rule; correctness and patch outcomes are not selection criteria.
- Donor: original order. Recipient: exact reversed order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- Scan language-layer inputs `L0, L3, L6, L9, L12, L15, L18, L21, L24, L27`.
- At every layer, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- Qwen2.5-VL injects visual embeddings before the decoder rather than adding Qwen3-style DeepStack states after early language layers, so L0 is an architecture-valid complete-state surface.

## Integrity gates

1. Every sensitive group completes all 30 conditions with zero failures, exactly one hook application, and a parsed output.
2. Original/reversed layouts and tensor shapes align for every group.
3. Joint original-answer agreement and parse rate are at least 95% at every scanned layer.
4. The fixed stimulus and behavioral gates above pass.

Failure makes the scan technically inconclusive; groups, layers, and thresholds are not replaced.

## Boundary estimand and selection

For each layer `l`, define `D_l = video agreement - text agreement`. Use 100,000 paired-bootstrap resamples with seed `20261002`.

1. A strong adjacent boundary has left `D >= +0.20` and right `D <= -0.20`.
2. Among strong boundaries, select the largest paired decline `D_left-D_right`; break ties toward the shallower pair.
3. If no strong boundary exists, select the largest adjacent decline as weak, with the same tie break.
4. Report every dominance estimate and interval, all adjacent declines, and monotonicity.

The selected interval is discovery-only even if strong.

## Coherence-zone selection

- At each layer, compute joint agreement minus the per-group best partial agreement and count groups where neither partial restores the original answer but joint does.
- A coherence candidate requires at least four such incompatible groups spanning at least three semantic dimensions and both answer formats.
- Among eligible layers, select the largest mean joint-minus-best-partial gain; break ties toward the shallower layer.
- If no layer is eligible, report coherence as unresolved rather than lowering the gate.

## Cross-generation audit

- Report the deepest scanned video-dominant layer, shallowest scanned text-dominant layer, and selected coherence layer as fractions of 28.
- Compare them descriptively with the independently confirmed Qwen3-VL chains: 2B L9/L12/L15, 8B L13/L16/L19, and 32B L40/L44/L48.
- Presence of both a sign-switch interval and eligible coherence zone supports a cross-generation mechanism candidate; absence under passed integrity gates supports Qwen3-specificity under this protocol.
- H5.9 remains discovery-only. Any cross-generation claim requires a frozen H5.10 test on H5.1.

## Secondary analyses

- Accuracy, reversal accuracy change, answer instability, answer agreement, and sensitive-group overlap relative to Qwen3-VL-2B/8B/32B on the same H5.3 videos.
- Condition profiles by semantic dimension and answer format, explicitly labeled low-powered.

## Guardrails

- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- Joint patches are reachability and coherence controls, not localized-memory evidence.
- The layer grid is coarse; selected intervals describe a transition range rather than an exact circuit layer.
- Qwen2.5-VL-7B differs from Qwen3-VL in architecture, training, tokenizer/processor, and parameter count. This experiment tests cross-generation existence, not a controlled attribution to any one difference.
- H5.9 results will not be pooled with H5.10 as independent evidence.
