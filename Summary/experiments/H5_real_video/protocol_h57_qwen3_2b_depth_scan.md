# H5.7 Protocol: Qwen3-VL-2B Full-Depth Handoff Scan

## Status

Pre-registered after H5.6 independently confirmed the Qwen3-VL-8B L13/L16/L19 chain, and before any Qwen3-VL-2B inference on NarrativeTrack, 2026-08-18.

## Question

Does Qwen3-VL-2B exhibit a causally reachable video-to-text answer-state handoff and transition-zone coherence, and is its discovered timing compatible with the hypothesis that larger Qwen3-VL models defer cross-modal integration to greater absolute and relative depth?

## Role and fixed data

- Discovery-only experiment on exactly the 100 unique NarrativeTrack videos and QA prompts frozen by H5.3.
- These videos have never been evaluated with Qwen3-VL-2B. H5.1 remains untouched by 2B and is reserved for independent confirmation of any H5.7 selection.
- Model: local `Qwen3-VL-2B-Instruct`, 28 language decoder layers, greedy decoding, maximum 16 new tokens.
- Use the same decoded 16-frame original arrays and exact temporal reversals as H5.3; verify QA identity, paths, prompts, answer spaces, and frame hashes against H5.3.

## Behavioral gate

Run original and reversed baselines on all 100 fixed videos. Mechanistic selection requires:

1. At least 95/100 original and reversed outputs complete and parse.
2. At least 15 groups are reversal-sensitive (`original_parsed != reversed_parsed`).
3. Reversal-sensitive groups span at least four semantic dimensions and both binary and multiple-choice formats.
4. All input layouts, tensor shapes, QA identities, paths, and sampled-frame hashes match H5.3.

If this gate fails, report the 2B behavioral result and mark all mechanistic selections non-actionable.

## Frozen scan

- Population: all and only 2B reversal-sensitive groups selected by the baseline rule; correctness and patch outcomes are not selection criteria.
- Donor: original order. Recipient: exact reversed order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- Scan language-layer inputs `L3, L6, L9, L12, L15, L18, L21, L24, L27`.
- At every layer, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- L3 is the first complete-state surface after all three Qwen3-VL DeepStack additions; no pre-L3 intervention is treated as a reachability control.

## Integrity gates

1. Every sensitive group completes all 27 conditions with zero failures, exactly one hook application, and a parsed output.
2. Original/reversed layouts and tensor shapes align for every group.
3. Joint original-answer agreement and parse rate are at least 95% at every scanned layer.
4. The fixed stimulus and behavioral gates above pass.

Failure makes the depth scan technically inconclusive; groups, layers, and thresholds are not replaced.

## Boundary estimand and selection

For each layer `l`, define `D_l = video agreement - text agreement`. Use 100,000 paired-bootstrap resamples with seed `20260930`.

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

## Scale-direction audit

- Report the deepest scanned video-dominant layer (`D >= +0.20`), shallowest scanned text-dominant layer (`D <= -0.20`), and selected coherence layer as fractions of 28.
- Compare them descriptively with the confirmed 8B L13/L16/L19 and 32B L40/L44/L48 chains.
- The simple monotonic hypothesis predicts that the 2B coherence and first text-dominant fractions are no deeper than the corresponding 8B fractions (`16/36` and `19/36`).
- H5.7 can falsify that directional prediction but cannot confirm a three-scale law because its layer selection is exploratory. Confirmation requires a frozen H5.8 test on the H5.1 videos.

## Secondary analyses

- Accuracy, reversal accuracy change, answer instability, and answer agreement relative to 8B and 32B on the same H5.3 videos.
- Sensitive-group overlap and paired correctness transitions across the three scales.
- Condition profiles by semantic dimension and answer format, explicitly labeled low-powered.

## Guardrails

- Original-answer agreement is an intervention diagnostic, not benchmark accuracy.
- Joint patches are reachability and coherence controls, not localized-memory evidence.
- The layer grid is coarse; selected intervals describe an ownership transition range, not a single exact circuit layer.
- A small model may fail the behavioral or joint-reachability gate. Such a result is evidence about mechanistic accessibility under this protocol, not proof that no temporal representation exists.
- H5.7 results will not be pooled with H5.8 as independent evidence.
