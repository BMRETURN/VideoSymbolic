# H5.5 Protocol: Qwen3-VL-8B Early Boundary and Coherence Scan

## Status

Pre-registered after H5.4 rejected relative-depth transfer because Qwen3-VL-8B was already text-dominant at L22, and before any H5.5 inference, 2026-08-18.

## Role and population

- Discovery-only experiment on exactly the 23 H5.4 Qwen3-VL-8B reversal-sensitive groups.
- Reuse H5.4 original/reversed answers, prompts, answer spaces, frame arrays, and L22 intervention outcomes.
- H5.5 selects hypotheses for an independent H5.6 confirmation on the H5.1 video set; it cannot itself confirm a population boundary.

## Frozen scan

- Model: `Qwen3-VL-8B-Instruct`, greedy decoding, maximum 16 new tokens.
- Donor: original order; recipient: exact reversed order; decoder-layer input residual replacement with `alpha=1`.
- Scan post-DeepStack language-layer inputs `L4, L7, L10, L13, L16, L19`.
- At every scanned layer, patch video-only, post-video-text-only, and joint video-plus-downstream regions.
- Merge the existing H5.4 L22 video/text/joint outcomes as a late anchor without rerunning them.

## Integrity gates

1. All 23 groups complete all 18 new conditions with zero failures, exactly one hook application, and parsed outputs.
2. QA identity, paths, prompts, answer spaces, original/reversed answers, and frame hashes match H5.4.
3. Original/reversed layouts and tensor shapes align.
4. Joint original-answer agreement and parse rate are at least 95% at every scanned layer and the L22 anchor.

Failure makes the scan technically inconclusive; thresholds and groups are not replaced.

## Boundary estimand and selection

For each layer `l`, define `D_l = video agreement - text agreement`. Use 100,000 paired-bootstrap resamples with seed `20260928`.

1. A strong adjacent boundary has left `D >= +0.20` and right `D <= -0.20`.
2. Among strong boundaries, select the largest paired decline `D_left-D_right`; break ties toward the shallower pair.
3. If no strong boundary exists, select the largest adjacent decline as weak, with the same tie break.
4. Report all layer agreements, dominance intervals, adjacent declines, and monotonicity. Selection is discovery-only regardless of strength.

## Coherence-zone selection

- At each layer compute joint agreement minus per-group best partial agreement and count groups where neither partial restores the original answer but joint does.
- A coherence candidate must contain at least four such incompatible groups spanning at least three dimensions and both formats.
- Among eligible layers, select the largest mean joint-minus-best-partial gain; break ties toward the shallower layer.
- If no layer is eligible, report coherence as unresolved rather than lowering the activation gate.

## Guardrails

- H5.5 uses a behavior-selected discovery population and cannot be pooled with H5.4 as independent evidence.
- Joint replacement is a reachability/coherence control, not a localized-memory claim.
- The scan starts at L4 because L3 is the first input surface after all three DeepStack additions; pre-L3 residual patches are not complete-state interventions.
- H5.4 remains a failed relative-depth transfer regardless of what H5.5 discovers.
