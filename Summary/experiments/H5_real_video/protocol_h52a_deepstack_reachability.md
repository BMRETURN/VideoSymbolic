# H5.2a Protocol: DeepStack Reachability Audit

## Status

Pre-registered after the frozen H5.2 analysis failed its L0 joint-reachability gate and after source inspection identified three post-layer visual injections, but before any H5.2a model inference, 2026-08-18.

## Motivation

Qwen3-VL-32B adds three `deepstack_visual_embeds` tensors after language decoder layers 0, 1, and 2. An input-residual patch at L0 is therefore followed by three recipient-derived visual additions. The observed H5.2 L0 joint agreement of 17/27 may reflect this architecture rather than a failure of donor-state causal reachability.

## Population and intervention

- Reuse exactly the 27 H5.1 reversal-sensitive NarrativeTrack groups and all frozen H5.1/H5.2 inputs.
- Reuse the H5.2 L0 joint outcomes without rerunning them.
- Add joint donor-to-recipient residual patches at decoder-layer inputs `L1`, `L2`, and `L3` only.
- Each joint patch replaces positions from the first video token through the final prompt token with the original-order donor state; recipient is the exact reversed-order input.
- Model, frame sampling, prompts, answer spaces, greedy decoding, `alpha=1`, and maximum 16 new tokens remain unchanged.

## Integrity gates

1. All 27 groups complete all three new conditions with zero failures and exactly one hook application.
2. QA identity, frame hashes, original/reversed parsed answers, input layouts, and tensor shapes match H5.1/H5.2.
3. Every patched output parses into its frozen answer space.

## Confirmatory architecture endpoints

Use 100,000 paired-bootstrap resamples with seed `20260923`.

1. **Injection-exit reachability:** L3 joint original-answer agreement is at least 95%, with parse rate at least 95%.
2. **Ordered recovery:** joint original-answer agreement is nondecreasing over `L0, L1, L2, L3`.
3. **Recovery gain:** paired L3-minus-L0 original-answer agreement is at least 0.20 and its 95% bootstrap CI is above zero.

All integrity gates and all three endpoints must pass to attribute the H5.2 L0 reachability failure to post-hook deepstack visual reinjection.

## Guardrails

- H5.2a is a targeted architecture audit motivated by a failed gate and is labeled post hoc relative to H5.2.
- It cannot retroactively make the pre-registered H5.2 boundary selection confirmatory or actionable.
- Agreement at L3 shows that the donor state is reachable after all deepstack injections; it does not establish that each injection is independently necessary.
