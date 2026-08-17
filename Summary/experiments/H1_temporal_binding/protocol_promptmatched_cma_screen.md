# H1.6 Protocol: Prompt-Matched Identity-Pointer CMA Screen

## Status

Pre-registered before execution on 2026-08-18.

## Question

Does the behavioral advantage from a persistent target pointer correspond to stronger, more organized causal mediation of target-feature evidence in Qwen2.5-VL-7B?

## Paired arms

- `transient`: the black target ring is visible only in frames 0-3.
- `persistent`: the ring remains visible throughout the video.

Both arms use the same neutral prompt, seed, trajectories, labels, frame sampling, and Qwen2.5-VL-7B checkpoint.

## Screen

- 12 of 16 paired groups.
- Eight uniformly spaced language layers and eight uniformly spaced attention heads.
- Conditions: temporal-ID retrieval, temporal-ID selection, and feature retrieval.
- Primary exploratory contrast: persistent minus transient `feature_retrieval` CMA.
- Secondary contrast: whether retrieval-selection-feature peak ordering changes across arms.

## Guardrails

- This is a sparse candidate screen, not confirmatory head discovery.
- Raw maxima are vulnerable to multiplicity and must not be reported alone.
- Heads advance only if they survive an independent seed with matched random-head, bottom-head, and shuffled-donor controls.
- No intervention result is claimed in this screen.
