# H1.4 Protocol: Paired Persistent-marker Ablation

Status: locked before execution on 2026-08-18.

## Hypothesis

Removing the identity cue before answer time creates a temporal identity-maintenance gap even when final position and color remain easy to perceive.

## Pairing

The transient reference is `research_h1_observability_easy_20260818_000459` (seed 20260819). This run repeats the same seed, trajectories, colors, labels, camera, motion, video rate and inference fps. The target ring remains visible instead of disappearing after four frames. Prompt wording changes truthfully to describe persistence; this is a documented secondary difference.

## Primary endpoint

For each model, compare correctness by identical `sample_id`:

- persistent accuracy minus transient accuracy;
- persistent-only correct versus transient-only correct;
- two-sided exact McNemar p;
- task-specific paired deltas.

## Decision rule

A temporal memory gap is supported for 7B if persistent improves by at least 20 percentage points and persistent-only correct exceeds transient-only correct. Statistical uncertainty is reported even if the effect-size rule passes.

