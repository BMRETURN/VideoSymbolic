# H1.5 Protocol: Prompt-matched Marker Replication

Status: locked before execution on 2026-08-18.

## Motivation

H1.4 found a +7/16 attribute gain from persistent markers in both models, but its prompts accurately described different marker behavior. H1.5 removes this wording difference.

## Matched design

Both arms use exactly this prefix:

> A black ring indicates which object is the target whenever the ring is visible. Identify the target object and use the video evidence to answer.

Both use seed 20260821, identical trajectories, colors, labels, 4 fps inference, static camera, no occlusion and linear motion. In H1.5a the ring appears for four frames; in H1.5b it appears in every frame.

## Primary endpoint

Paired attribute accuracy for Qwen2.5-VL-7B-Instruct. The effect replicates if persistent improves by >=20 points, persistent-only correct exceeds transient-only correct, and exact McNemar p<0.05.

## Secondary endpoints

- Same attribute comparison for Qwen3-VL-2B-Instruct.
- Spatial paired delta, expected to remain smaller than the attribute delta.
- Direction and output-frequency analysis to detect answer priors.

