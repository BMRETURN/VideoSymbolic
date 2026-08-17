# H1.2 Protocol: Easy-condition Observability

Status: locked before execution on 2026-08-18.

## Question

Can the models observe and use the initial target marker when temporal sampling and nuisance factors are controlled?

## Changes from the hard pilot

- Inference sampling: 2 fps -> 4 fps.
- Marker duration: 3 -> 4 frames.
- Camera: static only.
- Occlusion: none.
- Motion: linear horizontal only.
- Color reveal: frame 8 -> frame 10.

All labels remain balanced and prompts remain leakage-free. Models are Qwen3-VL-2B-Instruct and Qwen2.5-VL-7B-Instruct.

## Decision rule

- Observable: 7B accuracy >=70%, both left/right predictions present, and each task > chance.
- Not yet observable: 7B accuracy <70% or a constant-answer collapse. Inspect actual processor-selected frames before scaling.
- A 2B/7B gap under the easy condition is evidence for capacity only after paired uncertainty is reported.

