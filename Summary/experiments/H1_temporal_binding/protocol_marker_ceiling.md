# H1.3 Protocol: Persistent-marker Visual Ceiling

Status: locked before execution on 2026-08-18.

## Purpose

Separate recognition of the black-ring cue from temporal identity memory. The target ring remains visible in the final frame, so a model can answer position and color without remembering the first frame.

## Fixed setup

- 16 balanced groups, static camera, no occlusion, linear horizontal motion.
- Video and inference rate both 4 fps.
- The target ring is visible in all 16 frames.
- Colors appear from frame 10 onward.
- Models: Qwen3-VL-2B-Instruct and Qwen2.5-VL-7B-Instruct.

## Decision rule

- Valid cue/ceiling: 7B overall >=80%, both tasks >=75%, both spatial labels used.
- Invalid cue: 7B overall <80% or either task <75%. Redesign the visual reference mechanism before further temporal-binding probes.

This control cannot support a temporal mechanism claim regardless of score.

