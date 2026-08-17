# H5.0 Protocol: NarrativeTrack External-Validity Smoke

## Status

Pre-registered before execution on 2026-08-18.

## Purpose

Validate the official NarrativeTrack acquisition, decoding, prompting, answer parsing, and metadata-stratified evaluation path before any full external-validity claim.

## Model and data

- Model: Qwen2.5-VL-7B-Instruct.
- Data: 20 deterministically sampled NarrativeTrack examples.
- Strata: round-robin over question type and semantic dimension.
- Included formats: binary and four-option multiple choice.
- Decoding: greedy; video sampling at 0.5 fps; maximum 16 generated tokens.

## Primary checks

1. All selected videos resolve and decode without failures.
2. Predictions parse into the declared answer space.
3. Aggregate and per-metadata metrics are produced.

## Interpretation guardrails

- This small run is an engineering and observability check, not a benchmark estimate.
- Accuracy differences across dimensions are exploratory because each cell is tiny.
- No link to the controlled identity-pointer circuit will be claimed until held-out causal scores or activation signatures predict real-video errors.

## Execution notes

- The first execution completed 16/20 items; four 124-170 second videos failed because Transformers 5.3 selected torchvision and exhausted FFmpeg scaling resources before temporal sampling.
- Lowering OMP/MKL threads did not remove the failure.
- The unified runner was changed to the installed PyAV backend, which samples during decoding. A checkpointed retry processed only the four failed items.
- Final engineering criteria passed: 20/20 requested items completed, 20/20 outputs parsed, zero failures, and zero duplicate sample IDs.
