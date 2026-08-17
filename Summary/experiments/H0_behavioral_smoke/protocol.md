# H0 Protocol: Local Behavioral Smoke

Status: locked before execution on 2026-08-17.

## Question

Can the local Qwen3-VL-2B Instruct and Thinking checkpoints run the controlled video pipeline reproducibly, and does Thinking change short-answer behavior?

## Fixed setup

- Config: `code/videosm/understanding/configs/research_h0_behavioral_smoke.yaml`
- Seed: 20260817
- Models: Qwen3-VL-2B-Instruct and Qwen3-VL-2B-Thinking
- Decoding: greedy, max 256 new tokens
- Data: 6 object groups + 6 person groups, balanced identities/sides, all six motion templates

## Metrics

- Model load/run success and failed sample count.
- Accuracy by task, camera mode, occlusion and motion template.
- Generation length and wall-clock time by model.

## Interpretation guardrail

This run is an engineering and behavioral smoke only. Attribute-tracking prompts leak the answer and may not be cited as visual binding evidence. Thinking and Instruct next-token logits are not directly comparable because their chat templates have different answer prefixes.

