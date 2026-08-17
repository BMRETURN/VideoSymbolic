# H1.1 Protocol: 7B Capacity Discriminator

Status: locked before execution on 2026-08-18.

## Competing explanations

- Capacity: Qwen3-VL-2B failed because its temporal-binding capability is too weak.
- Observability: the black-ring cue, 2 fps sampling, crossing or occlusion makes temporal-binding-v2 too difficult for this model family regardless of moderate scale.

## Controlled comparison

Repeat seed 20260818 and every data/inference setting from `research_h1_binding_pilot_20260817_235705`. Change only the model from Qwen3-VL-2B-Instruct to Qwen2.5-VL-7B-Instruct.

## Decision rule

- Favor capacity if overall accuracy exceeds 56.9% (2B + 10 points), spatial predictions use both labels, and at least one task exceeds chance consistently across occlusion strata.
- Favor observability if accuracy remains within 10 points of 46.9% or predictions collapse to a constant answer.
- CMA/RSA are secondary in this discriminator. No head-level causal claim is allowed without held-out negative controls.

## Integrity rule

Strict intervention success requires baseline prediction equal to the clean label and patched prediction change to the counterfactual label. Report eligible denominator separately.

