# H0 - Qwen3-VL local behavioral readiness

- Run ID: `research_h0_behavioral_smoke_20260817_234407`
- Started: `2026-08-17 23:44:07`
- Run root: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h0_behavioral_smoke_20260817_234407`
- Hypothesis: The local 2B Instruct and Thinking checkpoints can process the controlled videos reproducibly, but Thinking may not improve short-answer temporal binding at this scale.
- Prediction: Both checkpoints load without failures; per-task accuracy differs by at least one task, with no assumed winner.
- Classification: `exploratory`

## Process

Generate 12 balanced controlled groups with a fixed seed. Evaluate every generated QA item with greedy decoding. This run validates the stack and estimates latency/failure modes; it is not paper evidence because the original attribute task leaks labels in the prompt.

## Results

| Model | Status | Controlled accuracy | Valid controlled | Intervention flip |
|---|---:|---:|---:|---:|
| qwen3_vl_2b_instruct | ok | 0.47619047619047616 | n/a | n/a |
| qwen3_vl_2b_thinking | ok | 0.6190476190476191 | n/a | n/a |

## Integrity Checks

- Requested models: `qwen3_vl_2b_instruct, qwen3_vl_2b_thinking`
- Completed summaries: `2/2`
- Failed models: `none`
- Config snapshot: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h0_behavioral_smoke_20260817_234407/run_meta.json`
- Raw aggregate: `/home/lthpc/student/xwb/VideoSymbolic/code/videosm/understanding/outputs/research_h0_behavioral_smoke_20260817_234407/summary_all_models.json`

## Interpretation

Treat all attribute-tracking numbers as contaminated until the de-leaked benchmark is used.

## Post-run audit

The raw aggregate above is preserved for provenance, but it is not a valid comparison of Instruct and Thinking.

- Instruct completed all 42 short generations in about 12 seconds. Its 12/12 attribute score is fully explained by the answer color being present in the prompt.
- Thinking took about 284 seconds. Only 6/42 generations emitted `</think>` before the 256-token limit, and only 5 of those contained a parseable final answer.
- The legacy parser searched the unfinished reasoning text. This inflated the raw Thinking score by treating words mentioned during deliberation as final answers.
- All 12 temporal-order labels were `no`; Instruct always answered `yes`, while unfinished Thinking traces often contained `no`. The apparent 11/12 Thinking temporal score is therefore a parser/imbalance artifact.
- Under strict completed-thinking parsing, Thinking has 3/5 correct final answers. Two correct answers are contaminated attribute items, leaving too little valid evidence for a capability comparison.

Conclusion: runtime readiness is supported; the behavioral superiority hypothesis is inconclusive. H1 must use temporal-binding-v2, balanced labels, strict final-answer parsing, and per-sample checkpoints.
