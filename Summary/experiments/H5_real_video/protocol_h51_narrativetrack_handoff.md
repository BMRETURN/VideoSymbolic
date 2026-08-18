# H5.1 Protocol: Real-Video Residual Handoff Transfer

## Status

Pre-registered after H1.17b confirmed color-relation-general L48 coherence and before sampling the H5.1 subset or running any H5.1 model inference, 2026-08-18.

## Question

Does the Qwen3-VL-32B video-to-text residual handoff identified on controlled binding videos transfer to natural entity-centric Web videos?

## Data

- Source: the complete local NarrativeTrack release (1,006 QA, 406 videos).
- Restrict to binary and four-option multiple-choice questions.
- Deterministically sample 100 **unique videos** with seed `20260920`: 10 examples from each question-format x semantic-dimension stratum (2 formats x 5 dimensions).
- Decode exactly 16 uniformly spaced frames over the full clip. Use the decoded RGB array in original order and exact reverse order; do not re-encode either condition.
- Original and reversed inputs must have identical input IDs, attention masks, video grids, tensor shapes, prompts, answer spaces, and pixel multisets.

## Model and direction

- Model: `Qwen3-VL-32B-Instruct`, greedy decoding, maximum 16 new tokens.
- Donor: original frame order. Recipient: exact reversed frame order.
- Surface: decoder-layer input residual, direct `alpha=1` replacement.
- Frozen layers: L48 and L52, selected entirely from controlled H1.16-H1.17 evidence.
- Frozen regions at both layers: video tokens only, post-video text only, and joint positions from the first video token through the final prompt token.

## Execution gates

1. At least 95/100 original and reversed generations complete and parse.
2. At least 20 groups have different parsed original and reversed answers.
3. The reversal-sensitive groups span at least four semantic dimensions and both answer formats.
4. All residual-probe groups have aligned multimodal layouts and exactly one hook application per condition.

If any gate fails, the mechanistic result is inconclusive; no threshold is relaxed and no subset is substituted.

## Confirmatory population

Mechanistic contrasts use the pre-specified reversal-sensitive groups, defined only as `original_parsed != reversed_parsed`. All 100 groups are still probed and reported. This filter establishes that the temporal perturbation changed the model state at the output level; it does not condition on correctness or intervention success.

## Confirmatory endpoints

Use 100,000 paired-bootstrap resamples with seed `20260921`.

1. **Joint reachability:** L48 and L52 joint patches each reproduce the original-order parsed answer for at least 95% of reversal-sensitive groups, with parse rate at least 95%.
2. **L48 video dominance:** original-answer agreement under L48 video patch minus L48 text patch is at least 0.15 and its 95% paired-bootstrap CI is above zero.
3. **L52 text dominance:** original-answer agreement under L52 text patch minus L52 video patch is at least 0.15 and its CI is above zero.
4. **Cross-layer handoff:** `(L48 video - text) - (L52 video - text)` is at least 0.30 and its CI is above zero.
5. **Prefix/layout audit:** the original/reversed pre-video L48 residual maximum absolute difference is at most `1e-6` for every group, and the joint region plus prefix partitions the sequence.

All five endpoints and all execution gates must pass to claim real-video transfer of the controlled residual handoff.

## Exploratory analyses

- Original-order accuracy, reversal accuracy, paired changes, parse rates, answer priors, and bootstrap uncertainty by format and dimension.
- Whether handoff contrasts differ between correct and incorrect original answers after controlling for format, dimension, clip duration, and sampled-frame visual change.
- Invalid/off-answer-space partial-patch outputs as natural-video coherence failures.
- The 20-item Qwen2.5-VL-7B smoke remains engineering-only and is not pooled with H5.1.

## Guardrails

- Reversed-video answers are perturbation outputs, not relabeled ground truth; a reversal accuracy drop is diagnostic, not a benchmark score.
- Joint replacement is a reachability control, not a localized memory claim.
- This experiment tests Qwen3-VL-32B on NarrativeTrack. Cross-model and TOC-Bench generality require separate confirmations.
- The subset is fixed before inference and contains one QA per video to avoid pseudoreplication.
