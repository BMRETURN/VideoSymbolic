# H1.14 Protocol: Residual-Stream Token-Locus Screen

## Status

Pre-registered before implementing or running residual-stream sequence patching on 2026-08-18.

## Alignment audit

All 48 H1.10 transient/persistent pairs were processed with the unchanged attribute prompt before this protocol was frozen.

- 48/48 have identical `input_ids`.
- Every sequence has 578 tokens and exactly 512 `<|video_pad|>` positions.
- Video-token positions, `video_grid_thw`, and pixel tensor shapes match for every pair.

This permits exact position-wise activation replacement without interpolation or sequence alignment heuristics.

## Question

Which token positions carry the naturally necessary transient/persistent difference in the decoder residual stream: video tokens, post-video text tokens, or their joint full-sequence state?

## Data split

- Model: Qwen2.5-VL-7B-Instruct.
- H1.10 seed `20260904`.
- Localization screen: `binding_0000` through `binding_0023` only.
- Held-out confirmation reserve: `binding_0024` through `binding_0047`; no H1.14a output may be computed on these groups.
- Persistent videos are recipients; matched transient videos are donors.

H1.14a is explicitly exploratory localization. A selected locus must later be confirmed on the untouched 24 groups.

## Intervention surface

Capture the input residual stream of decoder layers L12, L19, and L27 for the paired transient and persistent inputs. During persistent greedy generation, directly replace (`alpha=1`) selected token positions with the transient donor residuals. The hook fires once during prefill.

Token regions:

- `video_all`: all 512 `<|video_pad|>` positions.
- `post_video_text`: every position after the last video token, including the prompt and assistant generation prefix.
- `full_sequence`: all 578 positions.
- `video_early_quarter`: first 128 video positions.
- `video_late_three_quarters`: remaining 384 video positions.
- `final_token`: final prefill token, included as an engineering replication of the rejected H1.13 locus on a stronger residual surface.

Frozen conditions:

1. L12/L19/L27 x `video_all`.
2. L12/L19/L27 x `post_video_text`.
3. L12/L19/L27 x `full_sequence`.
4. L19 x `video_early_quarter` and `video_late_three_quarters`.
5. L19 x `final_token`.

## Outcomes

- Persistent baseline and transient reference generation for every group.
- Damage, repair, net harm, parse rate, and answer transitions for every condition.
- For each full-sequence condition, agreement with the transient reference answer.
- Hook count must equal one.

## Localization criteria

A token/layer condition becomes an H1.14b candidate only if:

1. it causes at least 4 damages and at most 1 repair among the 24 screen groups;
2. parse rate is at least 95%;
3. predictions retain at least three answer classes;
4. its net harm exceeds the corresponding L19 final-token residual condition.

Candidate selection is deterministic: highest net harm, then fewer repairs, then shallower layer, then region order `video_all`, `post_video_text`, `full_sequence`, `video_late_three_quarters`, `video_early_quarter`.

## Positive control and guardrails

- Full-sequence residual replacement should reproduce the transient reference downstream; failure indicates a hook/alignment problem and invalidates the screen.
- No alpha amplification is allowed.
- Full-sequence conditions are positive controls for causal reachability, not evidence that every token is mechanistically necessary.
- Token-region candidates remain exploratory until the reserved 24 groups pass a separately committed protocol.
- H1.14 concerns synthetic temporal binding only; real-video external validity remains separate.
