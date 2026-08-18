# H1.16 Protocol: Qwen3-VL-32B Handoff Boundary Scan

## Status

Pre-registered after H1.15c cross-model confirmation and before evaluating any intermediate Qwen3-VL-32B layers, 2026-08-18.

## Question

Does Qwen3-VL-32B implement the confirmed residual handoff as a monotonic, narrow phase transition between L44 and L63, rather than a broad mixed transition like Qwen2.5-VL-7B?

## Discovery design

- Reuse only the H1.15 discovery groups `binding_0000` through `binding_0023`.
- Reuse the already measured L44 and L63 values as fixed anchors.
- Scan four evenly spaced, outcome-independent intermediate layers: L48, L52, L56, and L60.
- At every layer patch `video_all`, `post_video_text`, and `full_sequence` with matched transient donor residuals at `alpha=1`.
- Use the same Qwen3-VL-32B model, 392-token video layout, 4 fps inputs, greedy decoding, and strict color parser.

## Discovery endpoints

1. Full-sequence reachability must reproduce transient answers for every scanned layer with parse rate at least 95%.
2. Report video and text net harm, transient-reference agreement, and 100,000-resample paired-bootstrap intervals at each layer with seed `20260914`.
3. Define the candidate boundary as the first scanned layer where post-video text net harm strictly exceeds video net harm. If no scanned layer crosses, the boundary remains in `(L60, L63]`.
4. Report monotonicity separately: video harm must be nonincreasing and text harm nondecreasing across anchors L44, L48, L52, L56, L60, L63. Ties are permitted.
5. Report transition width as the interval from the last video-dominant scanned layer to the first text-dominant scanned layer. This is exploratory until independently confirmed.

## Confirmation rule

- Do not use `binding_0024` through `binding_0047` to confirm a boundary selected using this scan; those groups already support H1.15c and are not a fresh selection-independent set.
- After discovery, generate a new paired transient/persistent seed and first require the same 32B behavior gate.
- Freeze a minimal boundary-neighborhood layer set before running residual interventions on the new seed.
- A boundary claim requires valid full-sequence controls and the same adjacent-layer dominance ordering on the new seed with a paired-bootstrap CI above zero for the change in video-minus-text dominance.

## Guardrails

- H1.16 can refine topology but cannot alter the already confirmed H1.15 handoff endpoints.
- Exact transient agreement is stronger evidence than damage counts but must be reported for both token regions to expose ceiling artifacts.
- A non-monotonic profile is a valid result and rules out a single narrow handoff boundary.
