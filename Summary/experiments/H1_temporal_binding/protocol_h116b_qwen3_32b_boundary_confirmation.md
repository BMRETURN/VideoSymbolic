# H1.16b Protocol: New-Seed Qwen3-VL-32B Boundary Confirmation

## Status

Pre-registered after H1.16 selected `(L48,L52]` and before generating or evaluating the confirmation seed, 2026-08-18.

## Data and behavior gate

- Generate 48 new paired temporal-binding-v2 groups with seed `20260915`.
- Transient and persistent arms use identical trajectories, neutral prompts, 16 frames, 4 fps, static camera, no occlusion, and the same six balanced colors.
- Evaluate Qwen3-VL-32B-Instruct with greedy decoding and strict parsing.
- Residual confirmation proceeds only if persistent attribute accuracy is at least 70%, persistent-minus-transient gain is at least 15 points, two-sided exact paired `p < 0.05`, both attribute parse rates are at least 95%, and all 96 samples in each arm complete without runtime failures.

## Frozen intervention

- Use all 48 new groups; none participate in layer selection.
- Persistent recipient, group-matched transient donor, direct `alpha=1` decoder-layer input residual replacement.
- Frozen layers: L48 and L52 only.
- Frozen regions per layer: `video_all`, `post_video_text`, and `full_sequence`.
- 100,000 paired-bootstrap resamples with seed `20260916`.

## Confirmatory endpoints

1. **L48 video dominance:** video-minus-text net harm at least 0.30 and 95% paired-bootstrap CI above zero.
2. **L52 text dominance:** text-minus-video net harm at least 0.30 and CI above zero.
3. **Boundary switch:** `(L48 video-text) - (L52 video-text)` at least 0.60 and CI above zero.
4. **Reachability:** both full-sequence conditions match transient reference answers for 100% of groups with parse rate at least 95%.
5. **Exact regional transfer:** L48 `video_all` and L52 `post_video_text` each match transient reference answers for at least 90% of groups; their complementary regions must have lower agreement.

All five endpoints must pass to call `(L48,L52]` a confirmed Qwen3-VL-32B handoff boundary.

## Guardrails

- The new seed cannot be pooled with H1.16 discovery for endpoint testing.
- Failure of the behavior gate blocks residual interpretation but does not reverse H1.15c.
- L48 need not be purely video-exclusive; H1.16 already observed a small hybrid instability. The claim is dominance and an adjacent-layer switch, not zero text effect.
- This confirms a model-specific boundary. It does not identify whether scale, Qwen3 architecture, or training data causes the difference from Qwen2.5-VL-7B.
