# H1.17b Protocol: Independent Color-Relation-Balanced Coherence Replication

## Status

Pre-registered after H1.17 passed all frozen-set endpoints and before generating the new seed or observing any H1.17b model output, 2026-08-18.

## Question

Does the L48 cross-region coherence requirement replicate beyond the discovered `yellow -> orange -> gray` signature when every directed target/distractor color relation is equally represented?

## Independent data

- Generate a new seed (`20260918`) with 60 paired transient/persistent groups.
- Use the six frozen colors. Enumerate all 30 directed `target_color -> distractor_color` relations and repeat each relation exactly twice, with randomized order.
- Preserve the H1.16b rendering and prompt settings: 16 frames, 4 fps, static camera, no occlusion, neutral prompt, linear horizontal motion, color reveal at frame 10, and transient marker for 4 frames.
- Assert 10 targets and 10 distractors per color, two observations per directed relation, balanced target IDs and final sides, lossless counterfactual encoding, and identical transient/persistent prompts and trajectories.

## Behavior gate

Evaluate both arms with Qwen3-VL-32B-Instruct and greedy decoding. Residual intervention proceeds only if persistent attribute accuracy is at least 70%, persistent-minus-transient accuracy is at least 15 points, the paired two-sided exact sign-test has `p < 0.05`, both parse rates are at least 95%, and all samples complete without runtime failures.

## Frozen intervention

At decoder-layer input residual L48, patch from the matched transient donor into the persistent recipient at `alpha=1`:

1. video-token positions only;
2. post-video text positions only;
3. the pre-video prefix only;
4. jointly from the first video token through the final prompt token.

Use all 60 groups. No color pair, output pattern, or group may be selected after inference. Use 100,000 paired-bootstrap resamples with seed `20260919`.

## Interpretability gate

The independent data must expose at least four groups in which neither partial intervention matches the transient answer. These partial incompatibilities must cover at least two target colors and at least two directed target/distractor relations. If this gate fails, the replication is **inconclusive because the mechanism was not sufficiently elicited**, regardless of joint-patch accuracy.

## Confirmatory endpoints

Conditional on both behavior and interpretability gates:

1. **Joint reachability:** joint replacement matches the transient parsed answer for 100% of groups with parse rate at least 95%.
2. **Coherence restoration:** joint-minus-best-partial transient agreement is at least 0.05 and its paired-bootstrap 95% CI is above zero.
3. **Incompatibility resolution:** joint replacement resolves at least 90% of the groups failing both partial interventions.
4. **Color-relation breadth:** resolved incompatibilities span at least two target colors and two directed target/distractor relations.
5. **Prefix negative control:** prefix-only replacement preserves the persistent answer for at least 95% of groups, produces no off-palette output, and has maximum donor-recipient residual difference at most `1e-6`.

All five endpoints must pass to confirm color-relation-general L48 coherence restoration.

## Guardrails

- `gray` is not required. Wrong in-palette and off-palette partial outputs both count as incompatibility if neither partial condition matches the paired transient reference.
- A positive result supports a state-compatibility mechanism at this model and layer, not a universal VLM law or a claim that L48 alone stores identity.
- A failed behavior gate blocks mechanistic interpretation. A passed behavior gate with failed interpretability gate is inconclusive, not negative evidence against H1.17.
- Per-color and per-relation tables are descriptive because 2 samples per directed relation are too small for relation-wise significance tests.
