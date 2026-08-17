# H1 Protocol: Temporal Entity-Binding Circuit

Status: preregistered, blocked from execution until de-leaked task and controls are implemented.

## Hypothesis

VideoLMs use a sparse, stage-wise circuit in which an entity identity is first retrieved/updated across frames, then selected by the textual query, then used to retrieve a requested position, attribute or event role.

## Confirmatory predictions

1. Identity-retrieval CMA peaks earlier in normalized layer depth than query-selection and feature/event retrieval.
2. Top heads outperform random, bottom-ranked and donor-shuffled heads on held-out videos.
3. Directional interventions flip the requested binding while preserving unrelated attributes more often than magnitude-matched random interventions.
4. Head rankings and peak stages are stable across at least three dataset seeds.

## Falsification

- If effects vanish after prompt leakage and static-frame shortcuts are removed, the original mechanism claim is rejected.
- If top heads do not beat negative controls on held-out videos, localized causal heads are not supported.
- If layer ordering changes arbitrarily across seeds/models, only model-specific correlations may be claimed.

## Required controls

No-video, first/last-frame-only, frame shuffle, frame reverse, wrong donor, same-answer donor, random head, bottom head, random vector, and prompt-only baselines.

## Primary outcome

Held-out intervention success over matched random-head intervention, with bootstrap confidence interval. RSA and PCA are supporting localization evidence, not primary causal evidence.

