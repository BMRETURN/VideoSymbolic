# Literature Map (bootstrap, 2026-08-17)

## Closest mechanism papers

1. **Visual Symbolic Mechanisms: Emergent Symbol Processing in Vision Language Models** (Assouel et al., ICLR 2026). Image VLMs use a content-independent spatial scaffold; RSA, CMA and interventions identify position-ID and feature-retrieval stages. This is the conceptual parent, but it does not study persistence through time. https://arxiv.org/abs/2506.15871
2. **Causality Matters: How Temporal Information Emerges in Video Language Models** (Shi et al., AAAI 2026). Finds temporal cues are built through causal inter-frame interactions, concentrated in the last frame, then passed into query tokens. It blocks any novelty claim based only on general temporal flow. https://arxiv.org/abs/2508.11576
3. **Map the Flow: Revealing Hidden Pathways of Information in VideoLLMs** (Kim et al., ICLR 2026). Maps early/middle cross-frame interaction, middle video-language integration and later answer formation; preserves performance after pruning ineffective attention edges. It motivates task-specific binding analysis beyond generic information pathways. https://arxiv.org/abs/2510.13251
4. **Fine-grained Cross-modal Causal Tracing** (Li et al., 2025). Extends causal tracing across token types, MHSA/FFN/hidden states and uses representation injection to reduce hallucination. It raises the bar from a single component probe to component-complete tracing. https://arxiv.org/abs/2511.05923

## Closest object-centric benchmarks

5. **TOC-Bench** (Chen et al., 2026). Evaluates identity, state and continuity through occlusion, disappearance, transitions and interactions; uses temporal-necessity filtering. Best candidate for real external validation if data/code are released. https://arxiv.org/abs/2605.09904
6. **NarrativeTrack** (Ha et al., 2026). Entity-centric narrative reasoning across existence, changes and ambiguity; code and dataset are public. Good fallback/second real dataset. https://arxiv.org/abs/2601.01095
7. **Can Vision-Language Models Solve the Shell Game?** (Liu et al., 2026). Shows identity tracking remains difficult and audits appearance shortcuts in cup-game clips. Its shortcut analysis should inform our synthetic controls. https://arxiv.org/abs/2603.08436
8. **STEMO: Tracking the Truth in Video LLMs** (Cao et al., 2026). Decomposes object-centric video reasoning into intermediate facts to expose coincidental correctness. Its atomic evaluation is complementary to internal causal tracing. https://stemo2026.github.io/

## Model-specific context

9. **Qwen3-VL Technical Report** (Qwen Team, 2025). Introduces Interleaved-MRoPE, DeepStack and text-timestamp alignment. These architectural changes produce explicit hypotheses about temporal index geometry. https://arxiv.org/abs/2511.21631

## Current gap

The field now has (a) generic VideoLM information-flow studies and (b) strong behavioral evidence for object-consistency failures. The missing bridge is a reproducible causal account of how an entity identity is written, updated across frames, selected by a query, and used to retrieve attributes or event roles, plus evidence that failures in this circuit predict real-video errors.

