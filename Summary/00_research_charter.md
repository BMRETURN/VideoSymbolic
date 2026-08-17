# Temporal Binding Circuits in Video Language Models

## Two-sentence pitch

现有 VideoLM 虽能回答视频问题，却常在遮挡、交叉与状态变化中丢失“谁是谁”，而一般准确率无法解释错误来自视觉感知、跨帧身份更新还是语言解码。我们用反事实视频、逐头因果追踪和 held-out 激活干预识别时间实体绑定电路，并检验这些电路在规模、Thinking 模式和架构之间的稳定性及其对真实 Web 视频错误的预测能力。

## Novelty boundary

- 不重复：一般跨帧信息流、video-to-question-to-answer 路径、位置编码是否重要、单纯新建对象一致性榜单。
- 核心新增：身份-位置-属性-事件角色的解耦机制；错误定位；逐头可复现因果干预；规模/推理模式/架构比较；合成机制到真实 Web 视频的迁移。
- 最强潜在结论：更高准确率不必然对应更稳定或更可操纵的绑定电路，形成“能力-机制可靠性”分离。

## Candidate directions considered

1. 一般时间信息流复现：重要但已被 AAAI/ICLR 2026 覆盖，降为 baseline。
2. Position encoding ablation：Qwen3 的新架构适合做，但单独成文增量较小。
3. 时间实体绑定电路：高新颖度、高契合现有代码，主线。
4. Thinking vs Instruct 的视觉证据路径：新颖但测量难，作为第二主轴。
5. 规模与电路稀疏性：可检验“scale improves mechanisms”假说，作为第三主轴。
6. 跨架构共同电路：有价值，需适配 LLaVA/MiniCPM/VideoLLaMA3。
7. 遮挡后的身份重建：适合形成精细错误机制子故事。
8. 反事实视频因果一致性：与主线互补，可作为行为外显指标。
9. 视频 token 压缩：已有工作较多，只有机制能指导压缩时才保留。
10. 长视频记忆：资源成本大，且与当前短视频生成器距离较远，后置。
11. Web 视频可信性审计：适合 WWW，但需由核心机制支撑，作为外部效度层。
12. 训练时修复：时间不足，优先做 training-free intervention，后续有余力再扩展。

## Ranked research program

| Rank | Direction | Novelty | Feasibility | Role |
|---:|---|---:|---:|---|
| 1 | Temporal entity-binding circuits | High | High | Main contribution |
| 2 | Failure localization and causal repair | High | Medium | Strong causal evidence |
| 3 | Scale / Instruct / Thinking dissociation | High | Medium | Surprising comparative result |
| 4 | Transfer to TOC-Bench or NarrativeTrack | Medium-high | Medium | WWW relevance and external validity |
| 5 | Cross-architecture circuit universality | Medium-high | Medium-low | Generalization |

## Experiment ladder

| Stage | Question | Models | Data | Required evidence |
|---|---|---|---|---|
| H0 | 本地栈和行为是否稳定？ | Qwen3-VL-2B I/T | 原 controlled | 加载、失败率、分任务准确率、耗时 |
| H1 | 是否存在阶段化绑定电路？ | Qwen2.5-VL-7B, Qwen3-VL-2B | 去泄漏 synthetic | RSA + CMA + held-out intervention + 4 类负对照 |
| H2 | 遮挡/交叉错误发生在哪一阶段？ | H1 模型 | 难度分层 synthetic | correct-vs-error 电路差异、可修复率 |
| H3 | 规模和 Thinking 如何改变机制？ | Qwen3-VL 2B/32B I/T | H1/H2 子集 | 归一化层深、头稀疏度、稳定性、行为-机制解耦 |
| H4 | 是否跨架构？ | VideoLLaMA3, LLaVA-NeXT, MiniCPM | H1 子集 | 共同阶段 vs 架构特异路径 |
| H5 | 是否迁移到 Web 视频？ | 2-3 个代表模型 | TOC-Bench/NarrativeTrack | 错误预测、真实样本干预、案例分析 |

## Controls that gate publication claims

- 无视频/单帧/帧打乱/逆序帧，排除文本和静态捷径。
- donor shuffle、同答案 donor、随机头、底部头和幅度匹配随机向量。
- discovery/validation 视频严格分离，至少 3 seeds，报告置信区间与效应量。
- 只在原始答案正确样本上做 answer-preservation 分析，同时单独分析错误样本，避免选择偏差。
- Thinking 模型在 reasoning 后的答案 token 测量，不直接复用 Instruct 的 next-token CMA。

## Timeline to WWW 2027

官方节点为 2026-10-11 摘要截止、2026-10-18 全文截止（AoE）。

- 08-17 至 08-23：runner 适配、去泄漏数据、负对照、H0/H1 pilot。
- 08-24 至 09-06：H1 全量、3 seeds、Qwen2.5/Qwen3 2B，外循环决定主结论。
- 09-07 至 09-20：32B I/T 与跨架构验证；并行接入真实数据。
- 09-21 至 09-30：TOC/Narrative 外部效度、错误修复、全部 ablation。
- 10-01 至 10-07：冻结结果、统计、主图、初稿。
- 10-08 至 10-11：摘要与第一页 WWW relevance 定稿。
- 10-12 至 10-18：全文、补充材料、代码清理和最终检查。

## WWW positioning

拟投 `Web mining and content analysis` 方向：研究对象是大规模 Web 视频理解系统的可靠性与可审计性，真实验证必须来自 Web 多媒体内容，而不仅是本地合成形状。第一页需明确回答：机制诊断如何帮助发现、解释和缓解 Web 视频问答/检索中的实体一致性错误。

