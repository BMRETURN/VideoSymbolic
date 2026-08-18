# Research Log

此文件按时间追加研究决策、实验过程和方向变化。每个正式实验另有独立 Markdown 总结。

| # | Date | Type | Summary |
|---:|---|---|---|
| 1 | 2026-08-17 | bootstrap | 审计项目、权重和 8x RTX 4090 环境。发现本地具有 Qwen2.5-VL-7B、Qwen3-VL-2B/32B Instruct/Thinking、Qwen3.5-9B、LLaVA-NeXT-Video、Video-LLaVA、VideoLLaMA3 和 MiniCPM-V-4.5。 |
| 2 | 2026-08-17 | literature | 确认一般时间信息流已被 Causality Matters (AAAI 2026) 和 Map the Flow (ICLR 2026) 系统研究；将主问题收缩为跨帧实体-属性绑定的因果电路。 |
| 3 | 2026-08-17 | audit | 发现原 controlled attribute prompt 直接提供目标颜色，存在标签泄漏；旧 attribute RSA/CMA 只能作为工程结果，不能作为论文证据。 |
| 4 | 2026-08-17 | protocol | 预注册 H0 行为与运行栈 smoke；H1 机制实验在去泄漏任务和负对照完成前禁止执行。 |
| 5 | 2026-08-17 | inner-loop | H0 完成。Instruct raw 20/42，Thinking raw 26/42；两模型均无推理异常，但 Thinking 慢约 24 倍。 |
| 6 | 2026-08-17 | audit | H0 raw Thinking 分数无效：仅 6/42 输出闭合 `</think>`，旧 parser 从未完成推理中抽取答案；全部 temporal 标签均为 no，attribute 又有提示泄漏。严格解析仅 5 个可判定最终答案。H0 能力比较记为 inconclusive。 |
| 7 | 2026-08-17 | protocol | 实现 temporal-binding-v2：开头目标标记随后消失、后期颜色显露、反事实仅改变目标标记或颜色，并采用 lossless 编码与逐帧不变量测试。 |
| 8 | 2026-08-17 | inner-loop | H1 2B pilot 完成：behavior 15/32，spatial 8/16，attribute 7/16；spatial 全部输出 right。RSA mention token 可解码 target ID (r=0.200) 和 attribute (r=0.364)。 |
| 9 | 2026-08-17 | audit | legacy intervention 7/12 为伪 flip：patched 输出始终 right。严格要求 baseline 正确且输出实际改变后为 0/5。2B CMA 不构成绑定电路证据。方向：BROADEN 到 7B，以区分容量瓶颈与任务过难。 |
| 10 | 2026-08-18 | inner-loop | H1.1 7B 完成：19/32，比同样本 2B 高 4 个；配对 only-7B=6、only-2B=2，exact p≈0.29。strict intervention 2/7，且均为 left→right。 |
| 11 | 2026-08-18 | outer-loop | 7B CMA 峰值呈 retrieval L12 → selection L19 → feature L27 的阶段顺序，2B 未出现；将其作为规模诱导机制组织的候选发现。由于样本少且 right 偏置强，方向为 DEEPEN：先做 easy-condition 可观测性校准和对称负对照，再上 32B。 |
| 12 | 2026-08-18 | inner-loop | H1.2 easy observability：7B 仍为 19/32，2B 降至 9/32。4 fps、延长 marker、静态、无遮挡、线性运动均未建立 >70% ceiling。 |
| 13 | 2026-08-18 | outer-loop | 可观测性判据失败，暂停 32B。下一步保留目标黑环到末帧，直接测 cue/prompt 视觉上限；只有 ceiling 足够高才恢复时间绑定机制实验。 |
| 14 | 2026-08-18 | inner-loop | H1.3 persistent-marker ceiling：7B 29/32（attribute 16/16，spatial 13/16），2B 22/32。黑环 cue 与末帧属性/位置可观测。 |
| 15 | 2026-08-18 | outer-loop | ceiling 建立。核心瓶颈与 marker 消失后的身份维持一致；由于 transient/persistent seed 不同，预注册同 seed 配对 ablation 后再量化 temporal memory gap。 |
| 16 | 2026-08-18 | inner-loop | H1.4 同 seed 配对：2B 9→16/32，7B 19→26/32；两者 persistent-only=7、transient-only=0，exact p=0.0156。 |
| 17 | 2026-08-18 | outer-loop | 效应全部来自 attribute：2B 1→8/16，7B 9→16/16；spatial 逐样本完全不变。候选结论为 temporal identity→feature binding 与 spatial answer selection 分离。因 prompt 文案不同，下一步做完全相同 prompt 复验。 |
| 18 | 2026-08-18 | inner-loop | H1.5 prompt-matched replication：7B attribute 8→15/16，persistent-only=7、transient-only=0、p=0.0156；2B attribute 8→4/16，p=0.125。 |
| 19 | 2026-08-18 | outer-loop | 7B 的持续身份指针效应在相同 prompt 下复现；2B 不具备稳定 pointer-use。两模型 spatial 均恒定 right。主线深化为 capacity-gated identity pointer use 与 temporal persistence，下一步做 persistent/transient 因果电路对比。 |
| 20 | 2026-08-18 | protocol | 预注册 H1.6 paired CMA screen：7B、同 seed/轨迹/提示，12 groups，均匀 8 layers x 8 heads；声明本轮只做候选定位。 |
| 21 | 2026-08-18 | inner-loop | H1.6 完成且零失败。behavior 再次为 attribute 8→15/16、spatial 8→8/16。persistent 的最大机制变化不是广泛 feature gain，而是 selection CMA 均值 -0.00285→0.01115、positive heads 28.1%→68.8%，峰值 L19H23=0.151。 |
| 22 | 2026-08-18 | outer-loop | feature CMA 仅弱增益，但 persistent 层均值在 L27 达峰；生成“L19 identity selection gate → L27 feature readout”两阶段假设。因 top-head overlap 极低，方向为 DEEPEN：逐样本效应、held-out seed、局部密扫及随机/底部/错配 donor 对照。 |
| 23 | 2026-08-18 | data | 从官方 Hugging Face 获取 NarrativeTrack。videos.tar=2,923,888,640 bytes，SHA-256 与元数据一致；406 MP4、1,006 QA、零缺失路径，PyAV 406/406 首帧解码通过。 |
| 24 | 2026-08-18 | inner-loop | H5.0 首次 smoke 仅完成 16/20；四个长视频因 Transformers 5.3 强制 torchvision 全量解码而发生 FFmpeg scaling resource error。该 5/16 分数标记为工程无效。 |
| 25 | 2026-08-18 | infrastructure | 真实评测改为逐样本 checkpoint/retry，统一 runner 改用 PyAV 采样解码；测试通过后仅重试四个失败样本。 |
| 26 | 2026-08-18 | inner-loop | H5.0 recovery 达到 20/20 complete、20/20 parsed、0 failures。7B=7/20；action/ambiguity 0/8，scene/existence 6/8。仅作为可行性与方向信号。 |
| 27 | 2026-08-18 | outer-loop | NarrativeTrack 可用且困难。下一步扩大 held-out 样本，并检验受控 identity-pointer 指标能否在控制 duration/format/complexity 后预测真实错误。 |
| 28 | 2026-08-18 | protocol | 预注册 H1.7：held-out seed `20260901`、24 paired groups、固定 8x8 grid；主要端点为 L19H23 与 L19 selection 的逐样本 bootstrap CI，禁止在双臂完成前查看数值。 |
| 29 | 2026-08-18 | inner-loop | H1.7 双臂完成且零失败。attribute 11→23/24、persistent-only=12、transient-only=0、p=0.000488；spatial 完全不变且两臂 24/24 输出 right。 |
| 30 | 2026-08-18 | confirmation | 全部预注册端点通过：L19H23 delta=0.17969, CI=[0.14844,0.21094], rank=1；L19 layer delta=0.04557, CI=[0.02995,0.06152]。 |
| 31 | 2026-08-18 | audit | L19H23 对 left 与 right 两个原答案方向均为正，排除纯 right-bias 解释。selection grid 与 L27 feature 的 CI 跨零；结论收缩为稀疏 middle-layer selection gate，撤回 held-out late-feature claim。 |
| 32 | 2026-08-18 | outer-loop | H1.7 确认候选但尚无特异性对照。方向 DEEPEN：H1.8 随机/底部头、shuffled donor、双向 patching；通过前不得称为 circuit。 |
| 33 | 2026-08-18 | protocol | 预注册 H1.8：固定 discovery 候选 L19H23、三个底部头、三个随机头，并检验 matched forward/reverse、同标签 shuffled donor 和相反标签 donor。所有选择均在读取 H1.8 数值前冻结。 |
| 34 | 2026-08-18 | confirmation | H1.8 五个端点全部通过：candidate-over-bottom=0.16840、candidate-over-random=0.13889、reverse=0.20833、same-label=0.20833、same-minus-opposite=0.17448；所有 paired-bootstrap CI 均高于零。 |
| 35 | 2026-08-18 | audit | 同标签 donor 可跨无关视频迁移，而相反标签 donor 接近零；效应在正反 patch 与 left/right 源方向均成立。L19H23 因而满足 logit-level、head-specific、semantic-specific selection circuit 标准，但尚无 generation-level repair。 |
| 36 | 2026-08-18 | outer-loop | 方向 DEEPEN：H1.9 将 persistent marker 的 L19H23 状态移植进 matched transient 视频，在自由生成中测 attribute binding 的严格 repair、regression 和头部特异性。 |
| 37 | 2026-08-18 | protocol | 预注册 H1.9：24 个 H1.7 transient recipients，persistent donor 状态仅在 prefill 最后 token 替换一次；alpha=1 为确认分析，alpha=2/4 仅为剂量探索。 |
| 38 | 2026-08-18 | inner-loop | H1.9 完成 24/24 groups、264 patched generations、零失败，所有 hook 恰好替换一次且答案解析率 100%。 |
| 39 | 2026-08-18 | audit | 三个确认端点均失败：L19H23 alpha=1 为 3 repairs/0 regressions、p=0.125；head contrast CI=[0,0.125]；matched-minus-opposite CI=[0,0.25]。L19H0/H15/H19 也各产生相同 3 repairs，单头特异性不成立。 |
| 40 | 2026-08-18 | discovery | 预声明的 alpha=4 探索为 5 repairs/0 regressions、11→16/24、one-sided p=0.03125，且双向改变 green/purple、无单色塌缩；alpha=2 无变化，因此不构成平滑剂量响应。 |
| 41 | 2026-08-18 | outer-loop | 方向 DEEPEN：在独立 seed 上冻结 alpha=4，并加入同强度六控制头与 opposite donor；只有复制修复且胜过控制，才支持 generation-level sufficiency。 |
| 42 | 2026-08-18 | protocol | 预注册 H1.10：独立 seed 20260904、48 groups、冻结 alpha=4；候选、六控制头和 same/opposite donor 均使用同强度。 |
| 43 | 2026-08-18 | inner-loop | 新 seed 行为 attribute 25→45/48，persistent-only=20、transient-only=0、p=1.91e-6；spatial 两臂均 24/48 且全 right。 |
| 44 | 2026-08-18 | confirmation | H1.10 三个数值端点通过：L19H23 alpha=4 为 12 repairs/0 regressions、p=0.000244；candidate-over-control-mean=0.12847, CI=[0.04861,0.21875]；matched-over-opposite=0.39583, CI=[0.27083,0.54167]。 |
| 45 | 2026-08-18 | audit | strongest-control guardrail 失败：L19H15 为 15 repairs/0 regressions，超过 H23；candidate-minus-H15=-0.0625, CI=[-0.14583,0]。确认的是 L19 多头生成修复，不是 H23 单头唯一性。 |
| 46 | 2026-08-18 | mechanism | same-selection shuffled donor 仅 2 repairs，而 matched 为 12；opposite donor 有 8 regressions。selection prompt 的抽象迁移与 attribute generation 的 content-matched sufficiency 出现粒度分离。 |
| 47 | 2026-08-18 | outer-loop | 方向 DEEPEN：使用 H1.7 seed 中尚未运行的 H15 alpha=4 做交叉确认，并比较 H15/H23 与 donor 特异性，检验同层功能分化。 |
| 48 | 2026-08-18 | protocol | 预注册 H1.11：H15 由 H1.10 选择，在 H1.7 seed 上首次运行 alpha=4 matched/same/opposite；H23 使用冻结 H1.9 输出做逐组比较。 |
| 49 | 2026-08-18 | confirmation | H15 交叉确认通过：11→20/24、9 repairs/0 regressions、p=0.00195；H15-minus-H23=0.16667, CI=[0.04167,0.33333]。 |
| 50 | 2026-08-18 | confirmation | H15 matched-minus-opposite=0.41667, CI=[0.20833,0.625]；same donor 保留 6 repairs，opposite 为 0 repairs/1 regression。全部 H1.11 端点通过。 |
| 51 | 2026-08-18 | mechanism | selection-logit 上 H23>H15（0.17969 vs 0.08333），attribute generation repair 上 H15>H23（9 vs 5），支持 L19 内 query-dependent functional crossover。 |
| 52 | 2026-08-18 | outer-loop | 方向 DEEPEN：从 sufficiency 转向 necessity，在 persistent 视频上反向移植 transient H15/H23 状态，并测试联合替换的冗余/协同。 |
| 53 | 2026-08-18 | protocol | 预注册 H1.12：H1.10 persistent recipients，matched transient donor；alpha=1 直接替换 H15、H23、联合或五个控制头，指标为 damage/repair。 |
| 54 | 2026-08-18 | inner-loop | H1.12 完成 48/48、384 patched generations、零失败、所有 hook 单次触发、解析率 100%。 |
| 55 | 2026-08-18 | falsification | 四个 necessity 端点全部失败；H15、H23、联合与五控制头均为 0 damages/0 repairs。不能把 amplified rescue access points 称为自然必要电路。 |
| 56 | 2026-08-18 | mechanism | null result 不能区分 L19 内广泛冗余、下游 margin 与最后 prompt token 定位不足；审计分类为 no_detectable_necessity，而非直接宣称 redundancy。 |
| 57 | 2026-08-18 | outer-loop | 方向 DEEPEN：扩大到固定 8-head set、L19 全层和相邻层全层 direct reverse transplant，定位分布式必要性或推翻 final-token locus。 |
| 58 | 2026-08-18 | protocol | 预注册 H1.13：L19 pair、scanned8、固定 random8、full32，以及 L18/L20 full32；全部 persistent←transient、final-token、alpha=1。 |
| 59 | 2026-08-18 | inner-loop | H1.13 完成 48/48、288 patched generations、零失败、所有 hook 单次触发。 |
| 60 | 2026-08-18 | falsification | 四个端点全部失败；六个 head-set/layer 条件均 0 damages/0 repairs，L18/L19/L20 整层替换也完全不改变答案。 |
| 61 | 2026-08-18 | mechanism | 排除“只需覆盖更多 L19 heads”的简单冗余解释；final prompt token 是 amplified control interface，而非已定位的 natural memory locus。 |
| 62 | 2026-08-18 | outer-loop | 方向 BROADEN-LOCUS：审计 paired multimodal sequence 对齐，随后扫描 video tokens、text tokens、full sequence 与层位置；停止 final-token alpha/head 扩张。 |
| 63 | 2026-08-18 | audit | H1.14 对齐审计：48/48 pairs 的 input IDs、512 video-token positions、video grid 和 pixel shapes 全部一致；序列长度固定 578。 |
| 64 | 2026-08-18 | protocol | 预注册 H1.14a：前 24 groups 做 L12/L19/L27 residual token-locus screen，后 24 完全保留；full-sequence 为正对照。 |
| 65 | 2026-08-18 | inner-loop | H1.14a 完成 24/24、288 patches、零失败；三层 full-sequence 均 100% 复现 transient reference。 |
| 66 | 2026-08-18 | discovery | video/post-text damages 随层变化为 L12 11/2、L19 2/5、L27 0/10，生成 video-to-text residual handoff 候选机制。 |
| 67 | 2026-08-18 | audit | 预注册排序选中 L12 full-sequence，但该条件是 reachability 正对照而非局部机制；确认目标冻结为 held-out video-vs-text crossover。 |
| 68 | 2026-08-18 | outer-loop | 方向 DEEPEN：仅在 binding_0024-0047 上确认 L12 video dominance、L27 text dominance、difference-in-differences 和层序 handoff。 |
| 69 | 2026-08-18 | protocol | 预注册 H1.14b：后 24 groups，L12 video dominance、L27 text dominance、paired crossover 和 full-sequence reachability 四端点。 |
| 70 | 2026-08-18 | confirmation | H1.14b 四端点全部通过：L12 video-text=0.33333, CI=[0.125,0.54167]；L27 text-video=0.29167, CI=[0.125,0.5]。 |
| 71 | 2026-08-18 | confirmation | held-out crossover=0.625, CI=[0.29167,0.95833]；full-sequence 三层 transient agreement=1.0，解析与类别多样性审计通过。 |
| 72 | 2026-08-18 | mechanism | damage 序列 video 9→1→0、post-text 1→3→7，严格确认 L12 visual pointer maintenance → L19 handoff/access → L27 textual answer formation。 |
| 73 | 2026-08-18 | outer-loop | 方向 BROADEN-MODEL：用 Qwen3-VL 2B/32B 检验 handoff 的尺度规律，并解释 2B pointer-use 不稳定。 |
| 74 | 2026-08-18 | protocol | 预注册 H1.15：Qwen3-VL 2B/32B 先做 48 组配对行为门槛，仅合格模型进入固定相对深度 residual handoff 实验。 |
| 75 | 2026-08-18 | scale | Qwen3-2B attribute `24/48→10/48`，14 个退化、0 修复、双侧 `p=0.000122`；解析完整，判定为低 ceiling 加负 paired gain。 |
| 76 | 2026-08-18 | scale | Qwen3-32B attribute `14/48→48/48`，34 个修复、0 退化、双侧 `p=1.16e-10`；所有行为门槛通过。 |
| 77 | 2026-08-18 | audit | 四臂 group/label/prompt 完全配对，32B 两臂均 96/96、零失败；尺度 interaction=`1.0`、CI=`[1,1]`，48 组逐组贡献均为 +1。 |
| 78 | 2026-08-18 | outer-loop | H1.15 Phase A 支持规模诱导的 pointer-use 定性分叉，但不证明 2B 缺少 handoff；按协议仅对 32B 的 L28/L44/L63 做 residual screen。 |
| 79 | 2026-08-18 | engineering | H1.15b 首次运行因旧 runner 硬编码 Qwen2.5 的 512 video tokens 而在所有干预前停止；Qwen3 实际为 392，零 checkpoint，该次标为工程无效。 |
| 80 | 2026-08-18 | inner-loop | 修复 model-specific token 假设后，32B screen 完成 24/24、216 patches、零失败；三层 full-sequence 均与 transient reference 100% 一致。 |
| 81 | 2026-08-18 | discovery | L28/L44/L63 的 video damages=`18/18/0`、post-text damages=`0/0/18`；crossover=`1.5`、screen CI=`[1.1667,1.8333]`。 |
| 82 | 2026-08-18 | mechanism | 32B screen 支持 video-to-text handoff，但呈 early/middle plateau→terminal handoff，而非 7B 的严格渐变；符号门槛通过，解锁后 24 组确认。 |
| 83 | 2026-08-18 | confirmation | Qwen3-32B held-out 完成 24/24、216 patches、零失败；L28/L44/L63 video damages=`16/16/0`、post-text=`0/0/16`。 |
| 84 | 2026-08-18 | confirmation | early video dominance=`0.6667`、late text dominance=`0.6667`、crossover=`1.3333`，三者 CI 下界分别为 `0.4583/0.4583/0.9167`，四端点全通过。 |
| 85 | 2026-08-18 | audit | L28/L44 video-only 与 L63 post-text-only patch 各自对 held-out 24/24 精确复现 transient 答案；不是均值扰动或答案塌缩。 |
| 86 | 2026-08-18 | outer-loop | 跨模型 handoff 正式确认；通用部分是 video→text residual transfer，非通用部分是拓扑：7B 渐进，32B 阶跃。下一步在新确认 seed 前先定位 L44-L63 边界。 |
| 87 | 2026-08-18 | protocol | 预注册 H1.16：仅在前 24 discovery groups 等距扫描 L48/L52/L56/L60，并与固定 L44/L63 anchors 合并；所选边界必须新 seed 确认。 |
| 88 | 2026-08-18 | inner-loop | H1.16 完成 24/24、288 patches、零失败；L44/L48/L52/L56/L60/L63 的 video harm=`.75/.75/0/0/0/0`，text harm=`0/.083/.75/.75/.75/.75`。 |
| 89 | 2026-08-18 | discovery | candidate boundary=`(L48,L52]`；dominance change=`1.4167`、CI=`[1.0417,1.75]`，video/text harm 分别单调不增/不减。 |
| 90 | 2026-08-18 | mechanism | L48 是唯一弱 hybrid 层；L52 起 video patch 完全无效、text patch 24/24 精确复制 transient，并保持到 L63。方向：新 seed 确认冻结的 L48/L52。 |
| 91 | 2026-08-18 | protocol | 预注册 H1.16b：全新 seed 20260915、48 groups，先过 32B 行为门槛，再冻结只测 L48/L52；五个 residual 端点必须全过。 |
| 92 | 2026-08-18 | behavior | 新 seed attribute=`12/48→48/48`，36 repairs、0 regressions、双侧 `p=2.91e-11`、解析 100%，行为门槛完整复现。 |
| 93 | 2026-08-18 | confirmation | L48 video dominance=`0.6458`、L52 text dominance=`0.75`、switch=`1.3958`，CI 下界 `.5/.625/1.1458`；三项与 full reachability 通过。 |
| 94 | 2026-08-18 | falsification | exact transfer=`43/48=.8958`，低于预注册 `.90` 一个样本；all-confirmatory=False，不能把边界写成全端点确认。 |
| 95 | 2026-08-18 | discovery | 5 个失败均为 persistent yellow / transient orange；L48 只 patch video 或 text 都输出 gray，full patch 与 L52 text patch 恢复 orange。 |
| 96 | 2026-08-18 | outer-loop | dominance ownership switch 被独立强复制，但 L48 独立可转移状态假设被拒绝；新机制候选为 handoff 层的跨区域 coherence transition。 |
| 97 | 2026-08-18 | protocol | 预注册 H1.17：冻结 H1.16b 的 48 组与 5 个 gray case，在 L48 比较 prefix-only、video-only、text-only 和 joint video+downstream patch；五项判据必须全过。 |
| 98 | 2026-08-18 | inner-loop | H1.17 完成 48/48、零失败。prefix-only 保持 persistent `48/48` 且无 off-palette；pre-video 残差最大差为 `0`，区域划分有效。 |
| 99 | 2026-08-18 | confirmation | joint patch 对 transient 精确一致 `48/48`，最佳 partial 为 `43/48`；paired gain=`0.10417`，100k bootstrap CI=`[0.02083,0.1875]`。 |
| 100 | 2026-08-18 | mechanism | 预先冻结的 5 个 gray case 在 joint patch 下全部恢复 transient orange，证明异常由 L48 donor video 与 recipient downstream text 的状态不相容引起，而不是任一局部状态单独编码 gray。 |
| 101 | 2026-08-18 | outer-loop | H1.17 五端点全过，确认 L48 handoff 的跨区域 coherence requirement。方向 DEEPEN：用独立且颜色关系平衡的数据检验该机制是否超越 yellow→orange 特例。 |
| 102 | 2026-08-18 | protocol | 预注册 H1.17b：新 seed 20260918，60 组覆盖全部 30 个有向 target→distractor 颜色关系各两次；行为门槛、机制激发门槛与五项端点分离。 |
| 103 | 2026-08-18 | data | 新生成模式审计通过：六种 target/distractor 各 10 次，30 个有向关系各 2 次，target ID 与末帧左右均 30/30；60/60 paired prompt/label 和前四帧逐像素一致。 |
| 104 | 2026-08-18 | behavior | 32B attribute `9/60→60/60`，51 repairs、0 regressions、双侧 exact `p=8.88e-16`、两臂解析 100%；行为门槛强通过。 |
| 105 | 2026-08-18 | confirmation | 14 组两个 partial 都不能复现 transient，覆盖 5 种 target 和 10 个有向关系；interpretability gate 通过。joint=`60/60`，best partial=`46/60`，gain=`.23333`、CI=`[.13333,.35]`。 |
| 106 | 2026-08-18 | mechanism | joint 修复 14/14 incompatibilities；prefix 保持 persistent 60/60 且 residual max diff=0。5 个 gray 组跨 red→green、orange→green、green→orange，排除 yellow→orange 特例。 |
| 107 | 2026-08-18 | outer-loop | H1.17b 两门槛和五端点全过，确认颜色关系普适的 L48 cross-region coherence requirement。方向 BROADEN：转入真实 Web 视频外部效度与可修复性。 |
| 108 | 2026-08-18 | literature/data | TOC-Bench 官方资源现已发布：2,323 QA、1,951 videos、10 dimensions；GitHub 与 Hugging Face 数据页均核验可用，旧“未发布”状态作废。 |
| 109 | 2026-08-18 | engineering | TOC-Bench 全量下载在 9/1,951 videos 后中断：官方域名路由不可达，镜像发生读取超时；20 MB partial 保留以便续传，不将网络失败误记为数据缺失。 |
| 110 | 2026-08-18 | outer-loop | H5.1 先使用已完整验证的 NarrativeTrack；冻结 100 个唯一视频和原序/逆序帧数组，检验 L48→L52 handoff 是否迁移到真实视频。TOC-Bench 镜像恢复后作为第二外部集。 |
| 111 | 2026-08-18 | protocol | 预注册 H5.1：100 个唯一 NarrativeTrack 视频，binary/MC×5 dimensions 各 10；16 帧原序 donor→精确逆序 recipient，冻结 L48/L52 video/text/joint。 |
| 112 | 2026-08-18 | execution | 100/100 groups、零失败、两臂解析 100%、layout 全对齐、hook 全为一次；27 个答案对逆序敏感，覆盖 5 dimensions 和两种格式，全部执行门槛通过。 |
| 113 | 2026-08-18 | behavior | 原序 `52/100`、逆序按原标签 `51/100`，但 27% 答案翻转（11 correct→wrong、10 wrong→correct、6 wrong→wrong）；accuracy delta=-.01、CI=[-.10,.08] 掩盖 instability=.27、CI=[.18,.36]。 |
| 114 | 2026-08-18 | falsification | L48 video/text 原序恢复率=`3/27` vs `23/27`，video-minus-text=`-.7407`、CI=[-.8889,-.5556]，方向与受控预测相反；same-layer transfer 严格失败。 |
| 115 | 2026-08-18 | partial-confirmation | L52 text/video=`26/27` vs `0/27`，text dominance=`.9630`、CI=[.8889,1]；cross-layer=.2222、CI=[.0370,.4074] 但未达预注册 .30。joint 两层均 27/27，prefix diff=0。 |
| 116 | 2026-08-18 | discovery | L48 有 4 组两个 partial 均保持逆序答案而 joint 恢复原序，跨 4 dimensions 和 binary/MC；joint-best-partial=.1481、CI=[.0370,.2963]，real-video coherence 候选。 |
| 117 | 2026-08-18 | outer-loop | 固定层边界不迁移，真实视频在 L48 前已进入 text；coherence 可能比绝对边界更通用。方向 DEEPEN：旧 100 仅做早层 discovery，新唯一视频确认 shifted boundary 与 coherence。 |
| 118 | 2026-08-18 | protocol | 预注册 H5.2：固定 H5.1 的 27 个 reversal-sensitive 组，扫描 L0/4/8/12/16/24/32/40/44 video/text，复用 L48 anchor；只做 discovery，冻结强/弱边界选择规则。 |
| 119 | 2026-08-18 | execution | H5.2 完成 27/27、540 interventions、零失败、解析 100%；QA identity、16 帧哈希、layout、shape 与单次 hook 全部通过。 |
| 120 | 2026-08-18 | discovery | video-minus-text 从 L40 `.7778` 降到 L44 `0`、L48 `-.7407`；相邻 decline 分别 `.7778`（CI `[.5556,1]`）和 `.7407`（CI `[.4815,1]`），定位 L40-L48 的 sharp natural-video transition。 |
| 121 | 2026-08-18 | falsification | H5.2 冻结 L0 joint reachability 仅 `17/27=.6296`，低于 `.95`；L44 joint 为 `27/27`。按协议 selected `(L40,L44]` 只能标 weak 且 non-actionable，不能进入确认。 |
| 122 | 2026-08-18 | protocol | 源码显示 Qwen3-VL 在语言层 0/1/2 输出后依次加入三组 deepstack visual states；预注册 H5.2a，仅新增 L1/L2/L3 joint 并复用 L0，检验 post-hook recipient reinjection 解释。 |
| 123 | 2026-08-18 | confirmation | H5.2a 完成 27/27、81 interventions、零失败；joint 原序恢复率 L0→L3 为 `17→21→25→27/27`，严格不降，L3 达 100%。 |
| 124 | 2026-08-18 | mechanism | L3-L0 gain=`.37037`、CI `[.18519,.55556]`，三项端点全过：early residual patch 的因果语义受后续 multimodal reinjection 影响。H5.2 仍严格失败；下一步在新视频确认 architecture-aware L40/L44/L48 曲线。 |
| 125 | 2026-08-18 | protocol | 预注册 H5.3：排除 H5.1 全部视频后按 seed 20260924 新取 100 个唯一视频；冻结 L40/L44/L48 video/text/joint 与 post-DeepStack L3 joint，分别确认 handoff 与 L44 coherence。 |
| 126 | 2026-08-18 | execution | H5.3 完成 100/100 新视频、与 H5.1 overlap=0；24 个 reversal-sensitive 覆盖全部 5 dimensions 和 binary/MC，240 interventions 零失败，所有解析/layout/shape/hook 门槛通过。 |
| 127 | 2026-08-18 | behavior | 新集原序准确率 `.62`、逆序按原标签 `.58`，delta=`-.04`、CI `[-.13,.05]`；答案 instability=`.24`、CI `[.16,.33]`，再次显示 aggregate accuracy 掩盖大量输出翻转。 |
| 128 | 2026-08-18 | confirmation | L40 video dominance=`.75`、CI `[.5833,.9167]`；L48 text dominance=`.75`、CI `[.5417,.9167]`；switch=`1.5`、CI `[1.1667,1.7917]`，L3/L40/L44/L48 joint 均 24/24，handoff 四端点全过。 |
| 129 | 2026-08-18 | confirmation | L44 有 8 个 neither-partial-but-joint 组，跨 4 dimensions 和两种格式；joint-best-partial=`.3333`、CI `[.1667,.5417]`，真实视频 coherence 三端点独立确认。 |
| 130 | 2026-08-18 | falsification/outer-loop | secondary exact-hybrid 严格失败：L44 dominance=`-.20833`，比冻结下界 `-.20` 多一个样本。主张收缩为 variable transition zone；方向 BROADEN 到本地 Qwen3-VL-8B-Instruct 的架构相对层复验。 |
| 131 | 2026-08-18 | protocol | 预注册 H5.4：固定 H5.3 的 100 个视频，用 8B L22/L25/L27 对齐 32B L40/L44/L48 的相对深度；行为门槛后确认 handoff 与 L25 coherence。 |
| 132 | 2026-08-18 | execution | 8B 完成 100/100 baselines、23 个 reversal-sensitive、230 interventions、零失败；覆盖 5 dimensions 和 binary/MC，frame hash/layout/shape/hook/parse 全部通过。 |
| 133 | 2026-08-18 | behavior | 8B 原序准确率 `.63`、逆序按原标签 `.52`，delta=`-.11`、CI `[-.20,-.02]`；instability=`.23`、CI `[.15,.31]`，行为激发充分。 |
| 134 | 2026-08-18 | falsification | relative-depth transfer 拒绝：L22 video-minus-text=`-.9130`、CI `[-1,-.7826]`，L27 text dominance=`.9565`，但 L22→L27 switch 仅 `.0435`、CI `[0,.1304]`。joint 四层均 23/23。 |
| 135 | 2026-08-18 | falsification | L25 text-only 已恢复 23/23，best partial=joint=23/23，incompatibility=0、coherence gain=0；32B transition-zone coherence 不在相对深度迁移到 8B。 |
| 136 | 2026-08-18 | cross-model/outer-loop | 8B/32B instability 接近 `.23/.24`，但敏感组仅共享 11、Jaccard=`.3056`；原序/逆序答案一致率 `.75/.77`。方向 DEEPEN：旧 8B-sensitive 仅做更早层 discovery，再用 H5.1 视频独立确认。 |
| 137 | 2026-08-18 | protocol | 预注册 H5.5：固定 23 个 8B-sensitive 组，扫描 post-DeepStack L4/7/10/13/16/19 的 video/text/joint，并复用 L22 anchor；冻结 boundary 与 coherence 选择规则。 |
| 138 | 2026-08-18 | execution | H5.5 完成 23/23、414 interventions、零失败；所有层 joint=23/23，frame hash、identity、layout、shape、hook 和 parse 全部通过。 |
| 139 | 2026-08-18 | discovery | dominance 在 L4-L13 保持 `.91-.96` video plateau，L16=`-.0435`、L19=`-.5652`、L22=`-.9130`；规则选 `(L13,L16]` weak，decline=`.9565`、CI `[.6957,1.2174]`。 |
| 140 | 2026-08-18 | discovery | L16 coherence 峰：12 个 neither-partial-but-joint，跨 4 dimensions 和 binary/MC；joint-best-partial=`.5217`、CI `[.3043,.7391]`。L19 仍有 7 个，L22 降为 0。 |
| 141 | 2026-08-18 | outer-loop | 8B handoff/coherence 均比 32B 更早，形成 scale-dependent transition timing 候选。方向 CONFIRM：在独立 H5.1 视频冻结 L13/L16/L19 与 post-DeepStack joint control。 |
| 142 | 2026-08-18 | protocol | 预注册 H5.6：使用从未被 8B 测试且与 H5.3-H5.5 零重叠的 H5.1 100 视频，冻结 L13/L16/L19 与 post-DeepStack L3 joint，独立确认 handoff、L16 coherence 与两尺度拓扑。 |
| 143 | 2026-08-18 | execution | H5.6 完成 100/100 baselines、21 个 reversal-sensitive、210 interventions、零失败；覆盖全部 5 dimensions 和 binary/MC，frame hash、identity、layout、shape、hook、parse 与 discovery-overlap 门槛全过。 |
| 144 | 2026-08-18 | behavior | 8B 在独立集上原序/逆序准确率 `.48/.49`，delta=`.01`、CI `[-.07,.09]`，但 instability=`.21`、CI `[.13,.29]`；再次说明 aggregate accuracy 对个体时间顺序翻转不敏感。 |
| 145 | 2026-08-18 | confirmation | handoff 四端点全过：L13 video dominance=`.6667`、CI `[.4286,.9048]`；L19 text dominance=`.7143`、CI `[.4762,.9048]`；switch=`1.3810`、CI `[.9048,1.7619]`；四层 joint 均 21/21。 |
| 146 | 2026-08-18 | confirmation | L16 coherence 三端点全过：11 个 neither-partial-but-joint 组覆盖 5 dimensions 与两种格式，gain=`.5238`、CI `[.3333,.7143]`；secondary hybrid 也通过，D=`.0952`。 |
| 147 | 2026-08-18 | synthesis/outer-loop | 8B L13/L16/L19 与 32B L40/L44/L48 均有独立确认，较大模型的交接在绝对和相对深度上更晚。当前仅为 two-scale association；方向 BROADEN：用本地 Qwen3-VL-2B 做全深度 discovery，再独立确认以检验单调尺度拓扑。 |
| 148 | 2026-08-18 | protocol | 预注册 H5.7：在固定 H5.3 100 视频上首次运行 Qwen3-VL-2B，扫描 post-DeepStack L3 到末层 L27 的九个 video/text/joint 层位；冻结 strong/weak boundary、coherence 与 scale-direction 规则。 |
| 149 | 2026-08-18 | execution | H5.7 完成 100/100 baselines、24 个 reversal-sensitive、648 interventions、零失败；覆盖 5 dimensions 和 binary/MC，27 个条件各 24 行，hash/identity/layout/shape/hook/parse/joint 全过。 |
| 150 | 2026-08-18 | behavior | 2B 原序/逆序准确率 `.50/.45`，delta=`-.05`、CI `[-.13,.03]`；instability=`.24`、CI `[.16,.33]`，行为激发充分。 |
| 151 | 2026-08-18 | discovery | 2B dominance 为 L3/6/9=`.875`、L12=`0`、L15=`-.875`，之后趋近 `-1`；冻结相邻规则选 `(L9,L12]` weak，decline=`.875`、CI `[.625,1.125]`，完整符号 switch 跨 L9-L15。 |
| 152 | 2026-08-18 | discovery | L12 coherence 被选中：10 个 neither-partial-but-joint 组覆盖 4 dimensions 与两种格式，gain=`.4167`、CI `[.2083,.625]`；所有层 joint 均为 24/24。 |
| 153 | 2026-08-18 | falsification/outer-loop | 简单单调尺度预测严格失败：2B first-text fraction=`15/28=.5357`，略深于 8B `19/36=.5278`；coherence fraction 则略浅 `.4286<.4444`。候选改为 2B≈8B、32B 延后的非线性/阈值拓扑；方向 CONFIRM H5.8 L9/L12/L15。 |
| 154 | 2026-08-18 | protocol | 预注册 H5.8：在从未用于 2B 的 H5.1 100 视频冻结 L9/L12/L15 与 L3 joint，确认 2B handoff/coherence；三规模端点冻结为 2B-8B 三阶段差均≤.05、32B 三阶段均延后≥.15。 |
| 155 | 2026-08-18 | execution | H5.8 完成 100/100 baselines、20 个 reversal-sensitive、200 interventions、零失败；覆盖 5 dimensions 和 binary/MC，10 条件各 20 行，hash/identity/layout/shape/hook/parse/discovery-overlap 全过。 |
| 156 | 2026-08-18 | behavior | 独立集 2B 原序/逆序准确率 `.42/.44`，delta=`.02`、CI `[-.05,.09]`；instability=`.20`、CI `[.12,.28]`，行为门槛通过。 |
| 157 | 2026-08-18 | confirmation | 2B handoff 四端点全过：L9 video dominance=`.90`、CI `[.75,1]`；L15 text dominance=`.90`、CI `[.75,1]`；switch=`1.80`、CI `[1.60,1.95]`；四层 joint 均 20/20。 |
| 158 | 2026-08-18 | confirmation | L12 coherence 三端点全过：5 个 neither-partial-but-joint 组覆盖 4 dimensions 与两种格式，gain=`.25`、CI `[.10,.45]`；secondary hybrid 在包含端点的 `.20` 通过。 |
| 159 | 2026-08-18 | synthesis/outer-loop | 三规模预注册结构全过：2B-8B video/coherence/text 相对深度差 `.0397/.0159/.0079`，32B 延后 `.2639/.2431/.2143`。确认 Qwen3 family/task 内的 low-scale plateau→32B shift；方向 BROADEN 到 Qwen2.5-VL-7B 跨代扫描。 |
| 160 | 2026-08-18 | protocol | 预注册 H5.9：固定 H5.3 100 视频，Qwen2.5-VL-7B 扫描 L0/3/.../27 的 video/text/joint；冻结 boundary、coherence 与跨代候选规则，H5.1 保留给 H5.10。 |
| 161 | 2026-08-18 | execution | H5.9 以四个互斥 QA 分片完成 100/100 baselines、22 个 reversal-sensitive、660 interventions、零失败；30 条件各 22 行，hash/identity/layout/shape/hook/parse/joint 全过，最终单进程重建完整聚合。 |
| 162 | 2026-08-18 | behavior | Qwen2.5-7B 原序/逆序准确率 `.52/.57`，delta=`.05`、CI `[-.03,.14]`；instability=`.22`、CI `[.14,.30]`，覆盖 5 dimensions 与 binary/MC。 |
| 163 | 2026-08-18 | discovery | dominance 从 L0=`1`、L3-L12=`.77-.82`，经 L15=`0` 到 L18=`-.7273`、L27=`-1`，严格单调不升；规则选 `(L12,L15]` weak，完整 sign switch 跨 L12-L18。 |
| 164 | 2026-08-18 | discovery | L15 coherence 被选中：9 个 neither-partial-but-joint 组覆盖 4 dimensions 与两种格式，gain=`.4091`、CI `[.2273,.6364]`；所有层 joint 均 22/22。 |
| 165 | 2026-08-18 | synthesis/outer-loop | Qwen2.5 的 video/coherence/text fractions=`.4286/.5357/.6429`，比 Qwen3-8B 更晚，但机制序列一致且 L0 完全可达。生成跨代 mechanism-form invariance、topology non-invariance 候选；方向 CONFIRM H5.10 L12/L15/L18。 |
| 166 | 2026-08-18 | protocol | 预注册 H5.10：H5.1 100 视频上冻结 Qwen2.5 L12/L15/L18 与 L0 joint；确认 handoff/coherence，并要求相对 Qwen3-8B 三阶段偏移均≥.05 才确认 topology non-invariance。 |
| 167 | 2026-08-18 | execution | 四分片运行中，外部作业在 GPU4-7 各增加约 4GB 后，三个长视频 QA 因显存不足未写 checkpoint；其余 97 完整保留，三项按原条件在独占 GPU1 重试，最终 100/100、210 interventions、零失败。 |
| 168 | 2026-08-18 | behavior | Qwen2.5 独立集原序/逆序准确率 `.52/.50`，delta=`-.02`、CI `[-.10,.06]`；instability=`.21`、CI `[.13,.29]`，覆盖 5 dimensions 与 binary/MC。 |
| 169 | 2026-08-18 | confirmation | handoff 四端点全过：L12 video dominance=`.6190`、CI `[.4286,.8095]`；L18 text dominance=`.9048`、CI `[.7619,1]`；switch=`1.5238`、CI `[1.2857,1.7619]`；四层 joint 均 21/21。 |
| 170 | 2026-08-18 | confirmation | L15 coherence 三端点全过：6 个 neither-partial-but-joint 组覆盖 4 dimensions 与两种格式，gain=`.2857`、CI `[.0952,.4762]`；secondary hybrid D=`-.0952` 通过。 |
| 171 | 2026-08-18 | synthesis/outer-loop | 跨代端点全过：Qwen2.5 相对 Qwen3-8B 的 video/coherence/text 深度偏移 `.0675/.0913/.1151`。确认 mechanism-form invariance 与 topology non-invariance；转入论文图表与第二外部数据/非 Qwen 架构优先级。 |
| 172 | 2026-08-18 | figure | 生成论文主结果三联图 `Summary/figures/fig_handoff_topology.{pdf,png}`：确认阶段相对深度、handoff dominance CI、coherence gain CI 与 incompatible n；保存可复现脚本和 caption，完成视觉与字体嵌入检查。 |
