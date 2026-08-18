# Research Findings

## Research Question

视频语言模型是否通过内容无关的“时间实体索引”维持跨帧身份，并以阶段化电路将身份绑定到位置、属性和事件角色？

## Current Understanding

当前最有希望的论文故事不是再次证明 VideoLM 存在早期跨帧交互和中层视频-文本融合，而是解释模型如何解决更具体、更困难的动态绑定问题。图像 VLM 已被发现使用空间索引完成对象-属性绑定；视频模型则必须在遮挡、交叉、相机运动和状态变化中持续更新索引。2026 年的新基准已经证明“时间对象一致性”是现实缺陷，但尚未给出可干预的内部机制解释。

项目现有框架已经具备 RSA、逐头 CMA、activation patching、干预和 PCA，但实验设计需要先修复提示词泄漏，并加入严格负对照和 held-out 验证。旧输出显示 Qwen2.5-VL-7B 与早期 Qwen3-VL 配置可以产生非零干预翻转率；这些数值尚不能支持机制结论，因为数据、模型路径和对照均未达到论文标准。

## Key Results

- H0 支持本地 Qwen3-VL-2B Instruct/Thinking 的运行稳定性，但不支持二者能力排序。
- H0 的 raw Thinking 61.9% 是无效估计：仅 6/42 reasoning 闭合，严格解析只有 5/42 可判定最终答案。
- legacy temporal-order 的 12 个标签全部为 `no`，证明原数据的总准确率不能用于机制研究。
- temporal-binding-v2 的 Qwen3-VL-2B pilot 为 15/32；位置任务恒定输出 `right`，严格 intervention 为 0/5，没有因果绑定证据。
- 2B mention-token RSA 仍可解码 target ID (r=0.200, layer 5) 和 attribute (r=0.364, layer 5)，表明“表示中存在信息”与“模型使用信息完成任务”发生分离。
- 同样本 Qwen2.5-VL-7B 为 19/32，比 2B 高 12.5pt，但配对 exact p≈0.29；这是容量信号而非确定结论。
- 7B exploratory CMA 峰值呈 retrieval L12 → selection L19 → feature L27 的顺序；2B 没有稳定阶段顺序。这是当前最值得验证的机制候选。
- 7B strict intervention 为 2/7，且只发生 left→right，显示答案方向偏置仍可能伪装成机制效果。
- easy observability 条件没有提高 7B（仍为 19/32），2B 反而降至 9/32；当前数据尚未建立可靠视觉 ceiling。
- persistent-marker ceiling 中 7B 达到 29/32（attribute 16/16），2B 为 22/32。视觉 cue 与任务本身可被识别，marker 消失后的身份维持成为主要候选瓶颈。
- 同 seed 配对中，persistent marker 对两个模型都带来 +7/32，且 persistent-only=7、transient-only=0（exact p=0.0156）。
- 配对提升全部来自 attribute binding：2B 1→8/16、7B 9→16/16；spatial correctness 完全不变。这支持 identity-to-feature retrieval 与 spatial selection 的功能分离。
- prompt-matched replication 确认 7B attribute 从 8/16 提升到 15/16（persistent-only=7、transient-only=0、p=0.0156）；提示词差异不是该效应的解释。
- 同一 replication 中 2B 从 8/16 降到 4/16，说明持续身份指针的有效利用可能存在容量/训练门槛，而非普遍的视觉显著性收益。
- 两模型在 prompt-matched 两臂的 spatial 都恒定输出 `right` 并保持 8/16，进一步支持 feature binding 与 spatial selection 分离。
- H1.6 prompt-matched CMA 再次复现 7B attribute 8/16→15/16，而 spatial 维持 8/16；行为效应与 H1.5 完全一致。
- persistent 条件的最大 CMA 改变出现在 `temporal_id_selection`：均值 -0.00285→0.01115、正效应头 28.1%→68.8%、top-8 均值 0.0124→0.0469，候选峰为 L19H23=0.1510。
- `feature_retrieval` 只有较弱整体改变（均值 -0.00155→0.00187），但 persistent 条件的层均值在 L27 达峰。这生成了“中层身份选择门控→晚层特征读取”的两阶段候选机制，而不是预注册的单纯 feature-head 增益。
- transient/persistent 的 selection 与 feature top-8 头集合 Jaccard 都仅 0.067，提示条件依赖路由或筛查噪声；独立 seed 和随机/错配 donor 对照前不能称为稳定电路。
- NarrativeTrack 已完整获取并验证：1,006 QA、406 videos、SHA-256 与官方元数据一致、406/406 可由 PyAV 解码首帧。
- H5.0 真实视频 smoke 在修复 torchvision 长视频解码失败后达到 20/20 完成和 20/20 可解析；Qwen2.5-VL-7B 为 7/20（35%），未超过混合题型的 37.5% 随机选择期望。
- H5.0 中 action-change 与 ambiguity 均为 0/4，而 scene/existence 各 3/4；real distractor 4/16、synthetic 3/4。这与身份绑定/shortcut 假设方向一致，但样本极小且不平衡，只用于设计后续验证。
- H1.7 held-out seed 完整复现 7B 行为效应：attribute `11/24→23/24`，persistent-only=12、transient-only=0、exact `p=0.000488`；spatial 保持 `12/24→12/24`，两臂仍全部输出 `right`。
- 预注册的 L19H23 selection 端点通过：persistent-minus-transient=`0.17969`，95% paired-bootstrap CI `[0.14844, 0.21094]`，确认网格排名第 1。L19 层均值差=`0.04557`，CI `[0.02995, 0.06152]`。
- L19H23 并非 right-bias 单向效应：原答案 left 的差值为 `0.17188`（11 positive, 1 zero），原答案 right 为 `0.18750`（12/12 positive），两侧置信区间均高于零。
- discovery→confirmation 的 selection 排名相关 `rho=0.664`，top-8 overlap=4、Jaccard=0.333；稳定性明显高于 H1.6 的跨条件比较。
- selection 全网格差值 CI 跨零，说明效应稀疏集中于 L19 邻域，而非全层普遍增益。L27 feature 差值 `0.00944` 的 CI `[-0.00391, 0.02116]` 也跨零，因此“晚层 feature readout”没有在 held-out set 得到确认，应从主结论撤回。
- H1.8 的五个预注册特异性端点全部通过。L19H23 相对三个 discovery-bottom heads 的优势为 `0.16840`（CI `[0.13542, 0.20139]`），相对三个固定随机 heads 的优势为 `0.13889`（CI `[0.10590, 0.17274]`）。
- L19H23 的匹配正向与反向迁移分别为 `0.22917` 和 `0.20833`，且两个原答案方向的 CI 都高于零，支持双向而非 right-bias 驱动的因果效应。
- 跨无关视频但目标标签相同的 donor 仍产生 `0.20833` 的迁移，而相反标签 donor 仅为 `0.03385`；二者差值 `0.17448`（CI `[0.13281, 0.21615]`）。这支持 L19H23 携带内容可泛化、由语义目标决定的身份选择信号。
- H1.7-H1.8 目前建立的是 held-out、逐样本、带头部和 donor 对照的 logit-level circuit evidence；尚未证明单头状态移植足以改变自由生成回答。
- H1.9 的 generation-level confirmatory endpoints 全部失败。L19H23 直接替换（`alpha=1`）将 transient attribute 从 `11/24` 提至 `14/24`，产生 3 repairs、0 regressions，但 one-sided exact `p=0.125`；相对六个控制头的差值为 `0.0625`，CI `[0, 0.125]`。
- H1.9 的 matched-minus-opposite donor 净准确率差为 `0.125`，CI `[0, 0.25]`，同样未通过确认；same-selection shuffled donor 也产生 3 repairs、0 regressions，只能保留为语义选择信号的弱提示。
- 三个控制头 L19H0、L19H15、L19H19 在 `alpha=1` 下各复现同样的 3 repairs，说明属性自由生成中的可用选择状态可能跨头冗余，不能把生成修复归因于 L19H23 单头。
- 预先声明的探索性 `alpha=4` 得到 5 repairs、0 regressions、`11/24→16/24`，one-sided exact `p=0.03125`；修复覆盖 green→purple 与 purple→green，未发生单色塌缩。由于 `alpha=2` 为零变化且 alpha=4 未配同强度控制头，这只是新的 held-out 复验假设。
- H1.10 在独立 seed、48 组上第三次确认 persistent-pointer 行为差距：attribute `25/48→45/48`，persistent-only=20、transient-only=0、two-sided exact `p=1.91e-6`；spatial 仍为 `24/48→24/48` 且两臂全部输出 `right`。
- 冻结的 L19H23 `alpha=4` 生成干预通过复制端点：`25/48→37/48`，修复 12/23 个 baseline 错误、0 regressions、one-sided exact `p=0.000244`，恢复了 persistent ceiling gap 的 60%。
- L19H23 相对六个同强度控制头的平均优势为 `0.12847`（CI `[0.04861, 0.21875]`）；matched 相对 opposite-selection donor 的优势为 `0.39583`（CI `[0.27083, 0.54167]`）。opposite donor 导致 8 regressions、仅 1 repair，表明激活方向携带可破坏行为的语义内容，而非只增加通用激活幅度。
- matched donor 有 12 repairs，而 same-selection shuffled donor 仅 2 repairs；属性生成修复需要与当前视频内容/实体匹配的状态，不能由抽象 left/right 选择标签完全替代。这与 H1.8 selection-logit 上的 content-general transfer 形成 query-dependent code granularity 候选。
- 预注册的 control-mean 端点通过，但 strongest-control guardrail 失败：固定随机头 L19H15 产生 15 repairs、0 regressions，强于 L19H23；candidate-minus-H15=`-0.0625`，CI `[-0.14583, 0]`。因此证据支持 L19 层多头生成修复，不支持 L19H23 是唯一或最强 behavioral head。
- H1.11 在交叉 seed 上确认 L19H15 的生成作用：attribute `11/24→20/24`，9 repairs、0 regressions、one-sided exact `p=0.00195`；相对同样本 H23 alpha=4 的净正确率优势为 `0.16667`（CI `[0.04167, 0.33333]`）。
- H15 matched-minus-opposite donor 为 `0.41667`（CI `[0.20833, 0.625]`）；same-selection donor 保留 6/9 repairs，而 opposite donor 为 0 repairs、1 regression，跨 seed 支持其语义和内容依赖性。
- 同一 H1.7 set 上 selection-logit marker contrast 是 H23=`0.17969`、H15=`0.08333`，但 attribute-generation repair 是 H15=`9`、H23=`5`。这种稳定交叉支持 L19 内部存在 query/readout-dependent functional specialization，而不是用单一“最重要头”解释全部绑定行为。
- H1.12 的 generation-level necessity 全部为 null：在 45/48 正确的 persistent baseline 上，将 H15、H23、H15+H23 或五个控制头直接替换为 matched transient 状态，所有八个条件都产生 0 damages、0 repairs、100% parse。
- 因此 H1.10-H1.11 证明的是 amplified semantic sufficiency 和可操纵 access directions，不是 H15/H23 自然强度的必要性。双头 null 可能来自 L19 内更广泛的冗余、下游 margin 吸收，或自然行为差异并不集中在最后 prompt token；必须通过固定 head-set/整层替换区分。
- H1.13 排除了简单的 L19-head redundancy 解释：pair、H1.7 scanned8、固定 random8、L19 full32、L18 full32、L20 full32 六个 direct reverse 条件全部保持 `45/48`，均为 0 damages、0 repairs、100% parse。
- 因而最后 prompt token 的 attention-output state 是可经 alpha=4 放大实现 repair 的控制接口，但不是由自然强度 persistent→transient 替换可识别出的必要 memory locus。后续必须转向 video-token、其他文本 token 或全序列 patching，而不是继续增加最后 token 的 heads/alpha。
- H1.14 token alignment audit 在 48/48 pairs 上通过：序列均为 578 tokens，其中 512 个 video tokens；input IDs、video positions、grid 和 pixel shapes 全部配对一致。
- H1.14a residual-stream screen 的 full-sequence 正对照在 L12/L19/L27 都 100% 复现 transient reference，证明自然强度 sequence patch 与对齐有效；screen baseline 为 persistent `23/24`、transient `11/24`。
- token 分解呈现清晰 handoff：L12 video/post-text damages=`11/2`，L19=`2/5`，L27=`0/10`。自然必要信息从早中层 video-token residual 转移到晚层 post-video text residual，而非一直驻留在视觉 token 或 final-token attention head。
- L19 video 的早期 128 positions 为 0 damage，后期 384 positions 为 2 damage；这与 persistent marker 在后期视频帧仍存在的生成设计方向一致，但样本效应小，只能作为时序局部化提示。
- 按预注册排序选中的 H1.14b candidate 是 L12 full-sequence（12 damages），但 protocol guardrail 明确它只是 causal reachability 正对照；机制确认应检验预先固定的 video-to-text crossover，而不能把全序列替换称为具体 token locus。
- H1.14b 在完全保留的后 24 groups 上通过全部确认端点。L12 video-minus-text harm=`0.33333`（CI `[0.125, 0.54167]`），L27 text-minus-video=`0.29167`（CI `[0.125, 0.5]`）。
- held-out paired video-to-text difference-in-differences=`0.625`，CI `[0.29167, 0.95833]`；三层 full-sequence 均 100% 复现 transient reference，claim conditions 保持 100% parse 和多答案类别。
- held-out damage 序列严格有序：video tokens 在 L12/L19/L27 为 `9/1/0`，post-video text 为 `1/3/7`。L12-video minus L19-video CI `[0.16667, 0.54167]`，L27-text minus L19-text CI `[0.04167, 0.33333]`，确认 L19 是 handoff 过渡区而非单点存储层。
- 综合 H1.7-H1.14，当前机制模型为：L12 video residual 维持 temporal identity pointer；L19 将其路由进文本查询并暴露 H23 selection-logit 与 H15 attribute-generation access directions；L27 post-text residual 承担自然必要的答案形成。amplified head repair 与 natural residual necessity 因而是互补证据，而非矛盾。
- H1.15 Phase A 在同一 Qwen3 架构族内确认了强烈的尺度分叉。2B attribute 从 `24/48` 降至 `10/48`（0 repairs、14 regressions、双侧 `p=0.000122`），而 32B 从 `14/48` 升至 `48/48`（34 repairs、0 regressions、双侧 `p=1.16e-10`）；四臂解析率均为 100%。
- paired scale interaction 为恰好 `1.0`，bootstrap CI `[1,1]`。审计确认四臂 group IDs、labels、prompts 完全一致：14 组表现为 2B 退化且 32B 已正确，余下 34 组表现为 2B 不变且 32B 被完全修复，因此不是聚合或缺失输出伪影。
- 32B persistent 输出覆盖六种颜色各 8 次，选择的末帧位置 left/right 各 24 次，并对 48 组目标全部正确；这排除了单色或单方向 shortcut。空间问答仍是 `24/48→24/48`，说明尺度与 persistent cue 的交互仍选择性作用于实体-属性绑定。
- H1.15 行为门槛只允许 32B 进入 residual handoff 实验。2B 的有效解析负结果可称为 pointer-use failure，但在 full-sequence reachability 未验证时不能称为缺少内部 handoff。
- H1.15b 的 Qwen3-32B 前 24 组 screen 通过全部解锁条件。persistent/transient baseline=`24/24→6/24`；L28/L44/L63 full-sequence 都产生 18 damages 并 100% 复现 transient reference，确认多卡 residual patch 可达且对齐有效。
- 32B token-region harm 呈现阶跃式 handoff：video=`18/18/0`，post-video text=`0/0/18`；early video-minus-text=`0.75`、late text-minus-video=`0.75`、crossover=`1.5`（screen CI `[1.1667,1.8333]`）。
- 32B 不支持严格 gradual order，因为 L28 与 L44 video harm 相同、text harm 也相同。当前跨模型候选因此从“固定中层过渡”修正为“相对深度上均发生 video-to-text handoff，但转移宽度/位置随架构或规模变化”；必须由后 24 组确认。
- H1.15c 在完全 held-out 的后 24 组确认 32B 阶跃式 handoff：video=`16/16/0`、post-video text=`0/0/16`。early video dominance=`0.6667`（CI `[0.4583,0.8333]`），late text dominance=`0.6667`（同 CI），crossover=`1.3333`（CI `[0.9167,1.6667]`），全部预注册端点通过。
- 更强的输出级证据是 exact reference transfer：L28/L44 的 video-only patch，以及 L63 的 post-text-only patch，分别对 held-out `24/24` 精确复现 transient reference 答案；互补区域保持 persistent 输出。这定位的是自然强度的充分 token region 切换，而非平均 logit 扰动。
- 因而当前可跨模型主张为：temporal identity pointer 先驻留于视频 token residual，后转入文本 token residual 并形成答案。Qwen2.5-7B 的转移区较宽且经过 L19 mixed state；Qwen3-32B 在 L44 仍完全 video-exclusive、到 L63 已完全 text-exclusive。handoff 存在可泛化，但边界和宽度不是固定电路常数。
- H1.16 在冻结的 discovery groups 上将 32B 边界收缩到 `(L48,L52]`。L44/L48/L52/L56/L60/L63 的 video harm 为 `.75/.75/0/0/0/0`，text harm 为 `0/.083/.75/.75/.75/.75`；两条曲线分别单调不增和不减。
- L48→L52 的 video-minus-text dominance change=`1.4167`，CI `[1.0417,1.75]`。L48 video patch 对 22/24 精确复制 transient，L52 text patch 达 24/24 且该 exact profile 持续到 L63，支持窄层间 phase switch 候选。
- `(L48,L52]` 是在 H1.16 discovery 输出上选择的，不能用既有后 24 组事后确认。论文级 boundary claim 需要新 seed 先复现 32B 行为门槛，再冻结只测 L48/L52。
- H1.16b 在全新 seed 20260915 上再次建立 32B 行为门槛：attribute `12/48→48/48`，36 repairs、0 regressions、双侧 `p=2.91e-11`，两臂解析 100%、运行零失败。
- 新 seed 的 L48 video dominance=`0.6458`（CI `[0.5,0.7708]`）、L52 text dominance=`0.75`（CI `[0.625,0.875]`）、相邻 dominance switch=`1.3958`（CI `[1.1458,1.625]`）；三项和 full-sequence reachability 都通过，强复制 causal ownership 在 L48-L52 间切换。
- H1.16b 的预注册 all-confirmatory 判据仍为失败：L48 video exact agreement=`43/48=.8958`，比 90% 阈值低一个样本。不得把它四舍五入成通过，也不得称“完整边界确认”。
- 五个 exact-transfer 失败不是随机：全部为 persistent=`yellow`、transient=`orange`，L48 video-only 和 text-only patch 都生成 out-of-palette `gray`；同组 full-sequence 与 L52 text-only patch 均恢复 `orange`。其他颜色对的 L48 video patch 正常转移 transient 答案。
- 因而更准确的 32B 机制是窄 coherence transition：主导因果状态在 L48-L52 间从 video 转向 text，但 L48 的两侧状态仍相互依赖，部分移植可形成离分布答案；到 L52 文本状态才独立充分。这是 strict endpoint failure 暴露出的新机制，而不是需要隐藏的噪声。
- H1.17 在冻结的同一 48 组上通过全部五项确认端点。L48 joint video+downstream patch 对 transient 的精确一致率为 `48/48`，相对逐组最佳 partial 的 `43/48` 提升 `0.10417`，100,000 次配对 bootstrap CI `[0.02083,0.1875]`。
- 5 个预先冻结的 off-palette `gray` case 在 joint patch 下全部恢复 transient `orange`；prefix-only 对照保持 persistent `48/48`、无 off-palette，且 transient/persistent 的 pre-video residual 最大绝对差为 `0`。这确认收益来自恢复 video/text 状态相容性，而不是更宽 patch 的一般扰动。
- 当前证据把 32B handoff 从“单一区域所有权切换”推进为“所有权切换伴随短暂的跨区域 coherence requirement”：L48 的视觉与文本状态需要联合匹配，L52 的文本状态才独立充分。gray 签名仍只出现在 yellow→orange，必须做独立颜色平衡复验后才能主张通用的 code-compatibility failure。
- H1.17b 用新 seed 和穷举式颜色关系平衡通过独立行为门槛：attribute `9/60→60/60`，51 repairs、0 regressions、双侧 exact `p=8.88e-16`、解析 100%。持续身份指针效应不依赖旧数据的三组固定相邻颜色对。
- 机制激发门槛也通过：14 个组的 video-only 与 text-only patch 都无法复现 transient，覆盖 5 种目标颜色和 10 个有向 target→distractor 关系。joint patch 将 exact transfer 从 `46/60` 提到 `60/60`，差值 `0.23333`、CI `[0.13333,0.35]`，并修复 14/14 incompatibilities。
- off-manifold `gray` 在 5 组中出现，跨 `red→green`、`orange→green`、`green→orange` 三种关系；其余 incompatibility 多保留 persistent 答案。因此 cross-region state mismatch 有至少两种可观测表型：离分布解码与 donor answer transfer failure。
- prefix-only 保持 persistent `60/60`、无 off-palette，且 donor/recipient prefix residual 最大差为 `0`。H1.17b 因而确认 Qwen3-32B L48 的颜色关系普适 coherence requirement，而不是 patch 宽度或无关 prefix 扰动效应。
- H5.1 在 100 个唯一 NarrativeTrack 视频上实现 100/100 完成、零失败和 100% 解析；27 个原序/逆序答案不同，覆盖全部 5 个语义维度和 binary/MC，满足预注册的真实视频机制激发门槛。
- 原序准确率 `52/100`、逆序按原标签 `51/100`，paired delta=`-0.01`、CI `[-0.10,0.08]`；但答案不稳定率为 `0.27`、CI `[0.18,0.36]`，包含 11 correct→wrong、10 wrong→correct 和 6 wrong→wrong。净准确率几乎不变是相反方向翻转互相抵消，不能说明模型对时间顺序稳定。
- H5.1 严格拒绝受控层位置的直接迁移：reversal-sensitive 上 L48 video-only 仅 `3/27` 恢复原序答案，post-text 为 `23/27`，video-minus-text=`-0.7407`、CI `[-0.8889,-0.5556]`，与受控 L48 video dominance 方向相反。
- L52 保留极强 text dominance：text/video=`26/27` vs `0/27`，差值 `0.9630`、CI `[0.8889,1]`。cross-layer change=`0.2222` 的 CI 高于零但低于冻结 `.30` 阈值；两层 joint 都 `27/27` 且 prefix diff=0，排除不可达或错位。自然任务的 handoff 在 L48 前已基本完成，绝对层边界具有 task/perturbation dependence。
- 探索性 real-video coherence 在 L48 出现：4 个组的两个 partial 都保持逆序答案，joint 全部恢复原序，覆盖 4 dimensions 和两种格式；joint-minus-best-partial=`0.1481`、CI `[0.0370,0.2963]`。它生成独立复验假设，但不是 H5.1 预注册确认结论。
- H5.2 在冻结的 27 个 reversal-sensitive 真实视频上完成 540 次早层干预，零失败、解析 100%、帧哈希和 layout 全部一致。video-minus-text dominance 在 L40=`0.7778`、L44=`0`、L48=`-0.7407`，两个相邻 decline 的 CI 均高于零，发现自然视频的 sharp ownership transition 位于 L40-L48。
- H5.2 不能视为成功边界扫描：冻结的 L0 joint reachability 只有 `17/27=.6296`，未达 `.95`，因此预注册规则给出的 `(L40,L44]` 只是 weak、non-actionable selection。L44 joint 为 `27/27`，说明失败局限于极早干预表面，而非全局 donor 不可达。
- H5.2a 在看到 L0 失败后、任何新增推理前冻结了架构解释。Qwen3-VL 在语言层 0、1、2 输出后分别重注入 recipient-derived deepstack visual state；joint patch 的原序恢复率随穿过这些注入点呈 `17/27→21/27→25/27→27/27`，L3-L0=`0.37037`、CI `[0.18519,0.55556]`，三项确认端点全过。
- 这产生一个独立于具体边界的新机制约束：activation patching 只有在覆盖干预点之后的全部模态注入时才近似 full-state intervention。对含 deepstack/cross-attention/resampler reinjection 的 VLM，仅报告“第几层 patch”会混淆残差位置与尚未执行的模态写入。
- H5.3 在与 H5.1 完全无视频重叠的 100 个新 NarrativeTrack 视频上通过全部执行门槛：24 个 reversal-sensitive 组覆盖 5 dimensions 和 binary/MC，240 次干预零失败、解析 100%，L3/L40/L44/L48 joint 均为 `24/24`。
- 独立 handoff 四端点全部通过：L40 video dominance=`0.75`、CI `[0.5833,0.9167]`；L48 text dominance=`0.75`、CI `[0.5417,0.9167]`；L40→L48 switch=`1.50`、CI `[1.1667,1.7917]`。这把 H5.2 的探索曲线升级为新视频上的 architecture-aware causal confirmation。
- 独立 real-video coherence 三端点也全部通过：L44 有 8 个 neither-partial-but-joint incompatibilities，覆盖 4 dimensions 和两种格式；joint 从 per-group best partial 的 `16/24` 提升到 `24/24`，gain=`0.3333`、CI `[0.1667,0.5417]`。
- secondary exact-hybrid endpoint 严格失败：L44 video-minus-text=`-0.2083`，仅比预注册 `[-0.20,+0.20]` 下界多一个组，CI `[-0.4583,0.0417]`。因此 L44 应称为跨样本变化且轻微 text-leading 的 transition zone，不能称 population-exact balance point。
- H5.4 首次正式测试 `Qwen3-VL-8B-Instruct`，固定复用 H5.3 的 100 个刺激。23 个 reversal-sensitive 组覆盖全部维度和两种格式，230 次干预零失败，所有行为、身份、frame hash、layout、解析和 joint reachability 门槛通过。
- 32B→8B 的相对深度 handoff 迁移被明确拒绝：8B L22（相对深度 `.611`）已经是 video-minus-text=`-0.9130`、CI `[-1,-0.7826]`；L27 text dominance=`0.9565`，但 L22→L27 switch 仅 `0.0435`、CI `[0,0.1304]`。这不是不可达，因为 L3/L22/L25/L27 joint 都为 `23/23`。
- L25 coherence 同样不迁移：text-only 已恢复 `23/23`，best partial 与 joint 相同，incompatibility 和 gain 都为零。因而模型族共享 late text sufficiency，但 boundary 与 coherence zone 既不按绝对层也不按相对深度保持不变。
- 8B 与 32B 的 aggregate instability 几乎相同（`.23` vs `.24`），但 8B 的 23 个和 32B 的 24 个敏感视频只共享 11 个，union=36、Jaccard=`.3056`；相同总体脆弱度可以由高度不同的逐样本失败集合产生。
- H5.5 在固定 23 个 8B-sensitive 组上完成 414 次早层干预，所有层 joint 均为 `23/23`。video-minus-text 在 L4/L7/L10/L13 为 `.9565/.9130/.9565/.9130`，L16=`-.0435`，L19=`-.5652`，L22=`-.9130`，明确定位 video plateau→transition→text plateau。
- 冻结相邻规则将 `(L13,L16]` 标为 weak boundary，因为 L16 接近零而不是达到 `≤-.20`；但该 interval 的 paired decline=`.9565`、CI `[.6957,1.2174]`，且 L19 已显著文本主导。后续确认应检验 L13 与 L19 的完整符号 switch，而不是把 weak 标签改写成 strong。
- L16 是 8B 的 coherence 峰：12/23 个 neither-partial-but-joint incompatibilities，跨 4 dimensions 和两种格式；joint-best-partial=`.5217`、CI `[.3043,.7391]`。L19 仍有 7 个，L22 为 0，说明 coherence requirement 随 handoff 出现并在 text state 独立充分后消失。
- H5.6 在与发现集零视频重叠的 H5.1 100-video set 上独立确认 8B handoff：21 个 reversal-sensitive 组覆盖全部 5 dimensions 和两种格式；L13 video dominance=`.6667`、CI `[.4286,.9048]`，L19 text dominance=`.7143`、CI `[.4762,.9048]`，switch=`1.3810`、CI `[.9048,1.7619]`，四个 joint controls 均为 `21/21`。
- H5.6 同时独立确认 L16 coherence：11/21 个组只有 joint patch 能恢复原序答案，覆盖全部五类语义和 binary/MC；joint-best-partial=`.5238`、CI `[.3333,.7143]`。secondary L16 hybrid 也通过，dominance=`.0952`，与 discovery 的 `-.0435` 一致支持近零 transition state。
- 因而 Qwen3-VL 家族现有两条独立确认链：8B 为 L13/L16/L19（相对深度 36%/44%/53%），32B 为 L40/L44/L48（63%/69%/75%）。较大模型把 video-to-text handoff 与 coherence requirement 推迟到更深层；但只有两个规模，严格表述为 scale-associated topology difference，而非普适 scaling law。
- H5.7 在 2B 上完成首个全深度真实视频扫描，24 个敏感组与 648 次干预全部通过技术门槛。dominance 从 L3/L6/L9 的 `.875` 降到 L12 的 `0`，再到 L15 的 `-.875`，之后接近 `-1`；完整所有权切换跨 L9-L15，冻结相邻规则仅将 `(L9,L12]` 标为 weak，不能改写成 strong boundary。
- 2B 的 L12 是强 coherence 候选：10/24 个 neither-partial-but-joint 组覆盖 4 dimensions 和两种格式，joint-best-partial=`.4167`、CI `[.2083,.625]`，且所有扫描层 joint=`24/24`。
- 预注册的简单单调尺度方向被严格推翻：2B first-text fraction=`15/28=.5357`，略深于 8B 的 `19/36=.5278`，虽然 coherence fraction `.4286` 略浅于 `.4444`。若 H5.8 独立确认，合适的新主张是 2B≈8B、32B 显著延后的非线性或阈值式拓扑，而不是随参数量线性推迟。
- H5.8 在与 H5.7 零视频重叠的独立集上确认 2B 全链：20 个敏感组覆盖五类语义与两种题型；L9 video dominance=`.90`、CI `[.75,1]`，L15 text dominance=`.90`、CI `[.75,1]`，switch=`1.80`、CI `[1.60,1.95]`，L3/L9/L12/L15 joint 全为 `20/20`。
- 2B L12 coherence 也独立通过：5 个 neither-partial-but-joint 组覆盖 4 dimensions 与 binary/MC，joint-best-partial=`.25`、CI `[.10,.45]`。secondary L12 dominance 恰为冻结区间包含端点的 `.20`，因此 hybrid 通过但不应表述为精确零平衡。
- 预注册三规模结构全部通过：2B-8B 的 video/coherence/text 相对深度差仅 `.0397/.0159/.0079`，而 32B 相对较深的低规模阶段分别延后 `.2639/.2431/.2143`。当前最强新结论是 Qwen3-VL 在低规模形成稳定的相对深度整合平台，到 32B 出现整体后移；这是 family/task-specific nonlinear topology，不是普适参数 scaling law。
- 三个规模的 aggregate instability 接近（H5.3 上 2B/8B/32B=`.24/.23/.24`；H5.1 上 `.20/.21/.27`），但敏感样本重叠很低（H5.8 2B-8B Jaccard=`.139`、2B-32B=`.146`）。相同总体脆弱度不能推出相同输入级错误或相同内部整合时序。
- H5.9 将机制形式拓展到 Qwen2.5-VL-7B discovery：22 个敏感组、660 次干预全部通过技术门槛；dominance 从 L0=`1`、L12=`.7727`，经 L15=`0`，到 L18=`-.7273` 和 L27=`-1`，整条曲线单调不升。冻结相邻选择 `(L12,L15]` 仍为 weak，完整 sign switch 应表述为 L12-L18。
- Qwen2.5 L15 形成强 coherence 候选：9/22 个 neither-partial-but-joint 组覆盖 4 dimensions 和 binary/MC，joint-best-partial=`.4091`、CI `[.2273,.6364]`；L0 joint=`22/22`，说明 video→text handoff 的存在不依赖 Qwen3 的 early DeepStack reinjection。
- Qwen2.5-7B 的相对阶段位置 `.4286/.5357/.6429` 晚于近似规模的 Qwen3-8B `.3611/.4444/.5278`。若 H5.10 通过，跨代可主张的是 video→coherence→text 的机制形式不变，而层深拓扑不变性被否定；模型代际/训练会移动整合时间。
- H5.10 在零重叠独立集上确认 Qwen2.5 全链：21 个敏感组覆盖五类语义与两种题型；L12 video dominance=`.6190`、CI `[.4286,.8095]`，L18 text dominance=`.9048`、CI `[.7619,1]`，switch=`1.5238`、CI `[1.2857,1.7619]`，L0/L12/L15/L18 joint 全为 `21/21`。
- Qwen2.5 L15 coherence 也独立通过：6 个 neither-partial-but-joint 组覆盖 4 dimensions 和 binary/MC，joint-best-partial=`.2857`、CI `[.0952,.4762]`；secondary dominance=`-.0952` 支持但不等同于总体精确零平衡。
- 预注册跨代结论全部通过：Qwen2.5 相对 Qwen3-8B 的 video/coherence/text 相对深度偏移为 `.0675/.0913/.1151`，均超过 `.05`。因此可区分两个层次：video→joint-coherence→text 的因果机制形式跨 Qwen2.5/Qwen3 保持，而其 decoder-depth topology 随模型代际显著移动。
- H5.10 的三个长视频曾在共享 GPU 因后来出现的额外 4GB 作业 OOM；失败样本未产生 checkpoint，随后在独占 GPU1 按原条件补齐。最终聚合严格为 100/100、210/210、零失败；这是工程重试，不是实验条件变更。
- 尺度拓扑候选由此具体化：8B 在约 36%-53% 深度完成所有权转换、coherence 峰在 44%；32B 在约 63%-75% 转换、coherence 区在约 69%。更大模型不是简单复制相对深度电路，而是把跨区域状态整合推迟到更深位置。
- 工程先验：旧 100-group 输出中 Qwen2.5-VL controlled accuracy 为 0.7914、flip 为 0.68；Qwen3-VL controlled accuracy 为 0.8171、flip 为 0.54。仅用于估计实验可行性。
- 数据审计：`attribute_tracking` 的答案可由提示词直接读取，相关旧结果被标记为 contaminated。

## Patterns and Insights

- “表现更好”与“机制更可靠”必须分开测量。论文主指标应是 held-out 因果干预相对负对照的增益，而不是只有准确率或 RSA 峰值。
- 模型规模、Thinking 后训练和架构族提供三个自然干预轴，可检验绑定电路是否具有普遍性。
- 初步结果提示规模可能不仅提高准确率，还使 retrieval-selection-feature 的层次组织变得清晰；但这种“机制相变”必须通过相同模型族、多个 seed 和全头对照验证。
- Qwen3 的 2B→32B 变化不是平滑准确率增益：同一 persistent pointer 对 2B 有害、对 32B 则修复所有 transient 错误。这将“容量提升”收缩为可检验的 pointer-use 相变候选，下一步关键证据是 32B 是否复现 video-to-text residual handoff。
- 32B 已复现并强化 handoff，但其阶跃拓扑不同于 7B。这提示“规模使 handoff 更晚且更离散”是新的可检验方向；需要在 L44-L63 内部定位边界，并用新 seed 防止边界选择污染现有 held-out 证据。
- 新 seed 支持“更晚、更窄”的 dominance switch，但否定“边界两侧立刻完全模块化”的过强版本。handoff 应区分 causal ownership 与 cross-region coherence 两个轴。
- 持续可见的身份指针选择性恢复属性而非位置，提示 feature retrieval 依赖显式/持续身份索引，而 left-right 失败可能位于独立的空间选择或语言映射阶段。
- 当前最佳论文骨架是：7B 可使用视觉身份指针完成特征绑定，但指针缺乏时间持久性；2B 尚未稳定形成 pointer-use；空间选择失败属于另一机制。
- WWW 适配要求真实 Web 多媒体内容场景；合成视频用于机制识别，TOC-Bench/NarrativeTrack 等真实数据用于外部效度。

## Lessons and Constraints

- 不得将原始 attribute prompt 的结果作为视觉属性绑定证据。
- Thinking checkpoint 的 chat template 会在答案前生成 `<think>`，直接比较 prompt 最后一位置的答案 logit 不公平；需要定位 reasoning 后的答案位置或将 Thinking 仅用于行为分析。
- Thinking 输出必须要求出现 `</think>`，并且只能在闭合标签后的 final-answer 区域解析；否则推理草稿中的候选词会形成伪准确率。
- legacy temporal-order 生成器没有保证标签平衡；任何新任务都必须在生成后自动断言分布。
- 反事实视频必须使用 lossless 编码并做解码后逐帧相等性测试，否则压缩残差会污染 activation patching。
- 32B BF16 权重约 63GB，必须多卡加载；逐头全扫描成本很高，应先在 2B/7B 上发现候选，再在 32B 上做分层验证。
- 因果头必须跨 seed、跨样本保持稳定，并胜过随机/底部头，否则只能称为探索性相关。
- Intervention success 必须要求 baseline 原标签正确且 patched 输出实际改变；只检查 patched 是否等于目标会把模型固有答案偏置误计为翻转。
- Qwen3-VL 的 language-layer input residual 在 L0-L2 后仍会接收 deepstack visual additions；把这些层的 joint token patch 当作完整 reachability control 是错误的。正对照应放在最后一次模态注入后的 L3 或同时替换后续注入张量。

## Open Questions

- 时间实体索引是绝对帧位置、相对轨迹、对象中心表示，还是三者混合？
- 遮挡失败发生在身份写入、跨帧更新、查询检索还是答案选择阶段？
- Qwen3 的 Interleaved-MRoPE 和 text-timestamp alignment 是否改变索引形态？
- Instruct 与 Thinking 的视觉绑定电路是否相同，只在语言解码阶段分叉？
- video-to-text residual handoff 是否在 Qwen3-VL 的不同规模上存在，2B 的行为失败是否对应 handoff 缺失或延迟？
- 受控任务识别的头能否预测并修复真实 Web 视频中的对象一致性错误？
- 2B 的失败是模型容量/训练不足，还是 2 fps 采样没有稳定捕获目标标记？7B 同协议结果将区分两者。
- 7B 的阶段顺序能否在 easy/hard 条件、Qwen3-VL-32B 及其他架构上复现？
- 模型是否理解“black ring marks target”这一视觉约定？永久标记上限实验将把 cue recognition 与 temporal memory 分离。
- 同 seed 下移除末帧 marker 会造成多大的配对准确率下降，下降是否在 2B/7B 上具有尺度规律？
- 使用完全相同中性 prompt 后，persistent marker 的 +7 attribute effect 是否仍复现？
- persistent 与 transient 条件的 feature-retrieval CMA/干预差异是否能定位身份指针的写入、维持和读取阶段？

## Optimization Trajectory

H5.10 已确认跨代机制形式稳定与拓扑位置不稳定。当前主论文轴具备三种 Qwen3 规模、Qwen2.5 跨代模型、两个互不重叠 NarrativeTrack 视频集和严格因果干预：所有模型均呈 video ownership→joint coherence→text ownership，但 Qwen3 在 2B/8B 形成相对深度平台并在 32B 阶跃后移，Qwen2.5-7B 又相对 Qwen3-8B 后移。下一步制作主结果图、整理 paper claims，并优先获取 TOC-Bench 或非 Qwen 架构确认。

主结果图已生成于 `Summary/figures/fig_handoff_topology.pdf`，集中呈现四模型确认链、dominance 置信区间和 coherence gain；后续新增模型或数据集时应复用同一脚本与视觉编码，避免改变阈值或阶段定义。
