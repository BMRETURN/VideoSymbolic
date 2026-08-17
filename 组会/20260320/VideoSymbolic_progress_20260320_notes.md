第 1 页备注
这页先给老师一个总览：当前工作不只是“读了论文”，而是已经形成了两条完整链路。
第一条是图像版论文复现，对应 reproduction 目录，已经实现了 scene description、RSA、CMA、intervention 四个核心模块。
第二条是视频扩展，对应 videosm/understanding 目录，把论文中的“位置 ID / 符号机制”思路扩展到了时空场景。
当前已经实际跑完 4 个模型的视频实验：Qwen2-VL、Qwen3-VL、Qwen3.5、Qwen2.5-VL。
实验不是只看 accuracy，我们同时产出了 RSA、CMA、head ranking、prototype bank、intervention report，因此后面可以继续做更强的机制分析，而不只是 benchmark。
如果老师只问一句“现在做到哪了”，可以回答：论文主线已经落到代码，视频版 MVP 已经跑通，四个模型已有稳定结果，并且已经定位过一次关键适配 bug。

---

第 2 页备注
这页的目的，是把老师先拉回论文主线，避免汇报变成单纯报数字。
原论文最核心的解释是：VLM 里存在一套 emergent visual symbolic mechanism，它不是直接把颜色、形状拼起来，而是先用“位置 ID”作为内容无关的索引，再用这个索引去读特征。
也就是三阶段：先检索 ID，再选择 ID，最后按 ID 提取特征。
我们的视频扩展正是围绕这点展开。因为一旦进入视频，问题就升级了：这个 ID 到底是绑定在物体实体上，还是绑定在静态空间坐标上？
如果物体移动、遮挡、交叉或者镜头本身在动，ID 还能否持续稳定？这才是 video 上真正有研究价值的地方。
所以我们做的不是“把图片脚本改成视频输入”，而是把论文里的位置 ID 机制重写成时空 ID 机制，并且围绕 temporal tracking、occlusion、camera motion 去设计任务。

---

第 3 页备注
这页强调“已经有了什么”，让老师看到工程上不是零散脚本，而是两套实验框架。
第一套是图像版 reproduction，对齐原论文主线，已经包含 scene description、RSA、CMA、intervention 四个核心部件。
第二套是视频版 understanding，是我们真正的扩展重点。它新增了 controlled video 生成器、真实视频 loader、视频 RSA/CMA/intervention，以及可以迁移到后续 generation / unified model 的机制资产导出。
右边这个小表只放图像 quick 结果，目的是说明图像链路已经打通，但目前不把它当最终数值结论。因为 quick 样本规模很小，而且我们当前研究重点已经转到视频。
这里可以顺手告诉老师：视频框架已经不依赖人工整理，所有实验都会自动保存 summary、head ranking、prototype bank，后续继续扩展到视频生成模型时可以直接复用。

---

第 4 页备注
这一页是最适合老师快速抓住结果的一页，建议汇报时把 quick 和 MVP 分开讲。
Quick 主要看“小样本下的方向感”，MVP 才是当前更值得解读的结果。
从 controlled 看，Qwen3-VL 和 Qwen2.5-VL 都很强；到 MVP 后，Qwen2-VL 和 Qwen2.5-VL 的 controlled accuracy 达到 0.7083，并列第一。
从 real video 看，Qwen3-VL 最稳，MVP real accuracy 最高，为 0.6333。Qwen2-VL 次之，Qwen2.5-VL 稍低但仍可用。Qwen3.5 明显落后。
这里建议老师把 controlled 和 real 分开理解：controlled 更偏机制纯度，real 更偏外部有效性与鲁棒性。
所以如果后续目标是“先做机制解释”，Qwen2.5-VL 和 Qwen2-VL 都值得保留；如果目标是“先在真实视频上做迁移”，Qwen3-VL 当前是最稳的起点。

---

第 5 页备注
这页是“为什么这些结果不仅是 benchmark，而是机制证据”。
第一条证据来自 RSA。我们看的是回答前 token，也就是 last token 的表征相关性。四个模型在 MVP 里都满足 last_temporal 明显高于 last_attribute，这说明在真正输出答案前，模型更像是在使用一个时序 / 实体索引，而不是直接激活颜色特征。
第二条证据来自 intervention。Qwen2-VL、Qwen3-VL、Qwen2.5-VL 都有非零 flip accuracy，说明通过 top-K heads 上的加性干预，确实能推动模型把答案切到另一个目标实体上。这和论文里的“符号 ID 可以被因果操控”是同方向的。
第三条证据来自任务分解。颜色属性几乎所有模型都容易做对，但 temporal_order、尤其 spatial_tracking 更能区分模型。换句话说，video 里真正难的不是读特征，而是维持 ID、选对目标、再去读特征。
这也解释了为什么我们认为视频扩展是有研究价值的：它比图片更能暴露这套 symbol-like 机制的边界。

---

第 6 页备注
这页非常重要，因为它直接回答“结果是否可信”。
最关键的发现是 Qwen2.5-VL 那次 0.0 / 0.0 完全不是模型问题，而是代码适配问题。具体是 processor 手工拼装时，chat template 用错了，导致生成几乎全空。这个 bug 已经定位、修复，并通过单样本回归验证后重跑了 quick 和 MVP。
所以当前汇报中使用的是修复后的新结果，之前那组 0.0 数据应该视为无效实验，不应该进入模型比较。
第二个发现是 Qwen3.5 的结构问题。它不是普通的纯 self-attention 栈，因此我们做 head patch 时只能覆盖 8 个 full-attention 层。这会天然限制它在 CMA 和 intervention 上的表现解释。
第三个是环境问题。当前缺少 torchcodec，所以视频解码走 torchvision fallback。它暂时不影响这轮实验完成，但如果后续做更大规模或更复杂视频，最好先把底层解码链路稳定下来。

---

第 7 页备注
最后一页尽量把汇报落到“下一步怎么做”，而不是只停在结果。
当前最重要的结论，是这条研究路线已经站住了：论文主线能够在我们的环境里跑通，视频版也已经证明这套位置 ID / 符号机制思路是可以扩展的。
从模型选择上，Qwen3-VL 更适合作为真实视频任务的主力基线；Qwen2.5-VL 更适合做 mechanism-first 的深入分析；Qwen2-VL 可以作为稳定参照；Qwen3.5 需要独立处理，因为它的结构和其他三个不完全同类。
接下来最自然的推进方式不是盲目加模型，而是先把 video-specific 机制问题做深：人物 ID、遮挡重识别、轨迹交叉、镜头运动鲁棒性。
同时，因为我们已经保存了 head ranking、prototype bank、intervention report，这些都可以直接拿去做下一阶段的视频生成 / 视频理解生成统一模型探索，不需要从头搭框架。