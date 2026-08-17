# Visual Symbolic Mechanisms Reproduction (ICLR 2026 Oral)

本目录实现对论文 **“Visual symbolic mechanisms: Emergent symbol processing in Vision Language Models (ICLR 2026 Oral)”** 的复现实验代码，目标模型为：

- `Qwen2-VL-7B-Instruct`
- `Qwen3-VL-4B-Instruct`
- `Qwen3.5-4B`

对应 checkpoint 路径（默认）：

- `/home/storage/wenbinxing/checkpoints/Qwen2-VL-7B-Instruct`
- `/home/storage/wenbinxing/checkpoints/Qwen3-VL-4B-Instruct`
- `/home/storage/wenbinxing/checkpoints/Qwen3.5-4B`

---

## 1. 代码与文件结构

- 主脚本：`run_reproduction.py`
- 运行后产物：`outputs_*`（自动创建）

`run_reproduction.py` 覆盖了论文主线实验的可执行版本：

1. 合成场景描述数据生成（Appendix A.1）
2. 场景描述任务准确率评估（Section 3.1）
3. RSA（位置 vs 特征）分析（Section 3.3 + Appendix A.2）
4. CMA 三条件头部因果打分（Section 3.4 + Appendix A.3）
5. 基于 CMA 头集合的 position-ID 加性干预（Section 4.2 风格）

---

## 2. 环境与设备约束（与你当前设置一致）

### 2.1 Python 环境

使用你指定的虚拟环境 `vsm`，不修改当前环境包版本。

### 2.2 GPU 约束

脚本开头固定：

```python
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
```

命令行运行时也建议显式加：

```bash
CUDA_VISIBLE_DEVICES=2
```

说明：

- 在 `CUDA_VISIBLE_DEVICES=2` 下，进程内部看到的是单卡 `cuda:0`（映射后的逻辑编号），这与 `device_map="auto"` 兼容。

---

## 3. 与论文方法逐条对照

## 3.1 Scene Description 任务（Section 3.1）

实现逻辑：

- 使用图像 + 文本提示：
  - `In this image there is a [COLOR] [SHAPE], ... and a`
- 让模型补全缺失对象。
- 以 `color + shape` 是否匹配目标对象作为正确性判定。

对应代码：

- `prompt_scene_description`
- `evaluate_scene_description`

---

## 3.2 合成数据生成协议（Appendix A.1）

实现要点：

- 每个对象占 `56x56` 区域（shape 绘制在该区域内）。
- 支持 `2x2` 与 `3x3` 网格画布。
- 使用 `K * N * N` 试验数构建方式（`N = grid_size^2`）。
- 颜色/形状组合使用唯一 conjunction 集合。

对应代码：

- `make_scene_description_trials`
- `render_scene`
- `draw_shape`

注：

- 代码里实现了论文所需的主要 shape 集合（circle/square/triangle/cross，含 PCA 扩展 shape）。
- 若要完全等同论文图像统计规模，使用 `--full-scale` 或手工设置 `--scene-k` 与试验数参数。

---

## 3.3 RSA（Section 3.3, Appendix A.2）

实现要点：

- 表征来源：
  - 最后 token（last token）
  - 提示词中对象描述后的逗号 token（comma tokens）
- Model RSM：
  - 试验间向量余弦相似度矩阵
- Target RSM：
  - 位置 RSM：归一化欧氏距离变换
  - 特征 RSM：颜色匹配与形状匹配的平均
- 对齐指标：
  - Pearson 相关（取上三角扁平向量）

对应代码：

- `run_rsa`
- `cosine_rsm`
- `target_position_rsm`
- `target_feature_rsm`
- `pearson_corr`

---

## 3.4 CMA（Section 3.4, Appendix A.3）

实现三类条件：

- `id_retrieval`
- `id_selection`
- `feature_retrieval`

公式实现：

\[
s = (M(c_1^*)[a_1^*] - M(c_1^*)[a_1]) - (M(c_1)[a_1^*] - M(c_1)[a_1])
\]

实现细节：

- donor 运行 `c2`，从目标层 attention 的 `o_proj` 输入缓存 head 向量切片。
- 在 `c1` 运行中对对应层/头/token 位置进行 patch。
- 使用颜色 token 的 logits 计算 `a1` 与 `a1*`。
- 汇总为 head-level CMA score。

对应代码：

- `make_cma_samples`
- `run_cma_condition`
- `capture_layer_attn_input`
- `forward_with_single_head_patch`

---

## 3.5 Position-ID 干预（Section 4.2 风格）

实现逻辑：

1. 从 ID-selection top-K heads（由 CMA 排名）估计 ID 原型 \(d_i\)
2. 对目标样本执行加性编辑：
   - \(\tilde{o}_h(x)=o_h(x)+\alpha(d_t-d_o)\)
3. 评估是否被成功引导到目标位置对象

对应代码：

- `estimate_position_id_prototypes`
- `run_id_selection_intervention`

---

## 4. Qwen3.5 特殊兼容说明

`Qwen3.5` 文本层是混合结构（`full_attention` + `linear_attention`）。

本实现中：

- CMA 与干预只作用于存在 `self_attn` 的 `full_attention` 层。
- 因此 summary 中：
  - `total_text_layers` = 全部文本层
  - `num_layers` = 可被 head patch 的 self-attention 层数量

---

## 5. 运行方式

## 5.1 Quick 验证（建议先跑）

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py \
  --models qwen2_vl qwen3_vl qwen3_5 \
  --quick \
  --checkpoints-root /home/storage/wenbinxing/checkpoints \
  --output-dir /home/storage/wenbinxing/VideoSymbolic/code/reproduction/outputs_quick_all3
```

## 5.2 论文规模运行（耗时显著增加）

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py \
  --models qwen2_vl qwen3_vl qwen3_5 \
  --full-scale \
  --scene-k 100 \
  --cma-samples 50 \
  --checkpoints-root /home/storage/wenbinxing/checkpoints \
  --output-dir /home/storage/wenbinxing/VideoSymbolic/code/reproduction/outputs_fullscale
```

---

## 6. 输出文件说明

每个模型目录下会有：

- `scene_description_eval.json`：逐 trial 的 prompt、预测、正确性
- `rsa_results.json`：按层的 position/feature RSA 相关
- `cma_id_retrieval.json`
- `cma_id_selection.json`
- `cma_feature_retrieval.json`
- `id_selection_intervention.json`：干预前后结果与成功率
- `summary.json`：该模型汇总

全局：

- `run_meta.json`
- `all_models_summary.json`

---

## 7. 我在当前机器上的 quick 验证结果

运行目录：

- `/home/storage/wenbinxing/VideoSymbolic/code/reproduction/outputs_quick_all3`

汇总（来自 `all_models_summary.json`）：

- `qwen2_vl`
  - `scene_description_accuracy`: `0.5625`
  - `id_selection_intervention_accuracy`: `0.0`
- `qwen3_vl`
  - `scene_description_accuracy`: `0.4375`
  - `id_selection_intervention_accuracy`: `0.0`
- `qwen3_5`
  - `scene_description_accuracy`: `0.0`
  - `id_selection_intervention_accuracy`: `0.6666666666666666`
  - `total_text_layers`: `32`
  - `num_layers` (可 patch attention 层): `8`

说明：

- 这是 quick 模式小样本结果，不代表论文最终数值。
- 论文对比建议以 `--full-scale` 跑完整统计后再解读。

---

## 8. 参数建议（复现实验时）

- 先 quick：
  - 验证流程、路径、显存与输出格式
- 再 full-scale：
  - 提高 `rsa_trials`、`scene_k`、`cma_samples`
  - 调大干预搜索（`intervention_top_k`, `intervention_alpha`）

建议的稳妥增量顺序：

1. `--quick`
2. 去掉 `--quick` + 保守 trial 数
3. `--full-scale`

---

## 9. 已知差异与注意事项

1. 论文中包含 PUG/COCO 等自然图像实验，本脚本当前聚焦于可控合成场景 + 机制验证主线。
2. Qwen3.5 会提示线性注意力 fast path 依赖缺失（`fla`/`causal-conv1d`），当前自动回退 torch 实现，功能不受阻但速度变慢。
3. 论文图中部分实验使用更大的 head sweep 和超参网格；脚本已提供参数接口，但 full-scale 的总耗时会明显上升。

---

## 10. 最小复现检查清单

1. `vsm` 环境可导入 `torch`、`transformers`、`PIL`。
2. `CUDA_VISIBLE_DEVICES=2` 生效。
3. 三个 checkpoint 路径存在。
4. quick 运行能产出 `all_models_summary.json`。
5. full-scale 能在你计划的 wall-time 内完成（建议分模型分批跑）。

