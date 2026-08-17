# VideoSM Understanding 实验说明（详细版）

本文档面向 `VideoSymbolic/code/videosm/understanding` 目录，目标是把这套实验“到底在做什么、怎么做、输出如何解读”讲清楚。

适用代码快照：
- 主入口：[run_video_understanding.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py)
- 核心运行器：[video_runner.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/video_runner.py)
- 数据与探针模块：`data_controlled.py`、`data_real_mybenchmark.py`、`probe_*.py`、`eval_tasks.py`

---

## 1. 一句话概述

这套实验在做的是：**把图像版“视觉符号机制（ID 检索/选择/读特征）”扩展到视频时空场景，并在多种 Qwen 视频理解模型上做可解释性探针（RSA、CMA、Intervention）和任务评估（controlled + real）。**

---

## 2. 研究问题与实验假设

图像论文主线是“位置 ID 作为内容无关索引”。视频场景下，核心问题升级为：

1. ID 是绑定“实体（temporal identity）”还是绑定“静态坐标”？
2. 遮挡、交叉、镜头运动下，ID 表征是否稳定？
3. 是否能通过头部干预，因果地把模型答案从 `left` 翻到 `right`（或反向）？

因此，这不是只测准确率的 benchmark，而是“**性能 + 机制**”联合评估。

---

## 3. 目录结构与模块职责

`understanding` 目录核心文件如下：

- [run_video_understanding.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py)  
  统一调度入口，按配置执行：数据构造 -> 多模型推理 -> 机制探针 -> 汇总。
- [video_runner.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/video_runner.py)  
  模型统一封装（加载、推理、hidden state 提取、attention head patching）。
- [data_controlled.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/data_controlled.py)  
  生成可控视频数据（clean / swap_id / swap_feat）及任务清单与 CMA 清单。
- [data_real_mybenchmark.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/data_real_mybenchmark.py)  
  接入 `Mybenchmark/video_real`，过滤 type_id 并输出统一 manifest。
- [probe_rsa_video.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/probe_rsa_video.py)  
  视频版 RSA：`temporal_id / spatial_position / entity_attribute`。
- [probe_cma_video.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/probe_cma_video.py)  
  视频版 CMA：`temporal_id_retrieval / temporal_id_selection / feature_retrieval`。
- [probe_intervention_video.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/probe_intervention_video.py)  
  基于 top heads 的加性干预实验，输出 flip accuracy。
- [eval_tasks.py](/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/eval_tasks.py)  
  解析模型答案与统计分层指标。
- `configs/quick.yaml`、`configs/mvp.yaml`  
  快速验证与中等规模实验配置。

---

## 4. 支持模型与加载细节

`video_runner.py` 支持：

- `qwen2_vl` -> `Qwen2-VL-7B-Instruct`
- `qwen2_5_vl` -> `Qwen2.5-VL-7B-Instruct`
- `qwen3_vl` -> `Qwen3-VL-4B-Instruct`
- `qwen3_5` -> `Qwen3.5-4B`

关键点：

1. `device_map="auto"` + `CUDA_VISIBLE_DEVICES` 运行。
2. 会同时记录：
   - `total_text_layers`：语言模型文本层总数
   - `num_layers`：可做 patch 的 `self_attn` 层数
3. `qwen2_5_vl` 有专门兼容：手工构建 processor（image/video processor + tokenizer + chat_template），避免 AutoProcessor 识别失败。

---

## 5. 数据设计：Controlled 分支

### 5.1 生成逻辑

`generate_controlled_dataset(...)` 为每个 group 构建 3 个视频变体：

1. `clean`
2. `swap_id`：交换轨迹（身份/位置线索改变）
3. `swap_feat`：交换颜色（特征线索改变）

场景类型：

- `object`：几何代理（圆/方）
- `person`：人物代理（头+身体简化画法）

干扰维度：

- camera motion: `static / pan / jitter`
- occlusion: 部分 group 带遮挡

### 5.2 任务类型

每个 group 派生任务样本：

1. `spatial_tracking`：最终位置（`left/right`）
2. `attribute_tracking`：最终颜色
3. `temporal_order`：时序判断（`yes/no`）
4. `interaction_id`：仅 person 场景，哪个实体先与目标交互（`EntityA/EntityB`）

### 5.3 输出文件

- `controlled_manifest.jsonl`：任务样本清单（推理评估用）
- `controlled_cma_manifest.jsonl`：CMA/Intervention 清单
- `controlled_generation_summary.json`

---

## 6. 数据设计：Real 分支

`build_real_manifest(...)` 从 `Mybenchmark/video_real` 构建真实数据清单：

- 读取 split：`s_ynqa / m_ynqa / s_mcqa / m_mcqa`
- 默认 focus 类型：`[4,7,8,1,6]`（可配）
- 统一生成 prompt 与 `answer_space`
- 输出：
  - `real_manifest.jsonl`
  - `real_manifest_summary.json`

注意：
- ynqa 任务限定输出 `yes/no`
- mcqa 任务限定输出 `A/B/C`
- 最终解析靠 `parse_answer_by_space(...)`（先词边界匹配，再弱子串回退）

---

## 7. 评估指标体系

### 7.1 Controlled 指标

`evaluate_controlled_predictions(...)` 统计：

- 全局 accuracy
- `by_task_type`
- `by_scenario_type`（object/person）
- `by_camera_motion`
- `by_occlusion`

### 7.2 Real 指标

`evaluate_real_predictions(...)` 统计：

- 全局 accuracy
- `by_split`
- `by_type_id`

---

## 8. 机制探针 1：Video RSA

入口：`run_video_rsa(...)`

### 8.1 表征提取

每个样本抽两类 token 表征（按层）：

1. `mention token`：文本中实体提及位置（如 `EntityA`）
2. `last token`：回答前最后 token

### 8.2 目标 RSM

使用样本标签构建 3 个二值目标相似矩阵：

- `temporal_id`（实体身份）
- `spatial_position`（空间位置）
- `entity_attribute`（属性）

### 8.3 对齐方法

1. 模型向量构建 cosine RSM
2. 取上三角展平
3. 与目标 RSM 做 Pearson 相关

最终输出：

- `mention_token_rsa`
- `last_token_rsa`
- `best_layers`（每类目标最优层）

---

## 9. 机制探针 2：Video CMA

入口：`run_cma_condition_video(...)`

### 9.1 三种条件

1. `temporal_id_retrieval`  
   - donor: `swap_id_video`
   - patch token: `mention`
2. `temporal_id_selection`  
   - donor: `swap_id_video`
   - patch token: `last`
3. `feature_retrieval`  
   - donor: `swap_feat_video`
   - patch token: `last`

### 9.2 头部因果分数

每个层/头计算：

`s = (patched_logit[a1*]-patched_logit[a1]) - (base_logit[a1*]-base_logit[a1])`

含义：patch donor 头向量后，目标答案相对原答案的“净提升”。

输出：

- `cma_video_<condition>.json`（scores、top_heads、failures 等）
- `head_ranking.json`（含 `max_across_conditions` 聚合排名）

---

## 10. 机制探针 3：Intervention

入口：`estimate_position_prototypes(...)` + `run_intervention(...)`

流程：

1. 从 `head_ranking` 选择 top-K heads（默认来自 `temporal_id_selection`）
2. 在 clean + selection prompt 上估计 `left/right` 原型向量 bank
3. 对每个 head 做加性编辑：

`x' = x + alpha * (d_flip - d_base)`

4. 比较 patch 前后答案，统计是否从 base 标签翻转到 flip 标签

输出：

- `prototype_bank.npz` + `prototype_bank.json`
- `intervention_video.json`
- `intervention_report.json`（重点看 `flip_accuracy`）

---

## 11. 主流程执行顺序

`run_video_understanding.py` 的单次运行顺序：

1. 读取 YAML 配置
2. 设置 `CUDA_VISIBLE_DEVICES`
3. 创建时间戳输出目录 `outputs/<exp_name>_<YYYYmmdd_HHMMSS>`
4. 生成 controlled 数据（manifest + 视频）
5. 构建 real manifest
6. 对每个模型执行：
   - controlled 推理与评估
   - RSA
   - 三条件 CMA + head ranking
   - prototype 估计 + intervention
   - real 推理与评估
7. 写入 `summary_all_models.json`

---

## 12. 配置对照：Quick vs MVP

基于当前仓库配置文件：

| 维度 | quick.yaml | mvp.yaml |
|---|---:|---:|
| `num_groups_object` | 6 | 24 |
| `num_groups_person` | 6 | 24 |
| `num_frames` | 12 | 14 |
| `evaluation.max_controlled_samples` | 24 | 120 |
| `evaluation.max_real_samples` | 48 | 240 |
| `rsa.max_samples` | 20 | 80 |
| `cma.max_samples` | 4 | 12 |
| `cma.max_layers` | 3 | 8 |
| `cma.max_heads` | 3 | 8 |
| `intervention.top_k` | 4 | 12 |
| `intervention.prototype_samples` | 12 | 36 |

---

## 13. 输出目录说明（每次运行）

在 `outputs/<run_id>/` 下常见结构：

- `run_meta.json`
- `run.log`
- `data_controlled/`
- `data_real/`
- `<model_key>/`
  - `controlled_predictions.jsonl`
  - `controlled_eval.json`
  - `rsa_video.json`
  - `cma_video_temporal_id_retrieval.json`
  - `cma_video_temporal_id_selection.json`
  - `cma_video_feature_retrieval.json`
  - `head_ranking.json`
  - `prototype_bank.npz`
  - `intervention_video.json`
  - `intervention_report.json`
  - `real_predictions.jsonl`
  - `real_eval.json`
  - `summary.json`
- `summary_all_models.json`

---

## 14. 当前仓库中已有的代表性运行（2026-03-19）

已存在 8 个 `understanding` 运行目录，包含 smoke / quick / mvp 以及 `qwen2_5_vl` 多次复跑。

建议重点看以下 4 个结果目录：

1. `videosm_understanding_quick_20260319_035508`（`qwen2_vl/qwen3_vl/qwen3_5`）
2. `videosm_understanding_quick_qwen2_5_vl_20260319_080808`（`qwen2_5_vl`）
3. `videosm_understanding_mvp_20260319_040340`（`qwen2_vl/qwen3_vl/qwen3_5`）
4. `videosm_understanding_mvp_qwen2_5_vl_20260319_081015`（`qwen2_5_vl`）

Quick（四模型拼接）摘要：

| 模型 | controlled acc | real acc | flip acc |
|---|---:|---:|---:|
| qwen2_vl | 0.6667 | 0.6875 | 0.5000 |
| qwen3_vl | 0.7500 | 0.7708 | 0.3333 |
| qwen3_5 | 0.2083 | 0.4375 | 0.0000 |
| qwen2_5_vl | 0.7500 | 0.6667 | 0.1667 |

MVP（四模型拼接）摘要：

| 模型 | controlled acc | real acc | flip acc |
|---|---:|---:|---:|
| qwen2_vl | 0.7083 | 0.5625 | 0.4722 |
| qwen3_vl | 0.6917 | 0.6333 | 0.4444 |
| qwen3_5 | 0.4667 | 0.4500 | 0.0000 |
| qwen2_5_vl | 0.7083 | 0.5375 | 0.2778 |

---

## 15. 常用运行命令

Quick：

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/quick.yaml
```

MVP：

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/mvp.yaml
```

---

## 16. 结果解读建议

从机制角度，建议优先看 4 条线：

1. `controlled_eval.by_task_type`  
   看 `spatial_tracking` 和 `temporal_order`，它们通常比属性题更能区分时空 ID 能力。
2. `rsa_video.best_layers`  
   比较 `last_temporal` 与 `last_attribute`，看回答阶段更偏向哪类编码。
3. `cma_video_*.json` + `head_ranking.json`  
   看不同条件 top heads 是否集中在少数层段。
4. `intervention_report.flip_accuracy`  
   这是最直接的“是否可因果操控”信号。

---

## 17. 已知注意事项

1. `qwen3_5` 为混合结构，`num_layers` 可能显著小于 `total_text_layers`（仅 self-attn 层可 patch）。
2. `qwen2_5_vl` 早期运行中出现过 AutoProcessor 识别问题，后续已在 `video_runner.py` 增加手工 processor 兼容路径。
3. quick 指标仅用于流程验证，不建议直接当最终结论。

---

## 18. 后续扩展入口

如果你要继续深入，建议按这三步：

1. 先固定一组模型和配置（建议 MVP）跑稳定结果。
2. 围绕 `cma.max_layers/max_heads/top_k/alpha` 做网格化对比，记录 flip-accuracy 曲线。
3. 把 `prototype_bank` 与 `head_ranking` 跨运行对齐，分析“稳定关键头”而非单次 top head。

---

## 19. 文档与代码对应关系（快速索引）

- 实验调度：`run_video_understanding.py`
- 模型封装/patch：`video_runner.py`
- controlled 生成：`data_controlled.py`
- real manifest：`data_real_mybenchmark.py`
- 评估：`eval_tasks.py`
- RSA：`probe_rsa_video.py`
- CMA：`probe_cma_video.py`
- Intervention：`probe_intervention_video.py`

