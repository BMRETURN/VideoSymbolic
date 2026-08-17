# VideoSymbolic 四实验汇报（自动生成）

## 1. 实验设置

- 运行目录：`/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_100_4exp_20260421_010248`
- 模型：`['qwen2_5_vl', 'qwen3_vl']`
- checkpoints_root：`/home/storage/wenbinxing/checkpoints`
- pipeline：`{'run_controlled_eval': True, 'run_rsa': True, 'run_cma': True, 'run_intervention': True, 'run_real_eval': False, 'run_pca': True, 'run_pca_relative_absolute': False, 'build_report': True}`
- 数据：controlled-only（按配置跳过 real），PCA 默认使用 last token
- PCA 范围：仅 mechanism（Figure1b），relative/absolute 已跳过

## 2. 大规模数据审计

### 2.1 任务级 left/right 平衡

| task_type | left | right | total | right_ratio |
|---|---:|---:|---:|---:|
| attribute_tracking | 50 | 50 | 100 | 50.00% |
| interaction_id | 25 | 25 | 50 | 50.00% |
| spatial_tracking | 50 | 50 | 100 | 50.00% |
| temporal_order | 50 | 50 | 100 | 50.00% |

### 2.2 轨迹模板分布

| motion_template | count | ratio |
|---|---:|---:|
| arc | 23 | 23.00% |
| diagonal | 17 | 17.00% |
| linear_h | 16 | 16.00% |
| linear_v | 17 | 17.00% |
| pause_then_move | 17 | 17.00% |
| zigzag | 10 | 10.00% |

### 2.3 场景-轨迹联合分布

| scenario | arc | diagonal | linear_h | linear_v | pause_then_move | zigzag | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| object | 11 | 8 | 7 | 9 | 11 | 4 | 50 |
| person | 12 | 9 | 9 | 8 | 6 | 6 | 50 |

## 3. 四实验结果总览

| 模型 | Controlled Acc | RSA(Last-Spatial Best) | CMA Top Head(max) | Intervention Flip Acc | PCA Mechanism(temporal/spatial/feature) |
|---|---:|---|---|---:|---|
| qwen2_5_vl | 79.14% | L20 (0.0014) | L18-H21 (0.8612) | 68.00% | T=18, S=18, F=14 |
| qwen3_vl | 81.71% | L33 (0.0030) | L23-H26 (2.4750) | 54.00% | T=24, S=18, F=16 |

## 4. PCA 详细分析

### 4.1 Figure1b 风格（mechanism）

| 模型 | temporal 代表层 | spatial 代表层 | feature 代表层 | temporal 分离度 | spatial 分离度 | feature 分离度 |
|---|---:|---:|---:|---:|---:|---:|
| qwen2_5_vl | 18 | 18 | 14 | 0.7069 | 0.1971 | 0.5022 |
| qwen3_vl | 24 | 18 | 16 | 0.7201 | 0.2304 | 0.5255 |

- `qwen2_5_vl` mechanism scatter panel:
![qwen2_5_vl mechanism scatter](qwen2_5_vl/pca/figure1b_scatter_panel.png)
- `qwen2_5_vl` mechanism layer-score curve:
![qwen2_5_vl mechanism curve](qwen2_5_vl/pca/figure1b_layer_scores.png)
- `qwen3_vl` mechanism scatter panel:
![qwen3_vl mechanism scatter](qwen3_vl/pca/figure1b_scatter_panel.png)
- `qwen3_vl` mechanism layer-score curve:
![qwen3_vl mechanism curve](qwen3_vl/pca/figure1b_layer_scores.png)

## 5. RSA 结果与结论

| 模型 | mention-temporal | mention-spatial | mention-attribute | last-temporal | last-spatial | last-attribute | valid_samples |
|---|---|---|---|---|---|---|---:|
| qwen2_5_vl | L4 (0.9997) | L27 (0.0154) | L27 (0.0049) | L19 (0.2218) | L20 (0.0014) | L26 (0.0405) | 200 |
| qwen3_vl | L0 (0.9999) | L35 (0.0096) | L35 (0.0039) | L21 (0.2045) | L33 (0.0030) | L32 (0.1121) | 200 |

结论模板：若 last-spatial / last-attribute 在中后层达到更高相关，说明该层段更强编码空间与属性可分性。

## 6. CMA 头部排名与关键层段

| 模型 | temporal_id_retrieval Top1 | temporal_id_selection Top1 | feature_retrieval Top1 | max_across_conditions Top1 |
|---|---|---|---|---|
| qwen2_5_vl | L18-H9 (0.0056) | L20-H5 (0.1231) | L18-H21 (0.8612) | L18-H21 (0.8612) |
| qwen3_vl | L1-H27 (0.0175) | L26-H24 (0.6025) | L23-H26 (2.4750) | L23-H26 (2.4750) |

## 7. Intervention 指标与案例

| 模型 | flip_accuracy | num_valid_samples | num_success |
|---|---:|---:|---:|
| qwen2_5_vl | 68.00% | 100 | 68 |
| qwen3_vl | 54.00% | 100 | 54 |

### qwen2_5_vl Intervention 案例

| group_id | base | flip_target | baseline_parsed | patched_parsed | success |
|---|---|---|---|---|---|
| object_0000 | right | left | right | left | True |
| object_0001 | right | left | right | right | False |
| object_0002 | right | left | right | right | False |
| object_0003 | right | left | right | right | False |
| object_0004 | left | right | right | right | True |
| object_0005 | right | left | right | right | False |
| object_0006 | left | right | right | right | True |
| object_0007 | right | left | left | left | True |

### qwen3_vl Intervention 案例

| group_id | base | flip_target | baseline_parsed | patched_parsed | success |
|---|---|---|---|---|---|
| object_0000 | right | left | right | left | True |
| object_0001 | right | left | right | right | False |
| object_0002 | right | left | right | right | False |
| object_0003 | right | left | right | right | False |
| object_0004 | left | right | right | right | True |
| object_0005 | right | left | right | right | False |
| object_0006 | left | right | right | right | True |
| object_0007 | right | left | left | left | True |

## 8. 论文对齐与差异说明

- 对齐点：四实验框架保持 RSA / CMA / Intervention / PCA，PCA 使用全层扫描并自动选代表层。
- 差异点：本实现为视频扩展版，输入模态与论文图像版存在统计分布差异。
- 本次运行约束：仅 controlled 管线（按配置 `run_real_eval=false`），并固定两模型。
- 结果解释建议：优先比较两模型在同一任务下的层位、分离度和干预翻转率，而非仅比较绝对值。

## 附录：PCA 分层分离度（CSV 快速摘要）

| 模型 | scope | metric | best_layer | best_score |
|---|---|---|---:|---:|
| qwen2_5_vl | mechanism | temporal | 18 | 0.7069 |
| qwen2_5_vl | mechanism | spatial | 18 | 0.1971 |
| qwen2_5_vl | mechanism | feature | 14 | 0.5022 |
| qwen3_vl | mechanism | temporal | 24 | 0.7201 |
| qwen3_vl | mechanism | spatial | 18 | 0.2304 |
| qwen3_vl | mechanism | feature | 16 | 0.5255 |
