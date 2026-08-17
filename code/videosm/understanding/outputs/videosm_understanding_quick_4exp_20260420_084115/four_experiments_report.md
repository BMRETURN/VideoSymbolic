# VideoSymbolic 四实验汇报txun

## 1. 实验设置

- 运行目录：`/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_quick_4exp_20260420_084115`
- 模型：`['qwen2_5_vl', 'qwen3_vl']`
- checkpoints_root：`/home/storage/wenbinxing/checkpoints`
- pipeline：`{'run_controlled_eval': True, 'run_rsa': True, 'run_cma': True, 'run_intervention': True, 'run_real_eval': False, 'run_pca': True, 'build_report': True}`
- 数据：controlled-only（按配置跳过 real），PCA 默认使用 last token
- PCA 范围：mechanism（Figure1b） + relative/absolute（Figure26）

## 2. 大规模数据审计

## 3. 四实验结果总览

| 模型 | Controlled Acc | RSA(Last-Spatial Best) | CMA Top Head(max) | Intervention Flip Acc | PCA Mechanism(temporal/spatial/feature) |
|---|---:|---|---|---:|---|
| qwen2_5_vl | 66.67% | L0 (0.0000) | L3-H1 (0.0469) | 25.00% | T=18, S=18, F=14 |
| qwen3_vl | 66.67% | L0 (0.0000) | L0-H0 (0.0417) | 50.00% | T=24, S=18, F=16 |

## 4. PCA 详细分析

### 4.1 Figure1b 风格（mechanism）

| 模型 | temporal 代表层 | spatial 代表层 | feature 代表层 | temporal 分离度 | spatial 分离度 | feature 分离度 |
|---|---:|---:|---:|---:|---:|---:|
| qwen2_5_vl | 18 | 18 | 14 | 0.7008 | 0.1884 | 0.4727 |
| qwen3_vl | 24 | 18 | 16 | 0.7186 | 0.2120 | 0.4802 |

- `qwen2_5_vl` mechanism scatter panel:
![qwen2_5_vl mechanism scatter](qwen2_5_vl/pca/figure1b_scatter_panel.png)
- `qwen2_5_vl` mechanism layer-score curve:
![qwen2_5_vl mechanism curve](qwen2_5_vl/pca/figure1b_layer_scores.png)
- `qwen3_vl` mechanism scatter panel:
![qwen3_vl mechanism scatter](qwen3_vl/pca/figure1b_scatter_panel.png)
- `qwen3_vl` mechanism layer-score curve:
![qwen3_vl mechanism curve](qwen3_vl/pca/figure1b_layer_scores.png)

### 4.2 Figure26 风格（relative / absolute）

| 模型 | AllObjects(relative/absolute/feature) | CentralObject(relative/absolute/feature) |
|---|---|---|
| qwen2_5_vl | R=1, A=18, F=26 | R=19, A=None, F=26 |
| qwen3_vl | R=2, A=19, F=21 | R=23, A=None, F=0 |

- `qwen2_5_vl` Figure26 all-objects scatter:
![qwen2_5_vl fig26 all scatter](qwen2_5_vl/pca/figure26_all_scatter_panel.png)
- `qwen2_5_vl` Figure26 all-objects layer-score curve:
![qwen2_5_vl fig26 all curve](qwen2_5_vl/pca/figure26_all_layer_scores.png)
- `qwen2_5_vl` Figure26 central-object scatter:
![qwen2_5_vl fig26 central scatter](qwen2_5_vl/pca/figure26_central_scatter_panel.png)
- `qwen2_5_vl` Figure26 central-object layer-score curve:
![qwen2_5_vl fig26 central curve](qwen2_5_vl/pca/figure26_central_layer_scores.png)
- `qwen3_vl` Figure26 all-objects scatter:
![qwen3_vl fig26 all scatter](qwen3_vl/pca/figure26_all_scatter_panel.png)
- `qwen3_vl` Figure26 all-objects layer-score curve:
![qwen3_vl fig26 all curve](qwen3_vl/pca/figure26_all_layer_scores.png)
- `qwen3_vl` Figure26 central-object scatter:
![qwen3_vl fig26 central scatter](qwen3_vl/pca/figure26_central_scatter_panel.png)
- `qwen3_vl` Figure26 central-object layer-score curve:
![qwen3_vl fig26 central curve](qwen3_vl/pca/figure26_central_layer_scores.png)

## 5. RSA 结果与结论

| 模型 | mention-temporal | mention-spatial | mention-attribute | last-temporal | last-spatial | last-attribute | valid_samples |
|---|---|---|---|---|---|---|---:|
| qwen2_5_vl | L3 (0.9997) | L0 (0.0000) | L27 (0.2118) | L20 (0.2370) | L0 (0.0000) | L0 (0.0032) | 24 |
| qwen3_vl | L0 (0.9999) | L0 (0.0000) | L2 (0.2089) | L21 (0.1455) | L0 (0.0000) | L32 (0.0222) | 24 |

结论模板：若 last-spatial / last-attribute 在中后层达到更高相关，说明该层段更强编码空间与属性可分性。

## 6. CMA 头部排名与关键层段

| 模型 | temporal_id_retrieval Top1 | temporal_id_selection Top1 | feature_retrieval Top1 | max_across_conditions Top1 |
|---|---|---|---|---|
| qwen2_5_vl | L1-H1 (0.0208) | L2-H2 (0.0312) | L3-H1 (0.0469) | L3-H1 (0.0469) |
| qwen3_vl | L0-H0 (0.0417) | L0-H0 (0.0417) | L2-H1 (0.0417) | L0-H0 (0.0417) |

## 7. Intervention 指标与案例

| 模型 | flip_accuracy | num_valid_samples | num_success |
|---|---:|---:|---:|
| qwen2_5_vl | 25.00% | 12 | 3 |
| qwen3_vl | 50.00% | 12 | 6 |

### qwen2_5_vl Intervention 案例

| group_id | base | flip_target | baseline_parsed | patched_parsed | success |
|---|---|---|---|---|---|
| object_0000 | right | left | right | right | False |
| object_0001 | right | left | right | right | False |
| object_0002 | right | left | left | left | True |
| object_0003 | right | left | right | right | False |
| object_0004 | right | left | left | left | True |
| object_0005 | right | left | right | right | False |
| person_0006 | right | left | left | left | True |
| person_0007 | right | left | right | right | False |

### qwen3_vl Intervention 案例

| group_id | base | flip_target | baseline_parsed | patched_parsed | success |
|---|---|---|---|---|---|
| object_0000 | right | left | left | left | True |
| object_0001 | right | left | right | right | False |
| object_0002 | right | left | left | left | True |
| object_0003 | right | left | right | right | False |
| object_0004 | right | left | left | left | True |
| object_0005 | right | left | right | right | False |
| person_0006 | right | left | left | left | True |
| person_0007 | right | left | right | right | False |

## 8. 论文对齐与差异说明

- 对齐点：四实验框架保持 RSA / CMA / Intervention / PCA，PCA 使用全层扫描并自动选代表层。
- 差异点：本实现为视频扩展版，输入模态与论文图像版存在统计分布差异。
- 本次运行约束：仅 controlled 管线（按配置 `run_real_eval=false`），并固定两模型。
- 结果解释建议：优先比较两模型在同一任务下的层位、分离度和干预翻转率，而非仅比较绝对值。

## 附录：PCA 分层分离度（CSV 快速摘要）

| 模型 | scope | metric | best_layer | best_score |
|---|---|---|---:|---:|
| qwen2_5_vl | mechanism | temporal | 18 | 0.7008 |
| qwen2_5_vl | mechanism | spatial | 18 | 0.1884 |
| qwen2_5_vl | mechanism | feature | 14 | 0.4727 |
| qwen2_5_vl | relative_absolute_all | feature | 26 | -0.0747 |
| qwen2_5_vl | relative_absolute_all | relative | 1 | -0.0213 |
| qwen2_5_vl | relative_absolute_all | absolute | 18 | 0.1146 |
| qwen2_5_vl | relative_absolute_central | feature | 26 | -0.1641 |
| qwen2_5_vl | relative_absolute_central | relative | 19 | 0.2516 |
| qwen3_vl | mechanism | temporal | 24 | 0.7186 |
| qwen3_vl | mechanism | spatial | 18 | 0.2120 |
| qwen3_vl | mechanism | feature | 16 | 0.4802 |
| qwen3_vl | relative_absolute_all | feature | 21 | -0.0756 |
| qwen3_vl | relative_absolute_all | relative | 2 | -0.0205 |
| qwen3_vl | relative_absolute_all | absolute | 19 | 0.0617 |
| qwen3_vl | relative_absolute_central | feature | 0 | -0.1135 |
| qwen3_vl | relative_absolute_central | relative | 23 | 0.3543 |
