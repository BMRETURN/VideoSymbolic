# VideoSymbolic 四实验汇报（自动生成）

## 1. 实验设置

- 运行目录：`/home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/outputs/videosm_understanding_smoke_all_20260420_104617`
- 模型：`['unknown_model']`
- checkpoints_root：`/home/storage/wenbinxing/checkpoints`
- pipeline：`{'run_controlled_eval': True, 'run_rsa': True, 'run_cma': True, 'run_intervention': True, 'run_real_eval': False, 'run_pca': True, 'run_pca_relative_absolute': False, 'build_report': True}`
- 数据：controlled-only（按配置跳过 real），PCA 默认使用 last token
- PCA 范围：仅 mechanism（Figure1b），relative/absolute 已跳过

## 2. 大规模数据审计

### 2.1 任务级 left/right 平衡

| task_type | left | right | total | right_ratio |
|---|---:|---:|---:|---:|
| attribute_tracking | 2 | 2 | 4 | 50.00% |
| interaction_id | 1 | 1 | 2 | 50.00% |
| spatial_tracking | 2 | 2 | 4 | 50.00% |
| temporal_order | 2 | 2 | 4 | 50.00% |

### 2.2 轨迹模板分布

| motion_template | count | ratio |
|---|---:|---:|
| diagonal | 1 | 25.00% |
| linear_h | 1 | 25.00% |
| pause_then_move | 1 | 25.00% |
| zigzag | 1 | 25.00% |

### 2.3 场景-轨迹联合分布

| scenario | diagonal | linear_h | pause_then_move | zigzag | total |
|---|---:|---:|---:|---:|---:|
| object | 1 | 0 | 1 | 0 | 2 |
| person | 0 | 1 | 0 | 1 | 2 |

## 3. 四实验结果总览

| 模型 | Controlled Acc | RSA(Last-Spatial Best) | CMA Top Head(max) | Intervention Flip Acc | PCA Mechanism(temporal/spatial/feature) |
|---|---:|---|---|---:|---|

## 4. PCA 详细分析

### 4.1 Figure1b 风格（mechanism）

| 模型 | temporal 代表层 | spatial 代表层 | feature 代表层 | temporal 分离度 | spatial 分离度 | feature 分离度 |
|---|---:|---:|---:|---:|---:|---:|


## 5. RSA 结果与结论

| 模型 | mention-temporal | mention-spatial | mention-attribute | last-temporal | last-spatial | last-attribute | valid_samples |
|---|---|---|---|---|---|---|---:|

结论模板：若 last-spatial / last-attribute 在中后层达到更高相关，说明该层段更强编码空间与属性可分性。

## 6. CMA 头部排名与关键层段

| 模型 | temporal_id_retrieval Top1 | temporal_id_selection Top1 | feature_retrieval Top1 | max_across_conditions Top1 |
|---|---|---|---|---|

## 7. Intervention 指标与案例

| 模型 | flip_accuracy | num_valid_samples | num_success |
|---|---:|---:|---:|

## 8. 论文对齐与差异说明

- 对齐点：四实验框架保持 RSA / CMA / Intervention / PCA，PCA 使用全层扫描并自动选代表层。
- 差异点：本实现为视频扩展版，输入模态与论文图像版存在统计分布差异。
- 本次运行约束：仅 controlled 管线（按配置 `run_real_eval=false`），并固定两模型。
- 结果解释建议：优先比较两模型在同一任务下的层位、分离度和干预翻转率，而非仅比较绝对值。

## 附录：PCA 分层分离度（CSV 快速摘要）

| 模型 | scope | metric | best_layer | best_score |
|---|---|---|---:|---:|
