# Video Symbolic Mechanism (Phase-1: Understanding Models)

本目录实现视频理解模型上的视觉符号机制探索框架，覆盖 3 个模型：

- `Qwen2-VL-7B-Instruct`
- `Qwen3-VL-4B-Instruct`
- `Qwen3.5-4B`

目标是把 `reproduction` 中图像版机制分析扩展到视频时空场景，重点分析：

- 时序 ID 机制（跨帧追踪、遮挡后重识别）
- 空间关系机制（最终位置/关系选择）
- 镜头运动鲁棒性（static / pan / jitter）

## 1. 代码结构

- `run_video_understanding.py`：总入口，负责数据构建、三模型调度、结果汇总。
- `video_runner.py`：统一三模型视频推理、hidden states 提取、attention head patch。
- `data_controlled.py`：可控视频生成（对象ID + 人物代理ID）与 CMA 配对清单。
- `data_real_mybenchmark.py`：接入 `Mybenchmark/video_real`，输出统一 real manifest。
- `probe_rsa_video.py`：视频版 RSA（temporal_id / spatial_position / entity_attribute）。
- `probe_cma_video.py`：视频版 CMA（三条件）。
- `probe_intervention_video.py`：基于 top-K heads 的加性干预与 prototype bank 导出。
- `eval_tasks.py`：受控任务和真实数据分层评估。
- `configs/quick.yaml`：快速验证配置。
- `configs/mvp.yaml`：MVP规模配置。

## 2. 运行方式

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/quick.yaml
```

MVP 配置：

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/mvp.yaml
```

## 3. 输出文件（关键）

每次运行会在 `outputs/<experiment>_<timestamp>/` 下生成：

- `data_controlled/controlled_manifest.jsonl`
- `data_real/real_manifest.jsonl`
- `<model>/rsa_video.json`
- `<model>/cma_video_temporal_id_retrieval.json`
- `<model>/cma_video_temporal_id_selection.json`
- `<model>/cma_video_feature_retrieval.json`
- `<model>/intervention_video.json`
- `<model>/head_ranking.json`
- `<model>/prototype_bank.npz`
- `<model>/intervention_report.json`
- `summary_all_models.json`

## 4. 任务与机制映射

受控视频任务：

- `spatial_tracking`：最终位置（left/right）
- `attribute_tracking`：最终属性（颜色）
- `temporal_order`：跨时间顺序（yes/no）
- `interaction_id`（person 场景）：先交互实体（EntityA/EntityB）

机制探针：

- RSA：比较 mention token 与 answer前 token 的时序/空间/属性编码趋势。
- CMA：
  - `temporal_id_retrieval`
  - `temporal_id_selection`
  - `feature_retrieval`
- Intervention：`o_h + alpha*(d_t - d_o)`，评估 flip 成功率。

## 5. 已锁定约束

- 第一阶段只做视频理解模型。
- 真实数据默认：`/home/storage/wenbinxing/Mybenchmark/video_real`
- 默认 focus 类型：`type_id [4, 7, 8, 1, 6]`
- 运行环境：`vsm` + `CUDA_VISIBLE_DEVICES=2`

