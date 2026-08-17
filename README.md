# VideoSymbolic

VideoSymbolic 是一个面向视觉语言模型（Vision-Language Models, VLMs）的视觉符号机制研究项目。当前仓库主要包含两条实验线：

1. 复现图像场景中的 Visual Symbolic Mechanisms 实验。
2. 将图像版机制分析扩展到视频理解模型，研究跨帧实体 ID、空间关系、属性绑定和可解释性干预。

项目计划上传至：[BMRETURN/VideoSymbolic](https://github.com/BMRETURN/VideoSymbolic)

## 项目目标

本项目关注的问题不是单纯的视频问答准确率，而是模型内部是否形成了可分析、可干预的“符号式”视觉表征。核心研究问题包括：

- 模型是否能在视频中稳定追踪同一实体的 temporal identity。
- 位置、实体 ID、颜色/属性等信息是否在 hidden states 或 attention heads 中形成可分离表征。
- 关键 attention heads 是否能通过 CMA 和 intervention 方式被定位并因果操控。
- 图像版 Visual Symbolic Mechanisms 是否能迁移到视频时空场景。

## 目录结构

```text
VideoSymbolic/
├── Reference/                         # 相关论文与参考资料
├── code/
│   ├── reproduction/                  # 图像版 Visual Symbolic Mechanisms 复现实验
│   ├── qwen_test/                     # Qwen 系列模型的简单测试脚本与样例文件
│   └── videosm/
│       ├── understanding/             # 视频理解模型上的机制分析主线
│       ├── generation/                # 视频生成相关探索代码
│       └── unified/                   # 统一实验接口探索
└── 组会/                              # 阶段性汇报材料
```

更详细的子模块说明可查看：

- `code/reproduction/README.md`
- `code/videosm/understanding/README.md`
- `code/videosm/understanding/EXPERIMENT_GUIDE_ZH.md`

## 主要实验模块

### 1. 图像版复现实验

路径：`code/reproduction/`

该部分实现对 Visual Symbolic Mechanisms 论文主线实验的复现，包括：

- 合成场景描述数据生成
- 场景描述任务评估
- RSA（position / feature representation）分析
- CMA 三条件 head-level 因果打分
- 基于 position-ID prototype 的加性干预

### 2. 视频理解机制分析

路径：`code/videosm/understanding/`

该部分是当前项目的重点，目标是把图像版机制分析扩展到视频场景。主入口为：

```bash
code/videosm/understanding/run_video_understanding.py
```

核心功能包括：

- Controlled 视频数据生成：clean / swap_id / swap_feat
- Real video benchmark manifest 构建
- 视频理解任务评估
- Video RSA：temporal_id / spatial_position / entity_attribute
- Video CMA：temporal_id_retrieval / temporal_id_selection / feature_retrieval
- Top heads 排名与 prototype bank 导出
- Attention head intervention 与 flip accuracy 评估
- PCA 机制可视化分析

## 支持模型

当前代码主要围绕 Qwen 系列视觉语言模型展开，支持或已测试的模型包括：

| model key | checkpoint 名称 |
|---|---|
| `qwen2_vl` | `Qwen2-VL-7B-Instruct` |
| `qwen2_5_vl` | `Qwen2.5-VL-7B-Instruct` |
| `qwen3_vl` | `Qwen3-VL-4B-Instruct` |
| `qwen3_5` | `Qwen3.5-4B` |

默认 checkpoint 根目录：

```text
/home/storage/wenbinxing/checkpoints
```

## Conda 环境信息

当前项目使用的 conda 环境为：

```bash
conda activate vsm
```

本地环境路径：

```text
/home/wenbinxing/anaconda3/envs/vsm
```

### 核心版本

| 组件 | 版本 |
|---|---|
| Python | `3.10.20` |
| PyTorch | `2.6.0+cu124` |
| CUDA build | `12.4` |
| transformers | `5.3.0` |
| accelerate | `1.13.0` |
| tokenizers | `0.22.2` |
| numpy | `2.2.6` |
| pandas | `2.3.3` |
| scipy | `1.15.3` |
| scikit-learn | `1.7.2` |
| pillow | `12.0.0` |
| matplotlib | `3.10.8` |
| pyyaml | `6.0.3` |
| av | `17.0.0` |
| torchvision | `0.21.0+cu124` |
| tqdm | `4.67.3` |

建议运行前先加载 conda 初始化脚本：

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm
```

## 快速运行

### 视频理解 quick 配置

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm

CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/quick.yaml
```

### 视频理解 MVP 配置

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm

CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/run_video_understanding.py \
  --config /home/storage/wenbinxing/VideoSymbolic/code/videosm/understanding/configs/mvp.yaml
```

### 图像版复现实验 quick 配置

```bash
source /home/wenbinxing/anaconda3/etc/profile.d/conda.sh
conda activate vsm

CUDA_VISIBLE_DEVICES=2 python /home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py \
  --models qwen2_vl qwen3_vl qwen3_5 \
  --quick \
  --checkpoints-root /home/storage/wenbinxing/checkpoints \
  --output-dir /home/storage/wenbinxing/VideoSymbolic/code/reproduction/outputs_quick_all3
```

## 输出文件

视频理解实验每次运行会在配置中的 `output_dir` 下生成一个带时间戳的目录，例如：

```text
code/videosm/understanding/outputs/<experiment_name>_<YYYYmmdd_HHMMSS>/
```

常见输出包括：

- `run_meta.json`：运行配置与元信息
- `run.log`：运行日志
- `data_controlled/`：受控视频数据与 manifest
- `data_real/`：真实视频 benchmark manifest
- `<model_key>/controlled_eval.json`：受控任务评估结果
- `<model_key>/real_eval.json`：真实任务评估结果
- `<model_key>/rsa_video.json`：Video RSA 分析结果
- `<model_key>/cma_video_*.json`：Video CMA 三条件结果
- `<model_key>/head_ranking.json`：关键 heads 排名
- `<model_key>/prototype_bank.npz`：干预原型向量
- `<model_key>/intervention_report.json`：干预实验汇总
- `summary_all_models.json`：多模型总览

## 配置文件

视频理解主线的常用配置位于：

```text
code/videosm/understanding/configs/
```

其中：

- `quick.yaml`：快速流程验证，样本量小，适合检查环境与代码是否可跑通。
- `mvp.yaml`：中等规模实验配置，适合生成较稳定的阶段性结果。
- `large_4exp_qwen25_qwen3_controlled.yaml`：更大规模/多模型受控实验配置。

## 数据与设备约束

- 默认真实视频数据路径：`/home/storage/wenbinxing/Mybenchmark/video_real`
- 默认模型 checkpoint 路径：`/home/storage/wenbinxing/checkpoints`
- 默认 GPU 设置：`CUDA_VISIBLE_DEVICES=2`
- 默认推理精度：`bfloat16`

如果迁移到其他机器，需要同步修改 YAML 配置中的：

- `runtime.output_dir`
- `runtime.cuda_visible_devices`
- `model.checkpoints_root`
- `data.real.data_root`

## 备注

当前仓库包含部分已经生成的实验输出、样例图片/视频与阶段性汇报材料。若上传 GitHub 时需要减小仓库体积，建议在提交前检查并按需移动或忽略大型输出目录。
