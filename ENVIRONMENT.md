# Environment Setup & Server Migration Guide

本文档用于在新服务器上完整复刻 `VideoSymbolic` 的运行环境、数据集与模型权重路径，确保所有单元测试、受控实验（H0 / H1.x）、真实视频实验（H5.x）和图表复现脚本均可直接运行。

---

## 1. 硬件与系统要求

- **操作系统**：Linux (x86_64)
- **CUDA 驱动**：支持 CUDA 12.4 及以上（PyTorch 编译版本为 `cu124`）
- **GPU 显存建议**：
  - `Qwen3-VL-2B-Instruct`：单卡 ≥ 12 GB（如 RTX 3090/4090/A100/L40S）
  - `Qwen2.5-VL-7B-Instruct` / `Qwen3-VL-8B-Instruct`：单卡 ≥ 24 GB
  - `Qwen3-VL-32B-Instruct`：单卡 80 GB（A100/H100）或 2×48 GB（代码已通过 `device_map="auto"` 支持多卡自动切分）
- **磁盘空间**：
  - 代码与实验总结：< 200 MB
  - 数据集（NarrativeTrack 解压后含 tar 包）：~6 GB（解压完可按需删除 `videos.tar` 降至 ~3 GB）
  - 核心 4 个模型权重合计：~105 GB

---

## 2. 创建 Python / Conda 环境

### 方式 A：使用 `environment.yml` 一步创建（推荐）

```bash
conda env create -f environment.yml
conda activate vsm
```

### 方式 B：手动创建（如网络或镜像源需自定义）

```bash
conda create -n vsm python=3.10.20 -y
conda activate vsm

# 1. 安装 PyTorch 2.6.0 + CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. 安装其余依赖
pip install -r requirements.txt
```

### 关键版本兼容性说明

请尽量保持以下核心依赖版本与原实验环境一致：

| 组件 | 锁定版本 | 原因说明 |
|---|---|---|
| `python` | `3.10.20` | 兼容所有依赖包 |
| `torch` | `2.6.0+cu124` | 主线推理与 hook 干预依赖 |
| `transformers` | `5.3.0` | 支持 Qwen3-VL / Qwen3.5；`video_runner.py` 针对 5.3.0 的 `Qwen2_5_VLProcessor` 做了显式构造兼容 |
| `av` (PyAV) | `17.0.0` | **必须安装**：`video_runner.py` 强制使用 PyAV 后端解码长视频，规避 `torchvision` 长视频解码失败问题 |
| `accelerate` | `1.13.0` | 支持 32B 模型 `device_map="auto"` 多卡加载 |
| `huggingface_hub` | `1.27.0` | 支持高速 Xet 下载数据集与模型 |

---

## 3. 恢复数据集（来自 HuggingFace Dataset）

所有真实视频数据集已打包上传至 HuggingFace Dataset：
**[https://huggingface.co/datasets/BMReturn/VideoSymbolic](https://huggingface.co/datasets/BMReturn/VideoSymbolic)**

在项目根目录下执行一键脚本：

```bash
bash scripts/setup_data.sh
```

脚本会自动完成：
1. 从 `BMReturn/VideoSymbolic` 下载 `NarrativeTrack/` 和 `TOC-Bench/` 至 `./data/`；
2. 校验 `data/NarrativeTrack/videos.tar` 的 SHA-256（期望值：`ecb8542085650fc2dc9b5c8aa983d22387f8d7a27bf86920c607d89be7f535c4`）；
3. 解压出 406 个 MP4 视频到 `./data/NarrativeTrack/videos/`。

> **说明**：受控合成视频数据集（`temporal-binding-v2` / `controlled`）由代码按固定随机种子确定性生成，无需额外下载。

---

## 4. 下载开源模型权重

详见 [`MODEL_CHECKPOINTS.md`](./MODEL_CHECKPOINTS.md)。一键下载 4 个核心模型至 `./checkpoints`：

```bash
bash scripts/download_checkpoints.sh ./checkpoints core
```

---

## 5. 新服务器路径配置迁移

历史 YAML 配置文件（位于 `code/videosm/understanding/configs/`）中记录了原服务器的绝对路径（如 `/home/lthpc/student/xwb/VideoSymbolic`、`/home/lthpc/student/xwb/Checkpoints` 或早期 `/home/storage/wenbinxing/...`）。

在新服务器上运行任意 YAML 配置前，请检查并更新以下 4 个字段：
- `runtime.output_dir`：实验输出目录（例如 `<NEW_REPO_ROOT>/code/videosm/understanding/outputs`）
- `runtime.cuda_visible_devices`：目标 GPU 编号（如 `"0"` 或 `"0,1"`）
- `model.checkpoints_root`：模型权重根目录（例如 `<NEW_REPO_ROOT>/checkpoints`）
- `data.real.data_root`：真实视频数据路径（例如 `<NEW_REPO_ROOT>/data/NarrativeTrack`）
- `reporting.summary_dir`（如有）：报告目录（例如 `<NEW_REPO_ROOT>/Summary`）

若需批量替换 `configs/` 中原服务器的 `/home/lthpc/student/xwb` 路径前缀，可在新服务器上运行（先备份或检查 diff）：

```bash
NEW_REPO_ROOT="$(pwd)"
NEW_CKPT_ROOT="$(pwd)/checkpoints"

# 示例：批量替换 research_*.yaml 中的原服务器路径
sed -i "s|/home/lthpc/student/xwb/VideoSymbolic|${NEW_REPO_ROOT}|g" code/videosm/understanding/configs/research_*.yaml
sed -i "s|/home/lthpc/student/xwb/Checkpoints|${NEW_CKPT_ROOT}|g" code/videosm/understanding/configs/research_*.yaml
```

---

## 6. 环境与数据自检

### 6.1 检查依赖与 GPU

```bash
conda activate vsm
python -c "
import torch, transformers, av, huggingface_hub
print('Torch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())
print('Transformers:', transformers.__version__)
print('PyAV:', av.__version__)
"
```

### 6.2 运行单元测试（无需 GPU / 模型权重）

```bash
conda activate vsm
python -m unittest discover -s code/videosm/understanding/tests -p "test_*.py"
```

### 6.3 复现论文主图（无需 GPU / 模型权重）

```bash
conda activate vsm
python Summary/figures/gen_fig_handoff_topology.py
```

### 6.4 快速端到端验证（需要 GPU + 对应模型权重）

```bash
conda activate vsm
CUDA_VISIBLE_DEVICES=0 python code/videosm/understanding/run_video_understanding.py \
  --config code/videosm/understanding/configs/research_h5_narrativetrack_smoke.yaml
```
