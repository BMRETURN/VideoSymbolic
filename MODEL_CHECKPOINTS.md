# Open-Source Model Checkpoints List

本项目的所有实验均基于开源 **Qwen 视觉语言模型（VLM）** 权重，未修改模型权重文件，无需上传模型至 GitHub。在新服务器上复现时，只需将对应开源权重下载至同一个 `CHECKPOINTS_ROOT` 目录（例如 `./checkpoints` 或 `/data/Checkpoints`），并确保子目录名称与下表中的 **本地目录名** 严格一致即可。

模型加载注册表定义在：
- 视频理解主线：`code/videosm/understanding/video_runner.py`（`MODEL_SPECS`）
- 图像版复现实验：`code/reproduction/run_reproduction.py`（`MODEL_SPECS`）

---

## 1. 核心研究模型（主线 H0 / H1.x / H5.x 必选）

这 4 个模型覆盖了 `Summary/findings.md` 中所有已确认的受控合成实验（H1.x）与真实视频 NarrativeTrack 实验（H5.x）以及主图 `Summary/figures/fig_handoff_topology.pdf`：

| `model_key` | 本地目录名 (`<CHECKPOINTS_ROOT>/...`) | HuggingFace Repo ID | 参数量 | 约占磁盘 | 建议显存 (bf16) | 对应实验 |
|---|---|---|---|---|---|---|
| `qwen2_5_vl` | `Qwen2.5-VL-7B-Instruct` | [`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 7B | ~16 GB | 1×24 GB+ | H1.x 全系列、H5.0、H5.9、H5.10 |
| `qwen3_vl_2b_instruct` | `Qwen3-VL-2B-Instruct` | [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 2B | ~5 GB | 1×12 GB+ | H0、H1.x、H1.15、H5.7、H5.8 |
| `qwen3_vl_8b_instruct` | `Qwen3-VL-8B-Instruct` | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 8B | ~17 GB | 1×24 GB+ | H5.4、H5.5、H5.6 |
| `qwen3_vl_32b_instruct` | `Qwen3-VL-32B-Instruct` | [`Qwen/Qwen3-VL-32B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | 32B | ~65 GB | 2×48 GB 或 1×80 GB | H1.15–H1.17b、H5.1–H5.3 |

---

## 2. 扩展 / 兼容模型（可选）

以下模型已在 `MODEL_SPECS` 中注册，用于 Thinking 模式对比、早期图像版复现（`code/reproduction/`）或 Qwen3.5 扩展测试，按需下载：

| `model_key` | 本地目录名 (`<CHECKPOINTS_ROOT>/...`) | HuggingFace Repo ID | 参数量 | 用途说明 |
|---|---|---|---|---|
| `qwen3_vl_2b_thinking` | `Qwen3-VL-2B-Thinking` | [`Qwen/Qwen3-VL-2B-Thinking`](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking) | 2B | H0 Thinking 模式对比 |
| `qwen3_vl_8b_thinking` | `Qwen3-VL-8B-Thinking` | [`Qwen/Qwen3-VL-8B-Thinking`](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking) | 8B | Thinking 扩展 |
| `qwen3_vl_32b_thinking` | `Qwen3-VL-32B-Thinking` | [`Qwen/Qwen3-VL-32B-Thinking`](https://huggingface.co/Qwen/Qwen3-VL-32B-Thinking) | 32B | Thinking 扩展 |
| `qwen2_vl` | `Qwen2-VL-7B-Instruct` | [`Qwen/Qwen2-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) | 7B | 早期 `reproduction` / `understanding` 兼容 |
| `qwen3_vl` | `Qwen3-VL-4B-Instruct` | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 4B | 早期 `reproduction` / `understanding` 兼容 |
| `qwen3_5` | `Qwen3.5-4B` | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | 4B | `reproduction` / Qwen3.5 测试 |
| `qwen3_5_9b` | `Qwen3.5-9B` | [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) | 9B | Qwen3.5 9B 扩展 |

---

## 3. 期望的目录结构

```text
<CHECKPOINTS_ROOT>/
├── Qwen2.5-VL-7B-Instruct/
├── Qwen3-VL-2B-Instruct/
├── Qwen3-VL-8B-Instruct/
├── Qwen3-VL-32B-Instruct/
└── ... (按需下载的可选模型)
```

---

## 4. 一键下载方式

### 方法 A：使用仓库自带脚本（推荐）

```bash
# 下载全部 4 个核心研究模型到 ./checkpoints
bash scripts/download_checkpoints.sh ./checkpoints core

# 或者只下载指定模型（例如 2B + 7B + 8B）
bash scripts/download_checkpoints.sh ./checkpoints Qwen3-VL-2B-Instruct Qwen2.5-VL-7B-Instruct Qwen3-VL-8B-Instruct

# 如果在国内网络环境，可先设置镜像站：
HF_ENDPOINT=https://hf-mirror.com bash scripts/download_checkpoints.sh ./checkpoints core
```

### 方法 B：使用 `huggingface-cli` 手动下载

```bash
CHECKPOINTS_ROOT=./checkpoints
mkdir -p "$CHECKPOINTS_ROOT"

for MODEL in \
  Qwen2.5-VL-7B-Instruct \
  Qwen3-VL-2B-Instruct \
  Qwen3-VL-8B-Instruct \
  Qwen3-VL-32B-Instruct
do
  huggingface-cli download "Qwen/${MODEL}" \
    --local-dir "${CHECKPOINTS_ROOT}/${MODEL}"
done
```

### 方法 C：使用 ModelScope（国内服务器备选）

```bash
pip install modelscope
modelscope download --model Qwen/Qwen2.5-VL-7B-Instruct --local_dir ./checkpoints/Qwen2.5-VL-7B-Instruct
modelscope download --model Qwen/Qwen3-VL-2B-Instruct   --local_dir ./checkpoints/Qwen3-VL-2B-Instruct
modelscope download --model Qwen/Qwen3-VL-8B-Instruct   --local_dir ./checkpoints/Qwen3-VL-8B-Instruct
modelscope download --model Qwen/Qwen3-VL-32B-Instruct  --local_dir ./checkpoints/Qwen3-VL-32B-Instruct
```
