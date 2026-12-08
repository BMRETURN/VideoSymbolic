# VideoSymbolic

**VideoSymbolic** 是一个面向视觉语言模型（Vision-Language Models, VLMs）的**时间实体绑定电路与视觉符号机制（Temporal Binding Circuits & Visual Symbolic Mechanisms）**研究项目。

- **代码仓库**：[https://github.com/BMRETURN/VideoSymbolic](https://github.com/BMRETURN/VideoSymbolic)
- **数据集仓库（HuggingFace Dataset）**：[https://huggingface.co/datasets/BMReturn/VideoSymbolic](https://huggingface.co/datasets/BMReturn/VideoSymbolic)
- **模型权重清单**：[`MODEL_CHECKPOINTS.md`](./MODEL_CHECKPOINTS.md)
- **环境配置与迁移指南**：[`ENVIRONMENT.md`](./ENVIRONMENT.md)

---

## 1. 研究内容与核心发现

本项目包含两条主线：

1. **图像版 Visual Symbolic Mechanisms 复现**（`code/reproduction/`）：复现图像场景下的场景描述评估、RSA 表征分析、三条件 Head-level CMA 以及 position-ID prototype 干预。
2. **视频理解模型的时间实体绑定电路研究**（`code/videosm/understanding/` & `Summary/`）：
   - 通过去泄漏的受控合成视频（`temporal-binding-v2`，H0 / H1.x）与真实 Web 视频基准（NarrativeTrack，H5.x），使用逐头 CMA、残差流 token-region patching（video tokens vs. post-video text tokens）与 held-out 因果干预，系统研究 VideoLM 如何跨帧追踪实体身份并绑定属性。
   - **已确认的核心机制结论**（详见 [`Summary/findings.md`](./Summary/findings.md) 与 [`Summary/00_research_charter.md`](./Summary/00_research_charter.md)）：
     - **Video-to-Text Causal Handoff**：时间实体指针先驻留在早期/中层的视频 token 残差流中，随后转移至晚层 post-video 文本 token 残差流并独立主导最终答案生成。
     - **Transition Coherence Requirement**：在交接过渡层（如 Qwen3-VL-32B 的 L44/L48、Qwen3-VL-8B 的 L16、Qwen3-VL-2B 的 L12、Qwen2.5-VL-7B 的过渡区），单独替换 video 或 text 区域均可能失败甚至产生离分布输出，而联合替换（joint video+text）可 100% 恢复答案。
     - **跨尺度与跨代拓扑差异**：独立确认了 Qwen3-VL-2B / 8B / 32B 与 Qwen2.5-VL-7B 的交接深度拓扑（见 `Summary/figures/fig_handoff_topology.png`）。
     - **架构感知干预约束**：对于含 deepstack 视觉重注入（如 Qwen3-VL 在 L0/L1/L2 后注入）的架构，激活替换必须位于最终模态注入点之后才构成完整的全状态干预（H5.2a）。

---

## 2. 目录结构

```text
VideoSymbolic/
├── README.md                          # 项目总览与快速复现入口（本文件）
├── ENVIRONMENT.md                     # 详细环境配置、路径迁移与自检指南
├── MODEL_CHECKPOINTS.md               # 所有开源模型权重清单与下载命令
├── environment.yml                    # Conda 环境定义（vsm, Python 3.10 + PyTorch 2.6 cu124）
├── requirements.txt                   # Pip 依赖版本锁定文件
├── scripts/
│   ├── setup_data.sh                  # 一键从 HuggingFace 下载并解压数据集至 ./data
│   └── download_checkpoints.sh        # 一键下载 Qwen-VL 开源权重至 ./checkpoints
├── code/
│   ├── reproduction/                  # 图像版 Visual Symbolic Mechanisms 复现实验
│   ├── qwen_test/                     # Qwen 系列模型基础推理测试脚本
│   └── videosm/
│       ├── understanding/             # 视频理解机制分析主线（数据生成、评估、RSA/CMA、残差流干预、分析与单测）
│       ├── generation/                # 视频生成探索代码
│       └── unified/                   # 统一实验接口探索
├── Summary/                           # 研究章程、实验日志、各阶段（H0/H1.x/H5.x）汇总结果与论文图表
│   ├── 00_research_charter.md         # 研究计划与控制项标准
│   ├── findings.md                    # 汇总研究发现
│   ├── data_requirements.md           # 数据需求、校验哈希与获取说明
│   ├── experiments/                   # H0 / H1 / H5 确认性实验 JSON 汇总
│   └── figures/                       # 论文主图脚本与渲染产物（fig_handoff_topology）
├── Reference/                         # 相关参考论文 PDF
├── 组会/                              # 阶段性组会汇报材料
└── data/                              # （由 scripts/setup_data.sh 恢复，不纳入 Git）
    ├── NarrativeTrack/                # 完整验证版（1,006 QA，406 个视频）
    └── TOC-Bench/                     # 部分视频快照（完整版下载说明见 HF Dataset 页面）
```

更多模块内部文档：
- `code/reproduction/README.md`
- `code/videosm/understanding/README.md`
- `code/videosm/understanding/EXPERIMENT_GUIDE_ZH.md`

---

## 3. 新服务器快速复刻（4 步跑通）

```bash
# Step 1: 克隆代码仓库
git clone https://github.com/BMRETURN/VideoSymbolic.git
cd VideoSymbolic

# Step 2: 创建并激活 Conda 环境（Python 3.10 + PyTorch 2.6 cu124 + transformers 5.3.0 + PyAV 17.0.0）
conda env create -f environment.yml
conda activate vsm

# Step 3: 从 HuggingFace 恢复数据集（自动校验 SHA-256 并解压 NarrativeTrack）
bash scripts/setup_data.sh

# Step 4: 下载核心开源模型权重（默认至 ./checkpoints，国内可加 HF_ENDPOINT=https://hf-mirror.com）
bash scripts/download_checkpoints.sh ./checkpoints core
```

> 详细的依赖版本说明、多卡显存要求、YAML 路径批量替换命令与常见问题排查，请阅读 [`ENVIRONMENT.md`](./ENVIRONMENT.md) 和 [`MODEL_CHECKPOINTS.md`](./MODEL_CHECKPOINTS.md)。

---

## 4. 常用运行命令

### 4.1 单元测试与主图复现（无需 GPU）

```bash
conda activate vsm

# 运行视频理解模块单元测试
python -m unittest discover -s code/videosm/understanding/tests -p "test_*.py"

# 从 Summary/experiments/H5_real_video/ 重新生成主图
python Summary/figures/gen_fig_handoff_topology.py
```

### 4.2 视频理解主线实验（需先按新机器修改 YAML 内路径）

```bash
conda activate vsm

# 快速流程验证（受控合成数据）
CUDA_VISIBLE_DEVICES=0 python code/videosm/understanding/run_video_understanding.py \
  --config code/videosm/understanding/configs/quick.yaml

# NarrativeTrack 真实视频 smoke 验证
CUDA_VISIBLE_DEVICES=0 python code/videosm/understanding/run_video_understanding.py \
  --config code/videosm/understanding/configs/research_h5_narrativetrack_smoke.yaml
```

### 4.3 残差流 Handoff / Coherence 确认实验示例（H5 系列）

各阶段独立 probe 与 analysis 脚本均位于 `code/videosm/understanding/`（如 `probe_h53_independent_handoff_coherence.py`、`probe_h56_qwen3_8b_independent_handoff.py`、`probe_h58_qwen3_2b_independent_handoff.py`、`probe_h510_qwen25_7b_independent_handoff.py`），可直接通过 `--help` 查看所有参数并传入新机器的 `--checkpoints-root` 与 `--data-root`：

```bash
python code/videosm/understanding/probe_h510_qwen25_7b_independent_handoff.py --help
```

### 4.4 图像版复现实验

```bash
conda activate vsm

CUDA_VISIBLE_DEVICES=0 python code/reproduction/run_reproduction.py \
  --models qwen2_vl qwen3_vl qwen3_5 \
  --quick \
  --checkpoints-root ./checkpoints \
  --output-dir ./code/reproduction/outputs_quick_all3
```

---

## 5. 数据与存储约定

- **GitHub 仓库**：保存完整代码、YAML 配置、单元测试、论文参考资料、研究日志、`Summary/experiments/` 确认性实验汇总 JSON 以及论文图表。
- **HuggingFace Dataset (`BMReturn/VideoSymbolic`)**：托管大型真实视频数据集（`NarrativeTrack` 完整版 2.92 GB + `TOC-Bench` 部分快照），不进入 Git。
- **开源模型权重**：按 [`MODEL_CHECKPOINTS.md`](./MODEL_CHECKPOINTS.md) 从官方 HuggingFace / ModelScope 下载，不进入 Git。
