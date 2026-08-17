# `run_reproduction.py` Code Readme

这份文档不是讲论文复现流程本身，而是专门解释代码
[run_reproduction.py](/home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py)
内部是怎么组织的、每一块在做什么、整段代码是如何串起来执行的。

## 1. 这个脚本的总体作用

`run_reproduction.py` 是整个 `reproduction` 目录的主入口脚本。它把论文里的几个关键实验做成了一个统一的可执行 pipeline，核心目标是：

1. 生成合成多目标图像数据
2. 让 Qwen 系列多模态模型完成 scene description 任务
3. 提取模型隐藏状态做 RSA 分析
4. 对注意力头做 CMA 风格的 activation patching
5. 基于 CMA 结果选头并做位置 ID 干预实验
6. 把每一步结果保存成 JSON 文件，供后续分析和作图

从代码角度看，这个脚本不是“一个实验函数”，而是一个“实验调度器 + 数据生成器 + 模型包装器 + 分析工具集合”。

---

## 2. 执行主线

整段代码最重要的执行路径只有一条：

1. `main()`
2. `build_args()`
3. 对每个模型调用 `run_one_model(...)`
4. `run_one_model(...)` 依次执行：
   - 生成 scene description 数据
   - 跑基础任务评估
   - 跑 RSA
   - 跑三种 CMA
   - 选 top-K 头
   - 估计位置 ID prototype
   - 跑 intervention
   - 写出 summary

所以如果你想读懂这份代码，最有效的方法不是从上往下逐行看，而是先看：

- `main`
- `run_one_model`
- `QwenRunner`

这三部分决定了脚本的主骨架。

---

## 3. 代码结构分层

这个脚本可以分成 6 层。

### 3.1 配置与常量层

对应代码开头：

- `ModelSpec`
- `MODEL_SPECS`
- `COLOR_RGB`
- `SHAPES_BASE`
- `SHAPES_PCA`

作用：

- 把三种模型的 checkpoint 名称和逻辑 key 统一管理
- 定义颜色和形状的绘制配置
- 让后续数据生成和模型切换不需要写死路径与类别

这部分本质上是“实验配置表”。

---

### 3.2 通用工具层

对应函数：

- `set_seed`
- `ensure_dir`
- `normalize_text`
- `extract_color_shape`

作用：

- `set_seed`：保证合成数据和随机采样可复现
- `ensure_dir`：统一创建输出目录
- `normalize_text`：对模型输出做小写化、去标点、压缩空格
- `extract_color_shape`：从自由文本输出里抽取颜色和形状标签

其中 `extract_color_shape` 很关键，因为这个脚本不是靠完全匹配整句文本来判断对错，而是只检查“颜色 + 形状”是否正确。这让评估更稳健，也更符合论文任务本质。

---

### 3.3 图像生成层

对应函数：

- `draw_shape`
- `grid_image_size`
- `grid_centers`
- `render_scene`
- `object_phrase`
- `prompt_scene_description`
- `make_scene_description_trials`

这一层负责把论文里的合成刺激图像直接生成出来。

#### `draw_shape`

这是底层绘图函数。输入是：

- `shape`
- `bbox`
- `color`

然后在 PIL 画布上绘制 circle、square、triangle、cross、star、heart。

它的角色相当于“对象渲染器”。

#### `grid_image_size` 和 `grid_centers`

这两个函数控制对象放在哪。

- `grid_image_size` 决定 2x2 和 3x3 网格画布大小
- `grid_centers` 计算每个网格位置的中心坐标

也就是说，模型看到的“位置差异”实际上是在这里被编码进图像的。

#### `render_scene`

它把一组对象列表 `objects` 画成一张完整图像。每个对象有：

- `position`
- `color`
- `shape`

这是生成单张图像的主函数。

#### `prompt_scene_description`

这个函数把“已知对象列表”拼成语言提示，例如：

`In this image there is a red square, a blue circle, and a`

也就是论文里 scene description 任务的 prompt 模板。

#### `make_scene_description_trials`

这是图像生成层里最重要的函数。它会：

1. 枚举 target object
2. 枚举 target position
3. 进行 K 次随机排列采样
4. 生成图像
5. 生成 prompt
6. 打包成 `Trial` 数据结构

这里实现的是论文 Appendix A.1 的核心思路：`K * N * N` 试验生成协议。

---

### 3.4 数据结构层

对应 dataclass：

- `Trial`
- `CMASample`

#### `Trial`

`Trial` 是整份脚本里最核心的数据单元。它保存一条标准实验样本所需的全部信息：

- 图像路径
- 网格大小
- 图中对象列表
- 哪些对象已经在 prompt 里出现
- 哪个对象是 target
- 正确颜色与形状标签

后面的 scene evaluation、RSA、intervention 都是在消费 `Trial`。

#### `CMASample`

`CMASample` 是专门为 CMA 服务的样本结构。它比 `Trial` 更偏“因果干预任务”：

- `c1`：原始上下文
- `c2`：donor 上下文
- `a1`：原答案
- `a1_star`：被 patch 后期望上升的答案
- `patch_token`：在哪个 token 位置进行 patch

也就是说，`Trial` 面向“普通任务样本”，`CMASample` 面向“干预样本”。

---

### 3.5 模型封装层：`QwenRunner`

这是整个脚本最关键的类。

如果只看一句话，可以把 `QwenRunner` 理解成：

“把三种 Qwen 多模态模型包装成统一接口，并额外提供隐藏状态提取和 attention head patching 能力的执行器。”

#### `__init__`

初始化时主要做三件事：

1. 根据 `model_key` 找 checkpoint
2. 记录 dtype 设置
3. 预留模型、processor、tokenizer、layers 等成员变量

#### `_resolve_dtype`

决定加载模型时使用 `bfloat16 / float16 / float32`。

#### `_resolve_input_device`

解决 `device_map="auto"` 下输入 tensor 该送到哪个设备的问题。

这一步很重要，因为脚本要求同时兼容：

- `CUDA_VISIBLE_DEVICES=2`
- `device_map="auto"`

#### `load`

这是 `QwenRunner` 的核心初始化函数。它会：

1. 按模型 key 选择正确的 Hugging Face 类
2. 加载模型和 processor
3. 找到 `language_model.layers`
4. 只保留存在 `self_attn` 的层
5. 推断 `num_layers / num_heads / head_dim`

这里有一个关键兼容逻辑：

- `Qwen2-VL` 和 `Qwen3-VL` 基本是标准 attention 层结构
- `Qwen3.5` 是混合结构，部分层不是 `self_attn`

所以代码没有假设“所有层都能 patch”，而是显式筛选 `self_attn` 层。这也是为什么 summary 里会同时保存：

- `total_text_layers`
- `num_layers`

前者是文本总层数，后者是实际可用于 attention head 干预的层数。

#### `make_inputs`

把单张图片和一段文本 prompt 包装成 processor 能接受的 multimodal chat 输入。

#### `generate`

标准推理接口。给定图像和 prompt，返回模型生成文本。

#### `forward_logits_and_hidden`

这是分析用接口。它不是只要答案，而是返回：

- `logits`
- `hidden_states`
- `input_ids`

RSA 主要依赖它。

#### `comma_positions`

这个函数专门用于 RSA。论文里除了看最后 token，还看 prompt 中每个 object description 后面的 comma token。这里就是用 tokenizer decode 的方式找到逗号 token 的位置。

#### `token_id_for_word`

把 `red`、`blue` 这种目标词映射到 token id，给 CMA 的 logits 差值计算使用。

#### `capture_layer_attn_input`

这是 patching 逻辑的基础函数。

它通过 `register_forward_pre_hook` 截获每层 attention 的 `o_proj` 输入，在某个指定 token 位置把向量缓存下来。

从机制上讲，它拿到的是：

- 某一层
- 某一个 token
- 所有 heads 拼起来之后的 attention 输出向量

后面再按 `head_dim` 切片，就能拿到单个 head 的表示。

#### `forward_with_single_head_patch`

这个函数是真正执行单头 patch 的地方。做法是：

1. 选定某一层某一头
2. 计算该 head 在 `o_proj` 输入里的切片区间
3. 用 hook 在前向时替换或加上 delta
4. 重新跑模型
5. 取最后 token 的 logits

这是 CMA 和 intervention 的底层执行器。

---

### 3.6 实验函数层

这一层是“拿 `QwenRunner` 做具体实验”。

#### `evaluate_scene_description`

最基础的任务评估函数。

流程：

1. 对每个 `Trial` 调用 `runner.generate`
2. 从输出文本里抽取颜色和形状
3. 与标注比对
4. 保存逐样本结果和总体 accuracy

这是整个 pipeline 的基础 sanity check。

#### `run_rsa`

这是表征分析部分。

它会：

1. 对每条 trial 提取所有层 hidden states
2. 收集 last token 向量
3. 收集 comma token 向量
4. 构造 model RSM
5. 构造 target position RSM
6. 构造 target feature RSM
7. 算 Pearson 相关

最后输出四组结果：

- `last_token_position_r`
- `last_token_feature_r`
- `prompt_token_position_r`
- `prompt_token_feature_r`

所以 `run_rsa` 的本质是：看不同层在不同 token 位置更像是在编码“位置”还是“特征”。

#### `make_cma_samples`

这个函数生成三种 CMA 条件的 donor/receiver 样本对。

三种条件分别是：

- `id_retrieval`
- `id_selection`
- `feature_retrieval`

它负责把论文 Appendix A.3 里的概念，翻译成具体图像和 prompt。

#### `run_cma_condition`

这是 CMA 的主函数。

流程是：

1. 先跑 `c1` 得到 baseline logits
2. 再跑 `c2` 捕获 donor 激活
3. 遍历候选 layer 和 head
4. 把 donor head 激活 patch 到 `c1`
5. 重新前向
6. 根据
   `(patched[a1*] - patched[a1]) - (base[a1*] - base[a1])`
   计算 score
7. 跨样本平均后得到每个头的 CMA 分数

这段代码的目标是：找到哪些 attention heads 对某一类视觉符号处理阶段最关键。

#### `build_id_selection_intervention_dataset`

它生成 intervention 实验使用的 2-object 数据集。相比前面的通用 `Trial` 数据，这里更聚焦“左右两个对象”的位置 ID 估计。

#### `estimate_position_id_prototypes`

这个函数把 top-K `id_selection` heads 的输出，按 target position 聚合求平均，得到两个 prototype：

- 位置 0 的 prototype
- 位置 1 的 prototype

这就是论文里干预公式中的 \(d_i\)。

#### `run_id_selection_intervention`

这是 position-ID intervention 的主函数。

逻辑是：

1. 先跑 baseline generation
2. 对选中的 top-K heads 注册 hook
3. 在最后 token 对应切片上加
   `alpha * (d_target - d_original)`
4. 再生成一次
5. 检查模型是否被引导去输出另一位置对象的属性

所以这部分本质是在测试：

“如果我直接改模型内部的位置 ID 表示，它会不会改变最后绑定到哪个对象上？”

#### `select_top_heads`

从 CMA 排名里取 top-K 头。

#### `save_json`

统一输出 JSON。

---

## 4. `run_one_model` 为什么最重要

[run_one_model](/home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py#L1077)
是单模型实验 orchestration 函数。它把前面所有零散组件串成一个完整实验。

它的执行顺序非常清楚：

1. 初始化 `QwenRunner`
2. 生成 scene description trials
3. 跑 `evaluate_scene_description`
4. 取部分样本跑 `run_rsa`
5. 分别跑三类 `run_cma_condition`
6. 选 `id_selection` 的 top-K 头
7. 构造 source/target intervention 数据
8. 估计 prototype
9. 跑 `run_id_selection_intervention`
10. 汇总 summary 并写盘

所以你如果想修改实验流程，比如：

- 加一个新实验
- 换一个评估顺序
- 多保存一些中间结果

最应该改的地方就是 `run_one_model`。

---

## 5. `main` 在做什么

[main](/home/storage/wenbinxing/VideoSymbolic/code/reproduction/run_reproduction.py#L1221)
做的事情很少，但它决定了整个脚本的运行方式。

主要逻辑：

1. 读取参数 `build_args()`
2. 如果使用 `--full-scale`，自动放大 trial 数和 CMA 范围
3. 创建输出目录
4. 写 `run_meta.json`
5. 按顺序跑多个模型
6. 写 `all_models_summary.json`

这说明脚本是“批处理式”的，而不是交互式分析脚本。

---

## 6. 这份代码最关键的设计点

如果要快速抓住这份代码的工程重点，我认为有 4 个。

### 6.1 用 `Trial` 统一实验样本

无论是基础任务还是干预任务，代码都尽量围绕统一的样本结构组织，而不是到处传散乱字段。

### 6.2 用 `QwenRunner` 屏蔽模型差异

三种模型虽然 checkpoint 和内部结构不完全一致，但上层实验代码几乎不关心这些差异，因为 `QwenRunner` 把它们吸收掉了。

### 6.3 把 patching 做在 `o_proj` 输入处

这是整份代码里最关键的机制实现点。无论是捕获 donor 激活还是执行 patch，都是围绕 `self_attn.o_proj` 的输入向量来做的。

### 6.4 `run_one_model` 是实验总调度器

所有模块虽然是分开的，但真正决定“实验跑成什么样”的是 `run_one_model`。

---

## 7. 阅读顺序建议

如果你准备正式读这份代码，建议顺序如下：

1. `main`
2. `build_args`
3. `run_one_model`
4. `QwenRunner.load`
5. `QwenRunner.capture_layer_attn_input`
6. `QwenRunner.forward_with_single_head_patch`
7. `run_rsa`
8. `run_cma_condition`
9. `run_id_selection_intervention`
10. 最后再回头看图像生成函数

这样读最容易先抓住主流程，再理解底层细节。

---

## 8. 一句话总结

`run_reproduction.py` 的本质，是把“生成合成视觉任务 -> 调用多模态模型 -> 读取内部表示 -> 做注意力头级别的因果干预 -> 保存结构化结果”整合进一个统一脚本里，而 `QwenRunner` 和 `run_one_model` 是这份代码的两个真正核心。

