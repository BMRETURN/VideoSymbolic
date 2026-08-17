#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path("/home/storage/wenbinxing/VideoSymbolic")
OUT_DIR = ROOT / "组会" / "20260320"
OUT_PPT = OUT_DIR / "VideoSymbolic_progress_20260320.pptx"
OUT_NOTES = OUT_DIR / "VideoSymbolic_progress_20260320_notes.md"


def load_json(path: str | Path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    slide.shapes.title.text = title
    title_tf = slide.shapes.title.text_frame
    title_tf.paragraphs[0].font.size = Pt(26)
    title_tf.paragraphs[0].font.bold = True
    title_tf.paragraphs[0].font.color.rgb = RGBColor(30, 30, 30)
    if subtitle is not None and len(slide.placeholders) > 1:
        body = slide.placeholders[1]
        body.text = subtitle
        for p in body.text_frame.paragraphs:
            p.font.size = Pt(14)
            p.font.color.rgb = RGBColor(70, 70, 70)


def set_notes(slide, text: str) -> None:
    tf = slide.notes_slide.notes_text_frame
    tf.clear()
    for idx, line in enumerate(text.strip().splitlines()):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(11)


def add_banner(slide, text: str, left: float, top: float, width: float, height: float, color: RGBColor) -> None:
    shape = slide.shapes.add_shape(
        MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.color.rgb = color
    tf = shape.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER


def add_textbox(slide, text: str, left: float, top: float, width: float, height: float, font_size: int = 16) -> None:
    tx = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tx.text_frame
    tf.word_wrap = True
    tf.clear()
    for idx, line in enumerate(text.strip().splitlines()):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = RGBColor(40, 40, 40)


def add_table(slide, rows: list[list[str]], left: float, top: float, width: float, height: float, header_fill: RGBColor) -> None:
    table = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height)).table
    for r, row in enumerate(rows):
        for c, cell_text in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(cell_text)
            cell.text_frame.word_wrap = True
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10 if r else 11)
            p.font.bold = r == 0
            p.alignment = PP_ALIGN.CENTER
            if r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = header_fill
                p.font.color.rgb = RGBColor(255, 255, 255)
            else:
                if r % 2 == 1:
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = RGBColor(245, 248, 252)
    for col in table.columns:
        col.width = int(Inches(width / len(rows[0])))


def fmt(x: float) -> str:
    return f"{x:.4f}"


def build_presentation() -> tuple[Presentation, str]:
    quick_3 = load_json(ROOT / "code" / "videosm" / "understanding" / "outputs" / "videosm_understanding_quick_20260319_035508" / "summary_all_models.json")
    mvp_3 = load_json(ROOT / "code" / "videosm" / "understanding" / "outputs" / "videosm_understanding_mvp_20260319_040340" / "summary_all_models.json")
    quick_25 = load_json(ROOT / "code" / "videosm" / "understanding" / "outputs" / "videosm_understanding_quick_qwen2_5_vl_20260319_080808" / "summary_all_models.json")
    mvp_25 = load_json(ROOT / "code" / "videosm" / "understanding" / "outputs" / "videosm_understanding_mvp_qwen2_5_vl_20260319_081015" / "summary_all_models.json")
    image_quick = load_json(ROOT / "code" / "reproduction" / "outputs_quick_all3" / "all_models_summary.json")

    video_quick = {**quick_3, **quick_25}
    video_mvp = {**mvp_3, **mvp_25}
    order = ["qwen2_vl", "qwen3_vl", "qwen3_5", "qwen2_5_vl"]
    display = {
        "qwen2_vl": "Qwen2-VL",
        "qwen3_vl": "Qwen3-VL",
        "qwen3_5": "Qwen3.5",
        "qwen2_5_vl": "Qwen2.5-VL",
    }

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    notes_backup: list[str] = []

    # Slide 1
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    add_title(
        slide,
        "VideoSymbolic 当前进展汇报",
        "论文复现 + Video 扩展 MVP + 4 个 Qwen 系列模型结果\n时间：2026-03-20 | 路径：VideoSymbolic/组会/20260320",
    )
    add_banner(slide, "一句话结论", 0.7, 4.2, 2.0, 0.45, RGBColor(23, 92, 163))
    add_textbox(
        slide,
        "图像版论文主线已经复现；视频版机制分析框架已经跑通；\n"
        "四个模型在 video controlled/real 上已完成 quick + MVP；\n"
        "Qwen3-VL 与 Qwen2.5-VL 当前最值得继续深挖。",
        0.9,
        4.85,
        11.4,
        1.3,
        font_size=20,
    )
    notes = """
第 1 页备注
这页先给老师一个总览：当前工作不只是“读了论文”，而是已经形成了两条完整链路。
第一条是图像版论文复现，对应 reproduction 目录，已经实现了 scene description、RSA、CMA、intervention 四个核心模块。
第二条是视频扩展，对应 videosm/understanding 目录，把论文中的“位置 ID / 符号机制”思路扩展到了时空场景。
当前已经实际跑完 4 个模型的视频实验：Qwen2-VL、Qwen3-VL、Qwen3.5、Qwen2.5-VL。
实验不是只看 accuracy，我们同时产出了 RSA、CMA、head ranking、prototype bank、intervention report，因此后面可以继续做更强的机制分析，而不只是 benchmark。
如果老师只问一句“现在做到哪了”，可以回答：论文主线已经落到代码，视频版 MVP 已经跑通，四个模型已有稳定结果，并且已经定位过一次关键适配 bug。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 2
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "原始论文：核心解释", 0.5, 0.35, 3.0, 0.5, RGBColor(39, 83, 117))
    add_textbox(
        slide,
        "论文关注的问题：VLM 如何解决多目标场景中的 binding problem？\n\n"
        "论文提出的三阶段机制：\n"
        "1. ID Retrieval：根据文本对象描述，找到对应的空间位置 ID\n"
        "2. ID Selection：在候选对象之间，选择目标位置 ID\n"
        "3. Feature Retrieval：用已选中的 ID 读取颜色 / 形状等具体特征\n\n"
        "论文的关键观点：位置并不是普通视觉特征，而是内容无关的索引 scaffold。\n"
        "这与 text-only LM 里的 binding IDs 类似，但在 VLM 中依赖的是空间索引。",
        0.7,
        1.05,
        5.9,
        4.9,
        font_size=18,
    )
    add_banner(slide, "为什么要扩展到 Video", 7.0, 0.35, 2.8, 0.5, RGBColor(166, 90, 42))
    add_textbox(
        slide,
        "图片里，位置 ID 主要是二维空间索引；\n"
        "视频里，多了时间维度与镜头变化。\n\n"
        "核心研究问题变成：\n"
        "- ID 是“粘”在物体上随时间移动，还是锁在固定坐标？\n"
        "- 遮挡、交叉、人物重识别时，模型是否仍维持同一 ID？\n"
        "- 镜头平移 / 抖动会不会破坏这种符号索引？\n\n"
        "所以视频不是简单复用图片实验，而是把空间 ID 扩展为时空 ID 机制。",
        7.2,
        1.05,
        5.3,
        4.9,
        font_size=18,
    )
    notes = """
第 2 页备注
这页的目的，是把老师先拉回论文主线，避免汇报变成单纯报数字。
原论文最核心的解释是：VLM 里存在一套 emergent visual symbolic mechanism，它不是直接把颜色、形状拼起来，而是先用“位置 ID”作为内容无关的索引，再用这个索引去读特征。
也就是三阶段：先检索 ID，再选择 ID，最后按 ID 提取特征。
我们的视频扩展正是围绕这点展开。因为一旦进入视频，问题就升级了：这个 ID 到底是绑定在物体实体上，还是绑定在静态空间坐标上？
如果物体移动、遮挡、交叉或者镜头本身在动，ID 还能否持续稳定？这才是 video 上真正有研究价值的地方。
所以我们做的不是“把图片脚本改成视频输入”，而是把论文里的位置 ID 机制重写成时空 ID 机制，并且围绕 temporal tracking、occlusion、camera motion 去设计任务。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 3
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "当前代码资产", 0.5, 0.35, 2.1, 0.5, RGBColor(39, 83, 117))
    add_textbox(
        slide,
        "图像复现：`code/reproduction/run_reproduction.py`\n"
        "- 合成多目标图像数据\n"
        "- Scene description 任务\n"
        "- RSA（位置 vs 特征）\n"
        "- CMA 三条件\n"
        "- 基于 CMA 的 position-ID intervention\n\n"
        "视频扩展：`code/videosm/understanding/run_video_understanding.py`\n"
        "- controlled 视频（对象 ID + 人物代理 ID）\n"
        "- Mybenchmark real video 接入\n"
        "- 视频版 RSA / CMA / intervention\n"
        "- 导出 `head_ranking.json`、`prototype_bank.npz` 等机制资产",
        0.7,
        1.05,
        6.2,
        5.6,
        font_size=17,
    )
    image_rows = [
        ["Image Quick", "Scene Desc Acc", "Intervention Acc"],
        ["Qwen2-VL", fmt(image_quick["qwen2_vl"]["scene_description_accuracy"]), fmt(image_quick["qwen2_vl"]["id_selection_intervention_accuracy"])],
        ["Qwen3-VL", fmt(image_quick["qwen3_vl"]["scene_description_accuracy"]), fmt(image_quick["qwen3_vl"]["id_selection_intervention_accuracy"])],
        ["Qwen3.5", fmt(image_quick["qwen3_5"]["scene_description_accuracy"]), fmt(image_quick["qwen3_5"]["id_selection_intervention_accuracy"])],
    ]
    add_table(slide, image_rows, 7.2, 1.3, 5.4, 1.7, RGBColor(23, 92, 163))
    add_textbox(
        slide,
        "说明：图像复现目前 quick 结果主要用于验证 pipeline 与机制接口。\n"
        "视频实验是当前更成熟、结果也更有解释力的部分。\n"
        "Qwen2.5-VL 目前只在视频框架中完成了系统实验，图像版尚未补跑。",
        7.2,
        3.35,
        5.3,
        1.7,
        font_size=16,
    )
    notes = """
第 3 页备注
这页强调“已经有了什么”，让老师看到工程上不是零散脚本，而是两套实验框架。
第一套是图像版 reproduction，对齐原论文主线，已经包含 scene description、RSA、CMA、intervention 四个核心部件。
第二套是视频版 understanding，是我们真正的扩展重点。它新增了 controlled video 生成器、真实视频 loader、视频 RSA/CMA/intervention，以及可以迁移到后续 generation / unified model 的机制资产导出。
右边这个小表只放图像 quick 结果，目的是说明图像链路已经打通，但目前不把它当最终数值结论。因为 quick 样本规模很小，而且我们当前研究重点已经转到视频。
这里可以顺手告诉老师：视频框架已经不依赖人工整理，所有实验都会自动保存 summary、head ranking、prototype bank，后续继续扩展到视频生成模型时可以直接复用。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 4
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "四个模型：Video 结果总览", 0.5, 0.35, 3.2, 0.5, RGBColor(39, 83, 117))
    quick_rows = [["Quick", "Controlled", "Real"]]
    mvp_rows = [["MVP", "Controlled", "Real"]]
    for mk in order:
        q = video_quick[mk]
        m = video_mvp[mk]
        quick_rows.append([display[mk], fmt(q["controlled_eval"]["accuracy"]), fmt(q["real_eval"]["accuracy"])])
        mvp_rows.append([display[mk], fmt(m["controlled_eval"]["accuracy"]), fmt(m["real_eval"]["accuracy"])])
    add_table(slide, quick_rows, 0.8, 1.25, 5.8, 2.2, RGBColor(23, 92, 163))
    add_table(slide, mvp_rows, 6.8, 1.25, 5.8, 2.2, RGBColor(166, 90, 42))
    add_textbox(
        slide,
        "直接结论：\n"
        "- Quick：Qwen3-VL 与 Qwen2.5-VL 在 controlled 上最好（0.75）\n"
        "- MVP：Qwen2-VL 与 Qwen2.5-VL 在 controlled 上并列最好（0.7083）\n"
        "- MVP real：Qwen3-VL 最好（0.6333），Qwen2-VL 次之（0.5625）\n"
        "- Qwen3.5 在 video 任务上整体明显落后",
        0.9,
        4.05,
        11.6,
        1.6,
        font_size=19,
    )
    notes = """
第 4 页备注
这一页是最适合老师快速抓住结果的一页，建议汇报时把 quick 和 MVP 分开讲。
Quick 主要看“小样本下的方向感”，MVP 才是当前更值得解读的结果。
从 controlled 看，Qwen3-VL 和 Qwen2.5-VL 都很强；到 MVP 后，Qwen2-VL 和 Qwen2.5-VL 的 controlled accuracy 达到 0.7083，并列第一。
从 real video 看，Qwen3-VL 最稳，MVP real accuracy 最高，为 0.6333。Qwen2-VL 次之，Qwen2.5-VL 稍低但仍可用。Qwen3.5 明显落后。
这里建议老师把 controlled 和 real 分开理解：controlled 更偏机制纯度，real 更偏外部有效性与鲁棒性。
所以如果后续目标是“先做机制解释”，Qwen2.5-VL 和 Qwen2-VL 都值得保留；如果目标是“先在真实视频上做迁移”，Qwen3-VL 当前是最稳的起点。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 5
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "Video 上的机制证据", 0.5, 0.35, 3.0, 0.5, RGBColor(39, 83, 117))
    mech_rows = [["Model", "RSA last_temporal", "RSA last_attribute", "Intervention flip"]]
    for mk in order:
        v = video_mvp[mk]
        mech_rows.append(
            [
                display[mk],
                fmt(v["rsa_video"]["best_layers"]["last_temporal"]["value"]),
                fmt(v["rsa_video"]["best_layers"]["last_attribute"]["value"]),
                fmt(v["intervention"]["flip_accuracy"]),
            ]
        )
    add_table(slide, mech_rows, 0.8, 1.1, 6.2, 2.3, RGBColor(23, 92, 163))
    add_textbox(
        slide,
        "当前最重要的模式：\n"
        "- 四个模型都表现出 `last_temporal > last_attribute`，说明回答前位点更偏向时间 / 实体索引，而不是直接特征读取\n"
        "- Qwen2-VL / Qwen3-VL / Qwen2.5-VL 都能被 intervention 部分翻转，说明 top heads 确实承载了可操作的 ID 信息\n"
        "- Qwen3.5 的 flip=0，提示它的 patchable 机制与前三者不同",
        7.3,
        1.15,
        5.0,
        2.5,
        font_size=17,
    )
    add_textbox(
        slide,
        "任务层面（MVP controlled）：\n"
        "- attribute_tracking 最容易：Qwen2-VL / Qwen3-VL / Qwen3.5 = 1.0，Qwen2.5-VL = 0.9722\n"
        "- temporal_order 中等难度：大多在 0.5~0.67\n"
        "- spatial_tracking 区分度最高：Qwen2.5-VL = 0.7222，Qwen3.5 = 0.0\n"
        "- 说明 video 上真正拉开差距的是“时空 ID 稳定性”，不是颜色读取",
        0.9,
        4.0,
        11.4,
        1.6,
        font_size=18,
    )
    notes = """
第 5 页备注
这页是“为什么这些结果不仅是 benchmark，而是机制证据”。
第一条证据来自 RSA。我们看的是回答前 token，也就是 last token 的表征相关性。四个模型在 MVP 里都满足 last_temporal 明显高于 last_attribute，这说明在真正输出答案前，模型更像是在使用一个时序 / 实体索引，而不是直接激活颜色特征。
第二条证据来自 intervention。Qwen2-VL、Qwen3-VL、Qwen2.5-VL 都有非零 flip accuracy，说明通过 top-K heads 上的加性干预，确实能推动模型把答案切到另一个目标实体上。这和论文里的“符号 ID 可以被因果操控”是同方向的。
第三条证据来自任务分解。颜色属性几乎所有模型都容易做对，但 temporal_order、尤其 spatial_tracking 更能区分模型。换句话说，video 里真正难的不是读特征，而是维持 ID、选对目标、再去读特征。
这也解释了为什么我们认为视频扩展是有研究价值的：它比图片更能暴露这套 symbol-like 机制的边界。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 6
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "实验过程中的关键发现", 0.5, 0.35, 3.0, 0.5, RGBColor(39, 83, 117))
    add_textbox(
        slide,
        "1. Qwen2.5-VL 初始出现过 `0.0 / 0.0` 的假异常\n"
        "   根因不是模型能力，而是 processor / chat template 适配错误：\n"
        "   - `transformers==5.3.0` 缺少 `Qwen2_5_VLImageProcessor`\n"
        "   - 手工组装 processor 时，最初把 `chat_template.json` 整个文件传进去了\n"
        "   - 结果是模型大量空输出，`parsed_answer` 全空\n"
        "   修复后重新跑，结果恢复到 Quick 0.75 / 0.6667，MVP 0.7083 / 0.5375",
        0.8,
        1.1,
        11.8,
        2.5,
        font_size=18,
    )
    add_textbox(
        slide,
        "2. Qwen3.5 的机制分析需要单独解释\n"
        "   - 文本层总数 32，但可 patch 的 `self_attn` 层只有 8\n"
        "   - 这是 hybrid attention 结构带来的限制\n"
        "   - 所以 Qwen3.5 的 CMA / intervention 与其他模型不是完全同一操作空间",
        0.8,
        3.95,
        11.8,
        1.3,
        font_size=18,
    )
    add_textbox(
        slide,
        "3. 环境层面还存在一个后续优化点\n"
        "   - 当前 video decode 因缺少 `torchcodec` 回退到 `torchvision`\n"
        "   - 现阶段可跑，但这不是长期稳定方案，后续建议补齐视频解码依赖",
        0.8,
        5.55,
        11.8,
        0.9,
        font_size=17,
    )
    notes = """
第 6 页备注
这页非常重要，因为它直接回答“结果是否可信”。
最关键的发现是 Qwen2.5-VL 那次 0.0 / 0.0 完全不是模型问题，而是代码适配问题。具体是 processor 手工拼装时，chat template 用错了，导致生成几乎全空。这个 bug 已经定位、修复，并通过单样本回归验证后重跑了 quick 和 MVP。
所以当前汇报中使用的是修复后的新结果，之前那组 0.0 数据应该视为无效实验，不应该进入模型比较。
第二个发现是 Qwen3.5 的结构问题。它不是普通的纯 self-attention 栈，因此我们做 head patch 时只能覆盖 8 个 full-attention 层。这会天然限制它在 CMA 和 intervention 上的表现解释。
第三个是环境问题。当前缺少 torchcodec，所以视频解码走 torchvision fallback。它暂时不影响这轮实验完成，但如果后续做更大规模或更复杂视频，最好先把底层解码链路稳定下来。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    # Slide 7
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    add_banner(slide, "当前结论与下一步", 0.5, 0.35, 2.7, 0.5, RGBColor(39, 83, 117))
    add_textbox(
        slide,
        "当前结论：\n"
        "- 图像版论文主线已复现到可运行代码\n"
        "- 视频版 MVP 已经跑通，且不是只有 accuracy，而是有机制资产输出\n"
        "- 从 video 结果看：\n"
        "  * Qwen3-VL：real video 最强，适合作为真实任务基线\n"
        "  * Qwen2.5-VL：controlled symbolic tracking 很强，适合继续做机制深挖\n"
        "  * Qwen2-VL：整体稳定，可作为稳健对照组\n"
        "  * Qwen3.5：需要单独建模其 hybrid attention 机制",
        0.8,
        1.1,
        11.8,
        2.6,
        font_size=19,
    )
    add_textbox(
        slide,
        "下一步建议：\n"
        "1. 把 real video 按 `type_id / camera_motion / occlusion` 做更细粒度分层分析\n"
        "2. 重点加深人物 ID、遮挡后重识别、轨迹交换等 video-specific probes\n"
        "3. 用现有 `head_ranking.json / prototype_bank.npz` 向视频生成模型、理解生成统一模型迁移\n"
        "4. 为 Qwen3.5 单独设计更适合 hybrid attention 的 probing / patching 方法",
        0.8,
        4.15,
        11.8,
        2.0,
        font_size=18,
    )
    notes = """
第 7 页备注
最后一页尽量把汇报落到“下一步怎么做”，而不是只停在结果。
当前最重要的结论，是这条研究路线已经站住了：论文主线能够在我们的环境里跑通，视频版也已经证明这套位置 ID / 符号机制思路是可以扩展的。
从模型选择上，Qwen3-VL 更适合作为真实视频任务的主力基线；Qwen2.5-VL 更适合做 mechanism-first 的深入分析；Qwen2-VL 可以作为稳定参照；Qwen3.5 需要独立处理，因为它的结构和其他三个不完全同类。
接下来最自然的推进方式不是盲目加模型，而是先把 video-specific 机制问题做深：人物 ID、遮挡重识别、轨迹交叉、镜头运动鲁棒性。
同时，因为我们已经保存了 head ranking、prototype bank、intervention report，这些都可以直接拿去做下一阶段的视频生成 / 视频理解生成统一模型探索，不需要从头搭框架。
"""
    set_notes(slide, notes)
    notes_backup.append(notes.strip())

    return prs, "\n\n---\n\n".join(notes_backup)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs, notes_md = build_presentation()
    prs.save(str(OUT_PPT))
    OUT_NOTES.write_text(notes_md, encoding="utf-8")
    print(OUT_PPT)
    print(OUT_NOTES)


if __name__ == "__main__":
    main()
