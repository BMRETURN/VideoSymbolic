#!/usr/bin/env python3
"""Qwen3.5-4B local multimodal quick test (text/image/video)."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
from pathlib import Path
from typing import Any


def build_default_paths() -> dict[str, Path]:
    here = Path(__file__).resolve().parent
    workspace_root = Path(__file__).resolve().parents[3]
    return {
        "model_path": workspace_root / "checkpoints" / "Qwen3.5-4B",
        "image_1": here / "111.png",
        "image_2": here / "旅游.jpg",
        "video_1": here / "00010204.mp4",
        "video_2": here / "17916.mp4",
    }


def check_environment(model_path: Path, required_files: list[Path]) -> tuple[bool, dict[str, Any]]:
    info: dict[str, Any] = {}
    errors: list[str] = []

    try:
        import transformers  # type: ignore

        info["transformers_version"] = transformers.__version__
    except Exception as exc:  # pragma: no cover
        errors.append(f"无法导入 transformers: {exc}")
        info["errors"] = errors
        return False, info

    try:
        import torch  # type: ignore

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        errors.append(
            "无法导入 torch。Qwen3.5-4B 本地推理必须依赖 PyTorch，当前 vsm 环境无法运行模型。"
            f" 原始错误: {exc}"
        )

    try:
        from PIL import Image  # noqa: F401

        info["pillow_ok"] = True
    except Exception as exc:
        errors.append(
            "无法导入 Pillow。image2text 需要 Pillow 读取图片。"
            f" 原始错误: {exc}"
        )

    if not model_path.exists():
        errors.append(f"模型目录不存在: {model_path}")
    else:
        info["model_path"] = str(model_path)

    missing_inputs = [str(p) for p in required_files if not p.exists()]
    if missing_inputs:
        errors.append(f"输入文件缺失: {missing_inputs}")

    info["errors"] = errors
    return len(errors) == 0, info


def _move_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if hasattr(value, "to"):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def run_demo(
    model_path: Path,
    image_1: Path,
    image_2: Path,
    video_1: Path,
    video_2: Path,
    max_new_tokens: int = 192,
) -> list[dict[str, str]]:
    import torch  # type: ignore
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration  # type: ignore

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        model = model.to("cpu")
    model.eval()

    processor = AutoProcessor.from_pretrained(str(model_path))

    if torch.cuda.is_available():
        device = model.device
    else:
        device = torch.device("cpu")

    cases = [
        {
            "name": "text2text-1",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "请用3句话介绍你自己，并解释你能处理哪些输入模态。"}]}
            ],
            "template_kwargs": {},
        },
        {
            "name": "image2text-1",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_1)},
                        {"type": "text", "text": "请详细描述这张图片的主要内容与场景。"},
                    ],
                }
            ],
            "template_kwargs": {},
        },
        {
            "name": "image2text-2",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_2)},
                        {"type": "text", "text": "这张图是什么场景？请给出一句中文标题。"},
                    ],
                }
            ],
            "template_kwargs": {},
        },
        {
            "name": "video2text-1",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": str(video_1)},
                        {"type": "text", "text": "请总结这个视频里发生了什么。"},
                    ],
                }
            ],
            "template_kwargs": {"fps": 1.0},
        },
        {
            "name": "video2text-2",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": str(video_2)},
                        {"type": "text", "text": "请给出这个视频的场景描述和可能的动作。"},
                    ],
                }
            ],
            "template_kwargs": {"fps": 1.0},
        },
    ]

    outputs: list[dict[str, str]] = []
    for case in cases:
        try:
            inputs = processor.apply_chat_template(
                case["messages"],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                return_mm_token_type_ids=False,
                **case["template_kwargs"],
            )
            inputs = _move_to_device(inputs, device)
            inputs.pop("mm_token_type_ids", None)

            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
            generated_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
            ]
            answer = processor.batch_decode(
                generated_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            outputs.append({"case": case["name"], "response": answer})
        except Exception as exc:
            outputs.append({"case": case["name"], "response": f"[ERROR] {type(exc).__name__}: {exc}"})

    return outputs


def main() -> int:
    defaults = build_default_paths()
    model_path = defaults["model_path"]
    required_files = [
        defaults["image_1"],
        defaults["image_2"],
        defaults["video_1"],
        defaults["video_2"],
    ]

    ok, env_info = check_environment(model_path, required_files)
    print("=== Environment Check ===")
    print(f"transformers: {env_info.get('transformers_version', 'N/A')}")
    print(f"torch: {env_info.get('torch_version', 'N/A')}")
    print(f"cuda_available: {env_info.get('cuda_available', 'N/A')}")
    if env_info.get("errors"):
        print("errors:")
        for item in env_info["errors"]:
            print(f"- {item}")

    if not ok:
        print("\n环境不满足运行条件，未执行推理。")
        return 2

    print("\n=== Running Qwen3.5-4B Demo Cases ===")
    try:
        outputs = run_demo(
            model_path=model_path,
            image_1=defaults["image_1"],
            image_2=defaults["image_2"],
            video_1=defaults["video_1"],
            video_2=defaults["video_2"],
        )
    except Exception as exc:
        print(f"推理失败: {type(exc).__name__}: {exc}")
        return 3

    for item in outputs:
        print(f"\n[{item['case']}]")
        print(item["response"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
