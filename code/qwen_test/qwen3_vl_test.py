#!/usr/bin/env python3
"""Test Qwen3-VL-4B-Instruct with text/image/video examples on CUDA device 2."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import gc
import sys
from pathlib import Path
from typing import Any


def build_default_paths() -> dict[str, Path]:
    here = Path(__file__).resolve().parent
    workspace_root = Path(__file__).resolve().parents[3]
    return {
        "model_path": workspace_root / "checkpoints" / "Qwen3-VL-4B-Instruct",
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
        info["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    except Exception as exc:
        errors.append(f"无法导入 torch: {exc}")

    try:
        from PIL import Image  # noqa: F401

        info["pillow_ok"] = True
    except Exception as exc:
        errors.append(f"无法导入 Pillow: {exc}")

    if not model_path.exists():
        errors.append(f"模型目录不存在: {model_path}")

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


def _resolve_input_device(model: Any, torch_module: Any) -> Any:
    if not torch_module.cuda.is_available():
        return torch_module.device("cpu")
    hf_device_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_device_map, dict):
        for value in hf_device_map.values():
            if isinstance(value, str) and value.startswith("cuda"):
                return torch_module.device(value)
    return torch_module.device("cuda:0")


def run_demo(
    model_path: Path,
    image_1: Path,
    image_2: Path,
    video_1: Path,
    video_2: Path,
    max_new_tokens: int = 96,
) -> list[dict[str, str]]:
    import torch  # type: ignore
    from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        str(model_path),
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        model = model.to("cpu")
    model.eval()

    processor = AutoProcessor.from_pretrained(str(model_path))
    device = _resolve_input_device(model, torch)

    cases = [
        {
            "name": "text2text",
            "messages": [{"role": "user", "content": [{"type": "text", "text": "请用一句话介绍你自己。"}]}],
            "template_kwargs": {},
        },
        {
            "name": "image2text-1",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_1)},
                        {"type": "text", "text": "请用一句话描述这张图片。"},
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
                        {"type": "text", "text": "请用一句话概括这张图片场景。"},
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
                        {"type": "text", "text": "请用一句话总结这个视频。"},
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
                        {"type": "text", "text": "请用一句话总结这个视频。"},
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

            generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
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

    del processor
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return outputs


def main() -> int:
    defaults = build_default_paths()
    model_path = defaults["model_path"]
    required_files = [defaults["image_1"], defaults["image_2"], defaults["video_1"], defaults["video_2"]]

    ok, env_info = check_environment(model_path, required_files)
    print("=== Environment Check ===")
    print(f"transformers: {env_info.get('transformers_version', 'N/A')}")
    print(f"torch: {env_info.get('torch_version', 'N/A')}")
    print(f"cuda_available: {env_info.get('cuda_available', 'N/A')}")
    print(f"CUDA_VISIBLE_DEVICES: {env_info.get('cuda_visible_devices', 'N/A')}")
    if env_info.get("errors"):
        print("errors:")
        for item in env_info["errors"]:
            print(f"- {item}")
    if not ok:
        print("\n环境不满足运行条件，未执行推理。")
        return 2

    print("\n=== Running Demo: Qwen3-VL-4B-Instruct ===")
    outputs = run_demo(
        model_path=model_path,
        image_1=defaults["image_1"],
        image_2=defaults["image_2"],
        video_1=defaults["video_1"],
        video_2=defaults["video_2"],
    )
    for item in outputs:
        print(f"\n[{item['case']}]")
        print(item["response"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
