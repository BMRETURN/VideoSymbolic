#!/usr/bin/env python3
"""Unified video runner for Qwen2-VL / Qwen2.5-VL / Qwen3-VL / Qwen3.5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _fetch_videos_pyav(video_url_or_urls: Any, sample_indices_fn: Any = None) -> Any:
    """Mirror Transformers' fetch helper while selecting its installed PyAV backend."""
    from transformers.video_utils import load_video

    if isinstance(video_url_or_urls, list):
        decoded = [_fetch_videos_pyav(x, sample_indices_fn=sample_indices_fn) for x in video_url_or_urls]
        return list(zip(*decoded))
    return load_video(video_url_or_urls, backend="pyav", sample_indices_fn=sample_indices_fn)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    checkpoint_name: str
    family: str
    thinking: bool = False


MODEL_SPECS: dict[str, ModelSpec] = {
    # Backward-compatible keys used by the original project.
    "qwen2_vl": ModelSpec("qwen2_vl", "Qwen2-VL-7B-Instruct", "qwen2_vl"),
    "qwen2_5_vl": ModelSpec("qwen2_5_vl", "Qwen2.5-VL-7B-Instruct", "qwen2_5_vl"),
    "qwen3_vl": ModelSpec("qwen3_vl", "Qwen3-VL-4B-Instruct", "qwen3_vl"),
    "qwen3_5": ModelSpec("qwen3_5", "Qwen3.5-4B", "qwen3_5"),
    # Checkpoints currently available in /home/lthpc/student/xwb/Checkpoints.
    "qwen3_vl_2b_instruct": ModelSpec(
        "qwen3_vl_2b_instruct", "Qwen3-VL-2B-Instruct", "qwen3_vl"
    ),
    "qwen3_vl_2b_thinking": ModelSpec(
        "qwen3_vl_2b_thinking", "Qwen3-VL-2B-Thinking", "qwen3_vl", True
    ),
    "qwen3_vl_8b_instruct": ModelSpec(
        "qwen3_vl_8b_instruct", "Qwen3-VL-8B-Instruct", "qwen3_vl"
    ),
    "qwen3_vl_8b_thinking": ModelSpec(
        "qwen3_vl_8b_thinking", "Qwen3-VL-8B-Thinking", "qwen3_vl", True
    ),
    "qwen3_vl_32b_instruct": ModelSpec(
        "qwen3_vl_32b_instruct", "Qwen3-VL-32B-Instruct", "qwen3_vl"
    ),
    "qwen3_vl_32b_thinking": ModelSpec(
        "qwen3_vl_32b_thinking", "Qwen3-VL-32B-Thinking", "qwen3_vl", True
    ),
    "qwen3_5_9b": ModelSpec("qwen3_5_9b", "Qwen3.5-9B", "qwen3_5"),
}


def _subseq_last_index(haystack: list[int], needle: list[int]) -> int:
    if not needle or len(needle) > len(haystack):
        return -1
    n = len(needle)
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i + n - 1
    return -1


class VideoModelRunner:
    def __init__(self, model_key: str, checkpoint_root: Path, dtype: str = "bfloat16") -> None:
        if model_key not in MODEL_SPECS:
            raise KeyError(f"Unknown model_key: {model_key}")
        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.model_path = checkpoint_root / self.spec.checkpoint_name
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
        self.dtype_name = dtype

        self.model = None
        self.processor = None
        self.tokenizer = None
        self.device = None

        self.layers = None
        self.layer_map: list[int] = []
        self.total_text_layers = 0
        self.num_layers = 0
        self.num_heads = 0
        self.head_dim = 0

    def _resolve_dtype(self, torch_module: Any) -> Any:
        if self.dtype_name == "float16":
            return torch_module.float16
        if self.dtype_name == "float32":
            return torch_module.float32
        return torch_module.bfloat16 if torch_module.cuda.is_available() else torch_module.float32

    def _resolve_input_device(self, model: Any, torch_module: Any) -> Any:
        if not torch_module.cuda.is_available():
            return torch_module.device("cpu")
        hf_device_map = getattr(model, "hf_device_map", None)
        if isinstance(hf_device_map, dict):
            for value in hf_device_map.values():
                if isinstance(value, str) and value.startswith("cuda"):
                    return torch_module.device(value)
        return torch_module.device("cuda:0")

    def load(self) -> None:
        import torch
        from transformers import AutoProcessor, AutoTokenizer
        from transformers import Qwen2VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration
        from transformers import Qwen2_5_VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
        from transformers import Qwen3VLForConditionalGeneration
        from transformers import Qwen3_5ForConditionalGeneration

        model_cls_map = {
            "qwen2_vl": Qwen2VLForConditionalGeneration,
            "qwen2_5_vl": Qwen2_5_VLForConditionalGeneration,
            "qwen3_vl": Qwen3VLForConditionalGeneration,
            "qwen3_5": Qwen3_5ForConditionalGeneration,
        }
        dtype = self._resolve_dtype(torch)
        model_cls = model_cls_map[self.spec.family]
        self.model = model_cls.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model = self.model.to("cpu")
        self.model.eval()

        if self.spec.family == "qwen2_5_vl":
            # transformers(5.3.0) in this env lacks Qwen2_5_VLImageProcessor,
            # so AutoProcessor.from_pretrained fails. Build processor manually.
            image_processor = Qwen2VLImageProcessor.from_pretrained(str(self.model_path), use_fast=False)
            video_processor = Qwen2VLVideoProcessor.from_pretrained(str(self.model_path))
            tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), use_fast=False)
            chat_template = None
            chat_template_path = self.model_path / "chat_template.json"
            if chat_template_path.exists():
                import json

                obj = json.loads(chat_template_path.read_text(encoding="utf-8"))
                chat_template = obj.get("chat_template")
            if not chat_template:
                chat_template = getattr(tokenizer, "chat_template", None)
            self.processor = Qwen2_5_VLProcessor(
                image_processor=image_processor,
                video_processor=video_processor,
                tokenizer=tokenizer,
                chat_template=chat_template,
            )
        else:
            self.processor = AutoProcessor.from_pretrained(str(self.model_path))
        # Transformers 5.3 otherwise hardcodes torchvision when torchcodec is absent.
        # Its torchvision path decodes every frame before sampling and fails on some
        # long NarrativeTrack clips; PyAV samples during decoding and is installed.
        self.processor.video_processor.fetch_videos = _fetch_videos_pyav
        self.tokenizer = self.processor.tokenizer
        self.device = self._resolve_input_device(self.model, torch)

        all_layers = self.model.model.language_model.layers
        self.total_text_layers = len(all_layers)
        self.layers = []
        self.layer_map = []
        for idx, layer in enumerate(all_layers):
            if getattr(layer, "self_attn", None) is not None:
                self.layers.append(layer)
                self.layer_map.append(idx)
        if not self.layers:
            raise RuntimeError(f"No self-attn layers found for {self.model_key}")

        self.num_layers = len(self.layers)
        attn = self.layers[0].self_attn
        self.head_dim = int(getattr(attn, "head_dim", 0))
        if self.head_dim <= 0:
            cfg = getattr(attn, "config", None)
            if cfg is not None and getattr(cfg, "num_attention_heads", None):
                self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
            else:
                raise RuntimeError(f"Cannot infer head_dim for {self.model_key}")
        num_heads = getattr(attn, "num_heads", None)
        if num_heads is None:
            cfg = getattr(attn, "config", None)
            if cfg is not None and getattr(cfg, "num_attention_heads", None):
                num_heads = int(cfg.num_attention_heads)
            else:
                o_proj = getattr(attn, "o_proj", None)
                in_features = int(getattr(o_proj, "in_features", 0)) if o_proj is not None else 0
                num_heads = int(in_features // self.head_dim) if in_features else 0
        self.num_heads = int(num_heads)
        if self.num_heads <= 0:
            raise RuntimeError(f"Cannot infer num_heads for {self.model_key}")

    def unload(self) -> None:
        import gc
        import torch

        if self.processor is not None:
            del self.processor
        if self.model is not None:
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.processor = None
        self.tokenizer = None
        self.model = None
        self.device = None
        self.layers = None

    class _inference_mode:
        def __enter__(self) -> None:
            import torch

            self._ctx = torch.inference_mode()
            self._ctx.__enter__()
            return None

        def __exit__(self, exc_type, exc, tb) -> None:
            self._ctx.__exit__(exc_type, exc, tb)
            return None

    def _move_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved: dict[str, Any] = {}
        for key, value in batch.items():
            if hasattr(value, "to"):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved

    def make_inputs(self, video_path: str, text_prompt: str, fps: float = 1.0) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            return_mm_token_type_ids=False,
            fps=fps,
        )
        inputs.pop("mm_token_type_ids", None)
        return self._move_to_device(inputs)

    def generate(self, video_path: str, text_prompt: str, fps: float = 1.0, max_new_tokens: int = 48) -> str:
        inputs = self.make_inputs(video_path=video_path, text_prompt=text_prompt, fps=fps)
        with self._inference_mode():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return out_text

    def forward_logits_and_hidden(
        self,
        video_path: str,
        text_prompt: str,
        fps: float = 1.0,
        output_hidden_states: bool = False,
        logits_to_keep: int = 1,
    ) -> tuple[np.ndarray, list[np.ndarray] | None, np.ndarray]:
        with self._inference_mode():
            inputs = self.make_inputs(video_path=video_path, text_prompt=text_prompt, fps=fps)
            outputs = self.model(
                **inputs,
                output_hidden_states=output_hidden_states,
                use_cache=False,
                return_dict=True,
                logits_to_keep=logits_to_keep,
            )
        logits = outputs.logits.detach().float().cpu().numpy()[0]
        hidden = None
        if output_hidden_states:
            hidden = [x.detach().float().cpu().numpy()[0] for x in outputs.hidden_states]
        input_ids = inputs["input_ids"].detach().cpu().numpy()[0]
        return logits, hidden, input_ids

    def token_id_for_word(self, word: str) -> int:
        ids = self.tokenizer.encode(" " + word, add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Cannot tokenize word: {word}")
        return int(ids[0])

    def find_token_index_for_phrase(self, input_ids: np.ndarray, phrase: str) -> int:
        ids = input_ids.tolist()
        candidates = [
            self.tokenizer.encode(phrase, add_special_tokens=False),
            self.tokenizer.encode(" " + phrase, add_special_tokens=False),
            self.tokenizer.encode(phrase.lower(), add_special_tokens=False),
            self.tokenizer.encode(" " + phrase.lower(), add_special_tokens=False),
        ]
        for c in candidates:
            idx = _subseq_last_index(ids, c)
            if idx >= 0:
                return idx

        phrase_l = phrase.lower()
        for i, token_id in enumerate(ids):
            piece = self.tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False).lower()
            if phrase_l in piece:
                return i
        return -1

    def capture_layer_attn_input(self, inputs: dict[str, Any], token_index: int) -> dict[int, np.ndarray]:
        cache: dict[int, np.ndarray] = {}
        hooks = []

        def make_hook(layer_idx: int):
            def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> None:
                x = hook_inputs[0].detach()
                t_idx = token_index if token_index >= 0 else x.shape[1] + token_index
                cache[layer_idx] = x[0, t_idx, :].float().cpu().numpy().copy()

            return _hook

        for layer_idx, layer in enumerate(self.layers):
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_hook(layer_idx)))
        with self._inference_mode():
            _ = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        for h in hooks:
            h.remove()
        return cache

    def forward_with_single_head_patch(
        self,
        inputs: dict[str, Any],
        layer_idx: int,
        head_idx: int,
        token_index: int,
        patch_vec: np.ndarray | None = None,
        additive_delta: np.ndarray | None = None,
    ) -> np.ndarray:
        import torch

        attn = self.layers[layer_idx].self_attn
        start = head_idx * self.head_dim
        end = (head_idx + 1) * self.head_dim

        patch_tensor = None
        delta_tensor = None
        if patch_vec is not None:
            patch_tensor = torch.from_numpy(patch_vec).to(self.device, dtype=attn.o_proj.weight.dtype)
        if additive_delta is not None:
            delta_tensor = torch.from_numpy(additive_delta).to(self.device, dtype=attn.o_proj.weight.dtype)

        def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...]:
            x = hook_inputs[0]
            t_idx = token_index if token_index >= 0 else x.shape[1] + token_index
            x_new = x.clone()
            if patch_tensor is not None:
                x_new[0, t_idx, start:end] = patch_tensor
            if delta_tensor is not None:
                x_new[0, t_idx, start:end] = x_new[0, t_idx, start:end] + delta_tensor
            return (x_new,)

        handle = attn.o_proj.register_forward_pre_hook(_hook)
        try:
            with self._inference_mode():
                out = self.model(**inputs, use_cache=False, return_dict=True, logits_to_keep=1)
            return out.logits.detach().float().cpu().numpy()[0, -1, :]
        finally:
            handle.remove()
