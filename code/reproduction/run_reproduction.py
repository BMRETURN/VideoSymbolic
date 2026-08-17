#!/usr/bin/env python3
"""
Reproduction pipeline for:
Visual symbolic mechanisms: Emergent symbol processing in Vision Language Models (ICLR 2026 Oral)

This script implements:
1) Synthetic scene-description dataset generation
2) Scene-description accuracy evaluation
3) RSA (position vs feature) on last token and prompt comma tokens
4) CMA-style head patching on three conditions
5) Position-ID additive intervention based on CMA-ranked heads

Default runtime is set for practical reproducibility. Use --full-scale for paper-scale settings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    checkpoint_name: str
    model_type: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2_vl": ModelSpec("qwen2_vl", "Qwen2-VL-7B-Instruct", "qwen2_vl"),
    "qwen3_vl": ModelSpec("qwen3_vl", "Qwen3-VL-4B-Instruct", "qwen3_vl"),
    "qwen3_5": ModelSpec("qwen3_5", "Qwen3.5-4B", "qwen3_5"),
}

COLOR_RGB = {
    "red": (214, 48, 49),
    "green": (46, 204, 113),
    "blue": (52, 152, 219),
    "yellow": (241, 196, 15),
    "purple": (155, 89, 182),
    "orange": (230, 126, 34),
    "white": (245, 245, 245),
}

SHAPES_BASE = ["circle", "square", "triangle", "cross"]
SHAPES_PCA = ["circle", "triangle", "square", "star", "heart", "cross"]
PUNCT_STRIP = "".join(ch for ch in string.punctuation if ch not in {"-", "_"})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = s.translate(str.maketrans({ch: " " for ch in PUNCT_STRIP}))
    s = re.sub(r"\s+", " ", s)
    return s


def extract_color_shape(text: str, colors: list[str], shapes: list[str]) -> tuple[str | None, str | None]:
    norm = normalize_text(text)
    found_color = None
    found_shape = None
    for c in colors:
        if re.search(rf"\b{re.escape(c)}\b", norm):
            found_color = c
            break
    for s in shapes:
        if re.search(rf"\b{re.escape(s)}\b", norm):
            found_shape = s
            break
    return found_color, found_shape


def draw_shape(draw: ImageDraw.ImageDraw, shape: str, bbox: tuple[int, int, int, int], color: tuple[int, int, int]) -> None:
    x0, y0, x1, y1 = bbox
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    w = x1 - x0
    h = y1 - y0
    if shape == "circle":
        draw.ellipse(bbox, fill=color)
        return
    if shape == "square":
        draw.rectangle(bbox, fill=color)
        return
    if shape == "triangle":
        pts = [(cx, y0), (x0, y1), (x1, y1)]
        draw.polygon(pts, fill=color)
        return
    if shape == "cross":
        t = int(min(w, h) * 0.28)
        draw.rectangle((int(cx - t / 2), y0, int(cx + t / 2), y1), fill=color)
        draw.rectangle((x0, int(cy - t / 2), x1, int(cy + t / 2)), fill=color)
        return
    if shape == "star":
        r_outer = min(w, h) * 0.5
        r_inner = r_outer * 0.45
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            r = r_outer if i % 2 == 0 else r_inner
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        draw.polygon(pts, fill=color)
        return
    if shape == "heart":
        top = y0 + h * 0.30
        draw.polygon(
            [
                (cx, y1),
                (x0 + w * 0.08, y0 + h * 0.50),
                (x0 + w * 0.16, y0 + h * 0.18),
                (cx, top),
                (x1 - w * 0.16, y0 + h * 0.18),
                (x1 - w * 0.08, y0 + h * 0.50),
            ],
            fill=color,
        )
        draw.ellipse((x0 + w * 0.10, y0 + h * 0.02, cx + w * 0.04, y0 + h * 0.52), fill=color)
        draw.ellipse((cx - w * 0.04, y0 + h * 0.02, x1 - w * 0.10, y0 + h * 0.52), fill=color)
        return
    draw.rectangle(bbox, fill=color)


def grid_image_size(grid_size: int) -> int:
    if grid_size == 2:
        return 280
    if grid_size == 3:
        return 392
    raise ValueError(f"Unsupported grid size: {grid_size}")


def grid_centers(grid_size: int, img_size: int) -> list[tuple[int, int]]:
    margin = 56
    if grid_size == 1:
        return [(img_size // 2, img_size // 2)]
    step = (img_size - 2 * margin) / (grid_size - 1)
    vals = [int(round(margin + i * step)) for i in range(grid_size)]
    out = []
    for r in range(grid_size):
        for c in range(grid_size):
            out.append((vals[c], vals[r]))
    return out


def render_scene(
    grid_size: int,
    objects: list[dict[str, Any]],
    bg_color: tuple[int, int, int] = (27, 31, 38),
    object_px: int = 56,
) -> Image.Image:
    img_size = grid_image_size(grid_size)
    img = Image.new("RGB", (img_size, img_size), color=bg_color)
    draw = ImageDraw.Draw(img)
    centers = grid_centers(grid_size, img_size)

    for obj in objects:
        pos = obj["position"]
        cx, cy = centers[pos]
        half = object_px // 2
        bbox = (cx - half, cy - half, cx + half, cy + half)
        color_rgb = COLOR_RGB[obj["color"]]
        draw_shape(draw, obj["shape"], bbox, color_rgb)
    return img


def object_phrase(obj: dict[str, Any]) -> str:
    return f"{obj['color']} {obj['shape']}"


def prompt_scene_description(described_objects: list[dict[str, Any]]) -> str:
    if not described_objects:
        raise ValueError("described_objects is empty")
    chunks = [f"a {object_phrase(o)}" for o in described_objects]
    if len(chunks) == 1:
        return f"In this image there is {chunks[0]}, and a"
    if len(chunks) == 2:
        return f"In this image there is {chunks[0]}, {chunks[1]}, and a"
    return f"In this image there is {', '.join(chunks[:-1])}, {chunks[-1]}, and a"


def target_position_rsm(positions: np.ndarray) -> np.ndarray:
    t = positions.shape[0]
    out = np.zeros((t, t), dtype=np.float32)
    max_d = 1e-8
    for i in range(t):
        for j in range(t):
            d = float(np.linalg.norm(positions[i] - positions[j]))
            out[i, j] = d
            if d > max_d:
                max_d = d
    out = 1.0 - out / max_d
    return out


def target_feature_rsm(colors: list[str], shapes: list[str]) -> np.ndarray:
    t = len(colors)
    out = np.zeros((t, t), dtype=np.float32)
    for i in range(t):
        for j in range(t):
            color_match = 1.0 if colors[i] == colors[j] else 0.0
            shape_match = 1.0 if shapes[i] == shapes[j] else 0.0
            out[i, j] = 0.5 * (color_match + shape_match)
    return out


def cosine_rsm(vectors: np.ndarray) -> np.ndarray:
    v = vectors.astype(np.float32)
    denom = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    vn = v / denom
    return vn @ vn.T


def upper_tri_flat(x: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(x.shape[0], k=1)
    return x[idx]


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.size != b.size or a.size == 0:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12
    return float((a * b).sum() / denom)


@dataclass
class Trial:
    trial_id: str
    image_path: str
    grid_size: int
    objects: list[dict[str, Any]]
    described_positions: list[int]
    target_position: int
    prompt: str
    target_color: str
    target_shape: str


def make_scene_description_trials(
    out_dir: Path,
    name: str,
    grid_size: int,
    colors: list[str],
    shapes: list[str],
    k: int,
    seed: int,
    max_trials: int | None = None,
) -> list[Trial]:
    """
    Appendix A.1 protocol: K * N * N trials, where N == number of grid positions.
    """
    set_seed(seed)
    ensure_dir(out_dir)
    image_dir = out_dir / f"{name}_images"
    ensure_dir(image_dir)

    n = grid_size * grid_size
    pool = [(c, s) for c in colors for s in shapes]
    if len(pool) < n:
        raise ValueError(f"Need at least {n} unique color-shape conjunctions; got {len(pool)}")
    conjunctions = pool[:n]

    trials: list[Trial] = []
    trial_idx = 0
    for target_obj_idx in range(n):
        for target_pos in range(n):
            for _ in range(k):
                if max_trials is not None and len(trials) >= max_trials:
                    return trials
                objects: list[dict[str, Any]] = []
                target_obj = conjunctions[target_obj_idx]
                objects.append(
                    {
                        "position": target_pos,
                        "color": target_obj[0],
                        "shape": target_obj[1],
                    }
                )
                remain_objs = [conjunctions[i] for i in range(n) if i != target_obj_idx]
                remain_positions = [p for p in range(n) if p != target_pos]
                random.shuffle(remain_objs)
                random.shuffle(remain_positions)
                for (c, s), p in zip(remain_objs, remain_positions):
                    objects.append({"position": p, "color": c, "shape": s})
                objects_sorted = sorted(objects, key=lambda x: x["position"])

                described_positions = [p for p in range(n) if p != target_pos]
                described_objs = [next(o for o in objects_sorted if o["position"] == p) for p in described_positions]
                prompt = prompt_scene_description(described_objs)
                target_obj_full = next(o for o in objects_sorted if o["position"] == target_pos)

                trial_id = f"{name}_{trial_idx:06d}"
                img_path = image_dir / f"{trial_id}.png"
                render_scene(grid_size=grid_size, objects=objects_sorted).save(img_path)

                trials.append(
                    Trial(
                        trial_id=trial_id,
                        image_path=str(img_path),
                        grid_size=grid_size,
                        objects=objects_sorted,
                        described_positions=described_positions,
                        target_position=target_pos,
                        prompt=prompt,
                        target_color=target_obj_full["color"],
                        target_shape=target_obj_full["shape"],
                    )
                )
                trial_idx += 1
    return trials


class QwenRunner:
    def __init__(self, model_key: str, checkpoint_root: Path, dtype: str = "bfloat16") -> None:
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
        self.all_text_layers = None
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
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration, Qwen3VLForConditionalGeneration
        from transformers import Qwen3_5ForConditionalGeneration

        dtype = self._resolve_dtype(torch)
        model_cls_map = {
            "qwen2_vl": Qwen2VLForConditionalGeneration,
            "qwen3_vl": Qwen3VLForConditionalGeneration,
            "qwen3_5": Qwen3_5ForConditionalGeneration,
        }
        model_cls = model_cls_map[self.model_key]
        self.model = model_cls.from_pretrained(
            str(self.model_path),
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model = self.model.to("cpu")
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(str(self.model_path))
        self.tokenizer = self.processor.tokenizer
        self.device = self._resolve_input_device(self.model, torch)
        self.all_text_layers = self.model.model.language_model.layers
        self.total_text_layers = len(self.all_text_layers)
        self.layers = []
        self.layer_map = []
        for orig_idx, layer in enumerate(self.all_text_layers):
            attn_mod = getattr(layer, "self_attn", None)
            if attn_mod is not None:
                self.layers.append(layer)
                self.layer_map.append(orig_idx)
        if not self.layers:
            raise RuntimeError(f"No self-attention layers found for model {self.model_key}")
        self.num_layers = len(self.layers)
        attn = self.layers[0].self_attn
        self.head_dim = int(getattr(attn, "head_dim", 0))
        if self.head_dim <= 0:
            cfg = getattr(attn, "config", None)
            if cfg is not None and getattr(cfg, "num_attention_heads", None):
                self.head_dim = int(cfg.hidden_size // cfg.num_attention_heads)
            else:
                raise RuntimeError(f"Cannot infer head_dim for model {self.model_key}")

        nh = getattr(attn, "num_heads", None)
        if nh is None:
            cfg = getattr(attn, "config", None)
            if cfg is not None and getattr(cfg, "num_attention_heads", None):
                nh = int(cfg.num_attention_heads)
            else:
                o_proj = getattr(attn, "o_proj", None)
                in_features = getattr(o_proj, "in_features", 0) if o_proj is not None else 0
                nh = int(in_features // self.head_dim) if in_features else 0
        self.num_heads = int(nh)
        if self.num_heads <= 0:
            raise RuntimeError(f"Cannot infer num_heads for model {self.model_key}")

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
        self.model = None
        self.tokenizer = None
        self.device = None
        self.layers = None
        self.all_text_layers = None
        self.layer_map = []
        self.total_text_layers = 0

    def _move_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved = {}
        for k, v in batch.items():
            if hasattr(v, "to"):
                moved[k] = v.to(self.device)
            else:
                moved[k] = v
        return moved

    def make_inputs(self, image_path: str, text_prompt: str) -> dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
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
        )
        inputs.pop("mm_token_type_ids", None)
        return self._move_to_device(inputs)

    def generate(self, image_path: str, text_prompt: str, max_new_tokens: int = 24) -> str:
        inputs = self.make_inputs(image_path=image_path, text_prompt=text_prompt)
        with self._inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return out

    def forward_logits_and_hidden(
        self,
        image_path: str,
        text_prompt: str,
        output_hidden_states: bool = False,
        logits_to_keep: int = 1,
    ) -> tuple[np.ndarray, list[np.ndarray] | None, np.ndarray]:
        with self._inference_mode():
            inputs = self.make_inputs(image_path=image_path, text_prompt=text_prompt)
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

    def comma_positions(self, input_ids: np.ndarray, expected_count: int | None = None) -> list[int]:
        positions = []
        for idx, token_id in enumerate(input_ids.tolist()):
            piece = self.tokenizer.decode([int(token_id)], clean_up_tokenization_spaces=False)
            if piece.strip() == ",":
                positions.append(idx)
        if expected_count is not None and len(positions) >= expected_count:
            return positions[-expected_count:]
        return positions

    def token_id_for_word(self, word: str) -> int:
        ids = self.tokenizer.encode(" " + word, add_special_tokens=False)
        if not ids:
            ids = self.tokenizer.encode(word, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Cannot tokenize word: {word}")
        return int(ids[0])

    def capture_layer_attn_input(self, inputs: dict[str, Any], token_index: int) -> dict[int, np.ndarray]:
        """
        Capture o_proj input at one token position for all layers.
        Returns: layer_idx -> [hidden_size]
        """
        cache: dict[int, np.ndarray] = {}
        hooks = []

        def make_hook(layer_idx: int) -> Callable:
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
        """
        Patch one head slice in o_proj input and return logits[-1].
        """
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
            logits = out.logits.detach().float().cpu().numpy()[0, -1, :]
            return logits
        finally:
            handle.remove()

    class _inference_mode:
        def __enter__(self) -> None:
            import torch

            self._ctx = torch.inference_mode()
            self._ctx.__enter__()
            return None

        def __exit__(self, exc_type, exc, tb) -> None:
            self._ctx.__exit__(exc_type, exc, tb)
            return None


def evaluate_scene_description(
    runner: QwenRunner,
    trials: list[Trial],
    colors: list[str],
    shapes: list[str],
    max_new_tokens: int,
) -> dict[str, Any]:
    rows = []
    correct = 0
    for tr in trials:
        pred = runner.generate(tr.image_path, tr.prompt, max_new_tokens=max_new_tokens)
        pred_color, pred_shape = extract_color_shape(pred, colors=colors, shapes=shapes)
        ok = pred_color == tr.target_color and pred_shape == tr.target_shape
        correct += int(ok)
        rows.append(
            {
                "trial_id": tr.trial_id,
                "prompt": tr.prompt,
                "target_color": tr.target_color,
                "target_shape": tr.target_shape,
                "prediction": pred,
                "pred_color": pred_color,
                "pred_shape": pred_shape,
                "correct": ok,
            }
        )
    acc = correct / max(1, len(trials))
    return {"accuracy": acc, "num_trials": len(trials), "rows": rows}


def run_rsa(
    runner: QwenRunner,
    trials: list[Trial],
) -> dict[str, Any]:
    """
    Appendix A.2:
    - Last-token RSA
    - Prompt comma-token RSA (averaged across comma indices)
    """
    last_vectors_by_layer: dict[int, list[np.ndarray]] = defaultdict(list)
    comma_vectors_by_layer_and_slot: dict[int, dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))

    target_positions_xy = []
    target_colors = []
    target_shapes = []

    described_positions_by_slot: dict[int, list[np.ndarray]] = defaultdict(list)
    described_colors_by_slot: dict[int, list[str]] = defaultdict(list)
    described_shapes_by_slot: dict[int, list[str]] = defaultdict(list)

    for tr in trials:
        logits, hidden_states, input_ids = runner.forward_logits_and_hidden(
            image_path=tr.image_path,
            text_prompt=tr.prompt,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        assert hidden_states is not None
        last_idx = hidden_states[0].shape[0] - 1
        comma_pos = runner.comma_positions(input_ids=input_ids, expected_count=len(tr.described_positions))

        grid_n = tr.grid_size
        row = tr.target_position // grid_n
        col = tr.target_position % grid_n
        target_positions_xy.append(np.array([col, row], dtype=np.float32))
        target_colors.append(tr.target_color)
        target_shapes.append(tr.target_shape)

        for slot_idx, p in enumerate(tr.described_positions):
            prow = p // grid_n
            pcol = p % grid_n
            dobj = next(o for o in tr.objects if o["position"] == p)
            described_positions_by_slot[slot_idx].append(np.array([pcol, prow], dtype=np.float32))
            described_colors_by_slot[slot_idx].append(dobj["color"])
            described_shapes_by_slot[slot_idx].append(dobj["shape"])

        for l_idx in range(1, len(hidden_states)):
            h = hidden_states[l_idx]
            last_vectors_by_layer[l_idx - 1].append(h[last_idx].copy())
            for slot_idx, cidx in enumerate(comma_pos):
                comma_vectors_by_layer_and_slot[l_idx - 1][slot_idx].append(h[cidx].copy())

    target_pos_rsm = target_position_rsm(np.stack(target_positions_xy, axis=0))
    target_feat_rsm = target_feature_rsm(target_colors, target_shapes)
    target_pos_flat = upper_tri_flat(target_pos_rsm)
    target_feat_flat = upper_tri_flat(target_feat_rsm)

    last_token_position_r = {}
    last_token_feature_r = {}

    for layer_idx in sorted(last_vectors_by_layer.keys()):
        model_rsm = cosine_rsm(np.stack(last_vectors_by_layer[layer_idx], axis=0))
        model_flat = upper_tri_flat(model_rsm)
        last_token_position_r[layer_idx] = pearson_corr(model_flat, target_pos_flat)
        last_token_feature_r[layer_idx] = pearson_corr(model_flat, target_feat_flat)

    prompt_position_r = {}
    prompt_feature_r = {}
    for layer_idx in sorted(comma_vectors_by_layer_and_slot.keys()):
        slot_pos = []
        slot_feat = []
        for slot_idx in sorted(comma_vectors_by_layer_and_slot[layer_idx].keys()):
            vecs = np.stack(comma_vectors_by_layer_and_slot[layer_idx][slot_idx], axis=0)
            model_flat = upper_tri_flat(cosine_rsm(vecs))
            slot_pos_rsm = target_position_rsm(np.stack(described_positions_by_slot[slot_idx], axis=0))
            slot_feat_rsm = target_feature_rsm(
                described_colors_by_slot[slot_idx],
                described_shapes_by_slot[slot_idx],
            )
            slot_pos.append(pearson_corr(model_flat, upper_tri_flat(slot_pos_rsm)))
            slot_feat.append(pearson_corr(model_flat, upper_tri_flat(slot_feat_rsm)))
        prompt_position_r[layer_idx] = float(np.nanmean(slot_pos)) if slot_pos else float("nan")
        prompt_feature_r[layer_idx] = float(np.nanmean(slot_feat)) if slot_feat else float("nan")

    return {
        "last_token_position_r": last_token_position_r,
        "last_token_feature_r": last_token_feature_r,
        "prompt_token_position_r": prompt_position_r,
        "prompt_token_feature_r": prompt_feature_r,
    }


@dataclass
class CMASample:
    c1_image: str
    c1_prompt: str
    c2_image: str
    c2_prompt: str
    a1: str
    a1_star: str
    patch_token: str  # "comma" or "last"


def make_cma_samples(
    out_dir: Path,
    condition: str,
    num_samples: int,
    seed: int,
) -> list[CMASample]:
    """
    Implements Appendix A.3 style CMA contexts for:
    - id_retrieval
    - id_selection
    - feature_retrieval
    """
    set_seed(seed)
    ensure_dir(out_dir)
    img_dir = out_dir / f"cma_{condition}_images"
    ensure_dir(img_dir)

    colors = ["red", "green", "blue", "yellow", "purple", "orange"]
    shapes = ["circle", "square", "triangle", "cross"]
    samples: list[CMASample] = []

    for i in range(num_samples):
        cA, cB, cC = random.sample(colors, k=3)
        sA, sB = random.sample(shapes, k=2)

        # c1: object A at pos 0, object B at pos 1
        # c2 for id conditions: swap positions
        objs_c1 = [
            {"position": 0, "color": cA, "shape": sA},
            {"position": 1, "color": cB, "shape": sB},
        ]
        objs_c2_swap = [
            {"position": 1, "color": cA, "shape": sA},
            {"position": 0, "color": cB, "shape": sB},
        ]
        prompt = f"In this image there is a {cA} {sA}, and a"

        c1_path = img_dir / f"{condition}_{i:04d}_c1.png"
        render_scene(grid_size=2, objects=objs_c1).save(c1_path)

        if condition in {"id_retrieval", "id_selection"}:
            c2_path = img_dir / f"{condition}_{i:04d}_c2.png"
            render_scene(grid_size=2, objects=objs_c2_swap).save(c2_path)
            a1 = cB
            a1_star = cA
            patch_token = "comma" if condition == "id_retrieval" else "last"
            samples.append(
                CMASample(
                    c1_image=str(c1_path),
                    c1_prompt=prompt,
                    c2_image=str(c2_path),
                    c2_prompt=prompt,
                    a1=a1,
                    a1_star=a1_star,
                    patch_token=patch_token,
                )
            )
            continue

        if condition == "feature_retrieval":
            objs_c2_feat = [
                {"position": 0, "color": cA, "shape": sA},
                {"position": 1, "color": cC, "shape": sB},
            ]
            c2_path = img_dir / f"{condition}_{i:04d}_c2.png"
            render_scene(grid_size=2, objects=objs_c2_feat).save(c2_path)
            a1 = cB
            a1_star = cC
            samples.append(
                CMASample(
                    c1_image=str(c1_path),
                    c1_prompt=prompt,
                    c2_image=str(c2_path),
                    c2_prompt=prompt,
                    a1=a1,
                    a1_star=a1_star,
                    patch_token="last",
                )
            )
            continue
        raise ValueError(f"Unknown condition: {condition}")
    return samples


def run_cma_condition(
    runner: QwenRunner,
    samples: list[CMASample],
    max_layers: int | None = None,
    max_heads: int | None = None,
    head_stride: int = 1,
) -> dict[str, Any]:
    import numpy as np

    layer_indices = list(range(runner.num_layers))
    if max_layers is not None:
        layer_indices = layer_indices[:max_layers]

    head_indices = list(range(0, runner.num_heads, max(1, head_stride)))
    if max_heads is not None:
        head_indices = head_indices[:max_heads]

    score_sum = np.zeros((runner.num_layers, runner.num_heads), dtype=np.float64)
    score_cnt = np.zeros((runner.num_layers, runner.num_heads), dtype=np.int32)

    for s in samples:
        c1_inputs = runner.make_inputs(image_path=s.c1_image, text_prompt=s.c1_prompt)
        c2_inputs = runner.make_inputs(image_path=s.c2_image, text_prompt=s.c2_prompt)
        ids_c1 = c1_inputs["input_ids"].detach().cpu().numpy()[0]

        if s.patch_token == "comma":
            commas = runner.comma_positions(ids_c1, expected_count=1)
            patch_token_idx = commas[-1] if commas else (len(ids_c1) - 2)
        else:
            patch_token_idx = -1

        # Baseline logits on c1
        with runner._inference_mode():
            out_c1 = runner.model(**c1_inputs, use_cache=False, return_dict=True, logits_to_keep=1)
        base_logits = out_c1.logits.detach().float().cpu().numpy()[0, -1, :]

        a1_id = runner.token_id_for_word(s.a1)
        a1s_id = runner.token_id_for_word(s.a1_star)
        base_term = float(base_logits[a1s_id] - base_logits[a1_id])

        # donor activations from c2, all layers
        donor_by_layer = runner.capture_layer_attn_input(c2_inputs, token_index=patch_token_idx)

        for l in layer_indices:
            donor_full = donor_by_layer[l]
            for h in head_indices:
                start = h * runner.head_dim
                end = (h + 1) * runner.head_dim
                patch_vec = donor_full[start:end]
                patched_logits = runner.forward_with_single_head_patch(
                    inputs=c1_inputs,
                    layer_idx=l,
                    head_idx=h,
                    token_index=patch_token_idx,
                    patch_vec=patch_vec,
                )
                s_val = float((patched_logits[a1s_id] - patched_logits[a1_id]) - base_term)
                score_sum[l, h] += s_val
                score_cnt[l, h] += 1

    score = np.zeros_like(score_sum)
    valid = score_cnt > 0
    score[valid] = score_sum[valid] / score_cnt[valid]
    flat_heads = []
    for l in layer_indices:
        for h in head_indices:
            flat_heads.append({"layer": l, "head": h, "score": float(score[l, h])})
    flat_heads.sort(key=lambda x: x["score"], reverse=True)
    return {
        "scores": score.tolist(),
        "counts": score_cnt.tolist(),
        "evaluated_layers": layer_indices,
        "evaluated_heads": head_indices,
        "top_heads": flat_heads[:200],
    }


def build_id_selection_intervention_dataset(
    out_dir: Path,
    num_trials: int,
    seed: int,
) -> list[Trial]:
    set_seed(seed)
    ensure_dir(out_dir)
    img_dir = out_dir / "intervention_images"
    ensure_dir(img_dir)
    colors = ["red", "green", "blue", "yellow", "purple", "orange"]
    shapes = ["circle", "square", "triangle", "cross"]

    trials = []
    for i in range(num_trials):
        c1, c2 = random.sample(colors, 2)
        s1, s2 = random.sample(shapes, 2)
        pos0_obj = {"position": 0, "color": c1, "shape": s1}
        pos1_obj = {"position": 1, "color": c2, "shape": s2}
        objs = [pos0_obj, pos1_obj]
        target_pos = random.choice([0, 1])
        described_pos = 1 - target_pos
        d_obj = pos0_obj if described_pos == 0 else pos1_obj
        t_obj = pos0_obj if target_pos == 0 else pos1_obj
        prompt = f"In this image there is a {d_obj['color']} {d_obj['shape']}, and a"

        trial_id = f"intervention_{i:05d}"
        img_path = img_dir / f"{trial_id}.png"
        render_scene(grid_size=2, objects=objs).save(img_path)
        trials.append(
            Trial(
                trial_id=trial_id,
                image_path=str(img_path),
                grid_size=2,
                objects=objs,
                described_positions=[described_pos],
                target_position=target_pos,
                prompt=prompt,
                target_color=t_obj["color"],
                target_shape=t_obj["shape"],
            )
        )
    return trials


def estimate_position_id_prototypes(
    runner: QwenRunner,
    trials: list[Trial],
    selected_heads: list[tuple[int, int]],
) -> dict[int, dict[tuple[int, int], np.ndarray]]:
    """
    Estimate d_i prototypes for i in {0,1} (ID left/right in 2-object setting)
    on ID-selection stage (last token, o_proj input slice).
    """
    acc: dict[int, dict[tuple[int, int], list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for tr in trials:
        inputs = runner.make_inputs(image_path=tr.image_path, text_prompt=tr.prompt)
        donor_by_layer = runner.capture_layer_attn_input(inputs, token_index=-1)
        target_pos = tr.target_position
        for layer_idx, head_idx in selected_heads:
            full = donor_by_layer[layer_idx]
            s = head_idx * runner.head_dim
            e = (head_idx + 1) * runner.head_dim
            acc[target_pos][(layer_idx, head_idx)].append(full[s:e].copy())

    out: dict[int, dict[tuple[int, int], np.ndarray]] = {0: {}, 1: {}}
    for pos in [0, 1]:
        for key, vecs in acc[pos].items():
            out[pos][key] = np.mean(np.stack(vecs, axis=0), axis=0)
    return out


def run_id_selection_intervention(
    runner: QwenRunner,
    test_trials: list[Trial],
    selected_heads: list[tuple[int, int]],
    prototypes: dict[int, dict[tuple[int, int], np.ndarray]],
    alpha: float,
    colors: list[str],
    shapes: list[str],
) -> dict[str, Any]:
    import torch

    rows = []
    ok = 0
    for tr in test_trials:
        flip_target = 1 - tr.target_position
        c1_inputs = runner.make_inputs(image_path=tr.image_path, text_prompt=tr.prompt)
        # baseline generation
        base_text = runner.generate(tr.image_path, tr.prompt, max_new_tokens=24)
        base_color, base_shape = extract_color_shape(base_text, colors, shapes)

        # patch hooks for all selected heads
        hooks = []
        handles = []
        for layer_idx, head_idx in selected_heads:
            attn = runner.layers[layer_idx].self_attn
            s = head_idx * runner.head_dim
            e = (head_idx + 1) * runner.head_dim
            if (layer_idx, head_idx) not in prototypes[flip_target] or (layer_idx, head_idx) not in prototypes[tr.target_position]:
                continue
            delta = prototypes[flip_target][(layer_idx, head_idx)] - prototypes[tr.target_position][(layer_idx, head_idx)]
            delta = alpha * delta
            delta_tensor = torch.from_numpy(delta).to(runner.device, dtype=attn.o_proj.weight.dtype)

            def make_hook(start: int, end: int, dt: Any) -> Callable:
                def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...]:
                    x = hook_inputs[0]
                    t_idx = x.shape[1] - 1
                    x_new = x.clone()
                    x_new[0, t_idx, start:end] = x_new[0, t_idx, start:end] + dt
                    return (x_new,)

                return _hook

            handles.append(attn.o_proj.register_forward_pre_hook(make_hook(s, e, delta_tensor)))

        try:
            with runner._inference_mode():
                generated_ids = runner.model.generate(**c1_inputs, max_new_tokens=24, do_sample=False)
            trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(c1_inputs["input_ids"], generated_ids)]
            patched_text = runner.processor.batch_decode(
                trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        finally:
            for h in handles:
                h.remove()

        patched_color, patched_shape = extract_color_shape(patched_text, colors, shapes)
        flip_obj = next(o for o in tr.objects if o["position"] == flip_target)
        succ = patched_color == flip_obj["color"] and patched_shape == flip_obj["shape"]
        ok += int(succ)
        rows.append(
            {
                "trial_id": tr.trial_id,
                "prompt": tr.prompt,
                "original_target_position": tr.target_position,
                "flip_target_position": flip_target,
                "baseline_prediction": base_text,
                "baseline_color": base_color,
                "baseline_shape": base_shape,
                "patched_prediction": patched_text,
                "patched_color": patched_color,
                "patched_shape": patched_shape,
                "flip_target_color": flip_obj["color"],
                "flip_target_shape": flip_obj["shape"],
                "success": succ,
            }
        )
    return {"accuracy": ok / max(1, len(test_trials)), "num_trials": len(test_trials), "rows": rows}


def select_top_heads(cma_result: dict[str, Any], top_k: int) -> list[tuple[int, int]]:
    heads = cma_result["top_heads"][:top_k]
    return [(int(h["layer"]), int(h["head"])) for h in heads]


def save_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_one_model(args: argparse.Namespace, model_key: str, global_out: Path) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    model_out = global_out / model_key
    ensure_dir(model_out)

    runner = QwenRunner(
        model_key=model_key,
        checkpoint_root=Path(args.checkpoints_root),
        dtype=args.dtype,
    )
    runner.load()
    try:
        colors_main = ["red", "green", "blue", "yellow"]
        shapes_main = SHAPES_BASE
        k_scene = 1 if args.quick else args.scene_k
        max_scene_trials = args.max_scene_trials if args.quick else None
        scene_trials = make_scene_description_trials(
            out_dir=model_out / "dataset",
            name="scene_description",
            grid_size=2,
            colors=colors_main,
            shapes=shapes_main,
            k=k_scene,
            seed=args.seed,
            max_trials=max_scene_trials,
        )
        scene_eval = evaluate_scene_description(
            runner=runner,
            trials=scene_trials,
            colors=colors_main,
            shapes=shapes_main,
            max_new_tokens=args.max_new_tokens,
        )
        save_json(model_out / "scene_description_eval.json", scene_eval)

        rsa_trials = scene_trials[: args.rsa_trials]
        rsa_res = run_rsa(runner=runner, trials=rsa_trials)
        save_json(model_out / "rsa_results.json", rsa_res)

        cma_summary: dict[str, Any] = {}
        for cond in ["id_retrieval", "id_selection", "feature_retrieval"]:
            samples = make_cma_samples(
                out_dir=model_out / "dataset",
                condition=cond,
                num_samples=args.cma_samples if not args.quick else min(4, args.cma_samples),
                seed=args.seed + hash(cond) % 1000,
            )
            cond_res = run_cma_condition(
                runner=runner,
                samples=samples,
                max_layers=args.cma_max_layers if args.quick else None,
                max_heads=args.cma_max_heads if args.quick else None,
                head_stride=args.cma_head_stride,
            )
            cma_summary[cond] = cond_res
            save_json(model_out / f"cma_{cond}.json", cond_res)

        idsel_heads = select_top_heads(cma_summary["id_selection"], top_k=args.intervention_top_k)
        source_trials = build_id_selection_intervention_dataset(
            out_dir=model_out / "dataset",
            num_trials=args.intervention_source_trials if not args.quick else min(12, args.intervention_source_trials),
            seed=args.seed + 123,
        )
        target_trials = build_id_selection_intervention_dataset(
            out_dir=model_out / "dataset",
            num_trials=args.intervention_target_trials if not args.quick else min(12, args.intervention_target_trials),
            seed=args.seed + 456,
        )
        prototypes = estimate_position_id_prototypes(
            runner=runner,
            trials=source_trials,
            selected_heads=idsel_heads,
        )
        intervention_res = run_id_selection_intervention(
            runner=runner,
            test_trials=target_trials,
            selected_heads=idsel_heads,
            prototypes=prototypes,
            alpha=args.intervention_alpha,
            colors=["red", "green", "blue", "yellow", "purple", "orange"],
            shapes=SHAPES_BASE,
        )
        save_json(model_out / "id_selection_intervention.json", intervention_res)

        summary = {
            "model": spec.key,
            "checkpoint": str(runner.model_path),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "num_layers": runner.num_layers,
            "total_text_layers": runner.total_text_layers,
            "num_heads": runner.num_heads,
            "head_dim": runner.head_dim,
            "scene_description_accuracy": scene_eval["accuracy"],
            "scene_description_trials": scene_eval["num_trials"],
            "rsa_trials": len(rsa_trials),
            "cma_conditions": {
                k: {
                    "evaluated_layers": len(v["evaluated_layers"]),
                    "evaluated_heads_per_layer": len(v["evaluated_heads"]),
                    "top_head": v["top_heads"][0] if v["top_heads"] else None,
                }
                for k, v in cma_summary.items()
            },
            "id_selection_intervention_accuracy": intervention_res["accuracy"],
        }
        save_json(model_out / "summary.json", summary)
        return summary
    finally:
        runner.unload()


def build_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    workspace_root = here.parents[3]

    p = argparse.ArgumentParser(description="Reproduce visual-symbolic experiments on Qwen2-VL/Qwen3-VL/Qwen3.5")
    p.add_argument("--models", nargs="+", default=["qwen2_vl", "qwen3_vl", "qwen3_5"], choices=list(MODEL_SPECS.keys()))
    p.add_argument("--checkpoints-root", type=str, default=str(workspace_root / "checkpoints"))
    p.add_argument("--output-dir", type=str, default=str(here / "outputs"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--quick", action="store_true", help="Quick validation mode on reduced datasets.")
    p.add_argument("--full-scale", action="store_true", help="Use paper-scale trial counts where feasible.")
    p.add_argument("--max-new-tokens", type=int, default=24)

    # Scene description/RSA
    p.add_argument("--scene-k", type=int, default=100, help="K in K*N*N for 2x2 dataset (paper-like: 100).")
    p.add_argument("--max-scene-trials", type=int, default=160, help="Cap for quick runs; ignored by --full-scale.")
    p.add_argument("--rsa-trials", type=int, default=80)

    # CMA
    p.add_argument("--cma-samples", type=int, default=50, help="Paper-like: 50 samples per condition.")
    p.add_argument("--cma-max-layers", type=int, default=10, help="Quick mode layer cap.")
    p.add_argument("--cma-max-heads", type=int, default=8, help="Quick mode head cap.")
    p.add_argument("--cma-head-stride", type=int, default=1)

    # Intervention
    p.add_argument("--intervention-top-k", type=int, default=10)
    p.add_argument("--intervention-alpha", type=float, default=2.0)
    p.add_argument("--intervention-source-trials", type=int, default=80)
    p.add_argument("--intervention-target-trials", type=int, default=80)
    return p.parse_args()


def main() -> int:
    args = build_args()
    if args.full_scale:
        args.quick = False
        args.max_scene_trials = None
        args.rsa_trials = 1600
        args.cma_max_layers = None
        args.cma_max_heads = None
        args.cma_samples = max(args.cma_samples, 50)
        args.intervention_source_trials = max(args.intervention_source_trials, 200)
        args.intervention_target_trials = max(args.intervention_target_trials, 200)

    set_seed(args.seed)
    out_root = Path(args.output_dir)
    ensure_dir(out_root)

    run_meta = {
        "timestamp": int(time.time()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "args": vars(args),
    }
    save_json(out_root / "run_meta.json", run_meta)

    all_summary = {}
    for model_key in args.models:
        print(f"\n=== Running reproduction for {model_key} ===")
        summary = run_one_model(args, model_key=model_key, global_out=out_root)
        all_summary[model_key] = summary
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    save_json(out_root / "all_models_summary.json", all_summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
