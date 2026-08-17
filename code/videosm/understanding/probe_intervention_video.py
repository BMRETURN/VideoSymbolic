#!/usr/bin/env python3
"""Video intervention probing using CMA-ranked heads."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from eval_tasks import parse_answer_by_space


def select_top_heads(head_ranking: dict[str, Any], condition: str, top_k: int) -> list[tuple[int, int]]:
    rows = head_ranking.get(condition, [])
    return [(int(x["layer"]), int(x["head"])) for x in rows[:top_k]]


def estimate_position_prototypes(
    runner: Any,
    cma_groups: list[dict[str, Any]],
    selected_heads: list[tuple[int, int]],
    fps: float = 1.0,
    max_samples: int = 24,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    """
    Prototype labels are 'left' and 'right' on prompt_selection with clean videos.
    """
    acc: dict[str, dict[tuple[int, int], list[np.ndarray]]] = {"left": {}, "right": {}}
    for row in cma_groups[:max_samples]:
        label = str(row.get("a1_selection", "")).lower().strip()
        if label not in {"left", "right"}:
            continue
        try:
            inputs = runner.make_inputs(
                video_path=row["clean_video"],
                text_prompt=row["prompt_selection"],
                fps=fps,
            )
            donor = runner.capture_layer_attn_input(inputs, token_index=-1)
            for layer_idx, head_idx in selected_heads:
                full = donor[layer_idx]
                s = head_idx * runner.head_dim
                e = (head_idx + 1) * runner.head_dim
                key = (layer_idx, head_idx)
                acc[label].setdefault(key, []).append(full[s:e].copy())
        except Exception:
            continue

    out: dict[str, dict[tuple[int, int], np.ndarray]] = {"left": {}, "right": {}}
    for label in ["left", "right"]:
        for key, vecs in acc[label].items():
            out[label][key] = np.mean(np.stack(vecs, axis=0), axis=0)
    return out


def save_prototype_bank(path: Path, prototypes: dict[str, dict[tuple[int, int], np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {}
    meta = {"keys": []}
    for label, label_bank in prototypes.items():
        for (l, h), vec in label_bank.items():
            k = f"{label}__L{l}_H{h}"
            flat[k] = vec
            meta["keys"].append(k)
    np.savez(path, **flat)
    with path.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def run_intervention(
    runner: Any,
    cma_groups: list[dict[str, Any]],
    selected_heads: list[tuple[int, int]],
    prototypes: dict[str, dict[tuple[int, int], np.ndarray]],
    alpha: float = 2.0,
    fps: float = 1.0,
    max_samples: int = 24,
) -> dict[str, Any]:
    import torch

    rows: list[dict[str, Any]] = []
    succ = 0
    attempted = 0
    baseline_correct = 0
    target_hits_all = 0

    for row in cma_groups[:max_samples]:
        base_label = str(row.get("a1_selection", "")).lower().strip()
        flip_label = str(row.get("a1_star_selection", "")).lower().strip()
        if base_label not in {"left", "right"} or flip_label not in {"left", "right"}:
            continue
        if base_label == flip_label:
            continue
        attempted += 1

        try:
            prompt = row["prompt_selection"]
            c1_inputs = runner.make_inputs(video_path=row["clean_video"], text_prompt=prompt, fps=fps)
            baseline_text = runner.generate(row["clean_video"], prompt, fps=fps, max_new_tokens=16)
            baseline_parsed = parse_answer_by_space(baseline_text, ["left", "right"])

            handles = []
            for layer_idx, head_idx in selected_heads:
                if (layer_idx, head_idx) not in prototypes[base_label]:
                    continue
                if (layer_idx, head_idx) not in prototypes[flip_label]:
                    continue
                delta = alpha * (prototypes[flip_label][(layer_idx, head_idx)] - prototypes[base_label][(layer_idx, head_idx)])
                attn = runner.layers[layer_idx].self_attn
                s = head_idx * runner.head_dim
                e = (head_idx + 1) * runner.head_dim
                delta_t = torch.from_numpy(delta).to(runner.device, dtype=attn.o_proj.weight.dtype)

                def make_hook(start: int, end: int, dt: Any):
                    def _hook(_module: Any, hook_inputs: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = hook_inputs[0]
                        t_idx = x.shape[1] - 1
                        x_new = x.clone()
                        x_new[0, t_idx, start:end] = x_new[0, t_idx, start:end] + dt
                        return (x_new,)

                    return _hook

                handles.append(attn.o_proj.register_forward_pre_hook(make_hook(s, e, delta_t)))

            try:
                with runner._inference_mode():
                    generated_ids = runner.model.generate(**c1_inputs, max_new_tokens=16, do_sample=False)
                trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(c1_inputs["input_ids"], generated_ids)]
                patched_text = runner.processor.batch_decode(
                    trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )[0]
            finally:
                for h in handles:
                    h.remove()

            patched_parsed = parse_answer_by_space(patched_text, ["left", "right"])
            eligible = baseline_parsed.lower() == base_label
            ok = eligible and patched_parsed.lower() == flip_label and patched_parsed.lower() != baseline_parsed.lower()
            baseline_correct += int(eligible)
            target_hits_all += int(patched_parsed.lower() == flip_label)
            succ += int(ok)
            rows.append(
                {
                    "group_id": row.get("group_id", ""),
                    "base_label": base_label,
                    "flip_label": flip_label,
                    "baseline_text": baseline_text,
                    "baseline_parsed": baseline_parsed,
                    "patched_text": patched_text,
                    "patched_parsed": patched_parsed,
                    "eligible_baseline_correct": eligible,
                    "success": ok,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "group_id": row.get("group_id", ""),
                    "base_label": base_label,
                    "flip_label": flip_label,
                    "error": f"{type(exc).__name__}: {exc}",
                    "success": False,
                }
            )

    return {
        "num_attempted_samples": attempted,
        "num_baseline_correct": baseline_correct,
        "num_valid_samples": baseline_correct,
        "num_success": succ,
        "flip_accuracy": (succ / baseline_correct) if baseline_correct > 0 else 0.0,
        "patched_target_rate_all": (target_hits_all / attempted) if attempted > 0 else 0.0,
        "rows": rows,
    }
