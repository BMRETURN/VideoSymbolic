#!/usr/bin/env python3
"""Video CMA probing for temporal-ID retrieval/selection/feature stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


CONDITIONS = {
    "temporal_id_retrieval": {
        "prompt_key": "prompt_retrieval",
        "a1_key": "a1_retrieval",
        "a1_star_key": "a1_star_retrieval",
        "donor_video_key": "swap_id_video",
        "patch_token": "mention",
    },
    "temporal_id_selection": {
        "prompt_key": "prompt_selection",
        "a1_key": "a1_selection",
        "a1_star_key": "a1_star_selection",
        "donor_video_key": "swap_id_video",
        "patch_token": "last",
    },
    "feature_retrieval": {
        "prompt_key": "prompt_feature",
        "a1_key": "a1_feature",
        "a1_star_key": "a1_star_feature",
        "donor_video_key": "swap_feat_video",
        "patch_token": "last",
    },
}


def _take_rows(rows: list[dict[str, Any]], max_items: int | None) -> list[dict[str, Any]]:
    if max_items is None or max_items < 0:
        return rows
    return rows[: max(0, int(max_items))]


def _index_subset(total: int, max_items: int | None, stride: int) -> list[int]:
    out = list(range(0, total, max(1, stride)))
    if max_items is None or max_items < 0:
        return out
    limit = max(0, int(max_items))
    if limit == 0:
        return []
    if len(out) <= limit:
        return out
    positions = np.linspace(0, len(out) - 1, num=limit)
    return sorted({out[int(round(x))] for x in positions})


def _save_ckpt(
    path: Path,
    condition: str,
    layer_indices: list[int],
    head_indices: list[int],
    score_sum: np.ndarray,
    score_cnt: np.ndarray,
    failures: list[dict[str, Any]],
    group_scores: list[dict[str, Any]],
    next_group_idx: int,
    num_input_groups: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "checkpoint_version": 2,
        "condition": condition,
        "next_group_idx": int(next_group_idx),
        "num_input_groups": int(num_input_groups),
        "evaluated_layers": [int(x) for x in layer_indices],
        "evaluated_heads": [int(x) for x in head_indices],
        "score_sum": score_sum.tolist(),
        "score_cnt": score_cnt.tolist(),
        "failures": failures,
        "group_scores": group_scores,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    tmp.replace(path)


def _load_ckpt(
    path: Path,
    condition: str,
    layer_indices: list[int],
    head_indices: list[int],
    num_layers: int,
    num_heads: int,
    num_input_groups: int,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, dict):
            return None
        if int(obj.get("checkpoint_version", 1)) < 2:
            return None
        if str(obj.get("condition", "")) != condition:
            return None
        if int(obj.get("num_input_groups", -1)) != int(num_input_groups):
            return None

        ckpt_layers = [int(x) for x in obj.get("evaluated_layers", [])]
        ckpt_heads = [int(x) for x in obj.get("evaluated_heads", [])]
        if ckpt_layers != layer_indices or ckpt_heads != head_indices:
            return None

        score_sum = np.array(obj.get("score_sum", []), dtype=np.float64)
        score_cnt = np.array(obj.get("score_cnt", []), dtype=np.int32)
        if score_sum.shape != (num_layers, num_heads) or score_cnt.shape != (num_layers, num_heads):
            return None

        failures = obj.get("failures", [])
        if not isinstance(failures, list):
            failures = []
        group_scores = obj.get("group_scores", [])
        if not isinstance(group_scores, list):
            return None
        if len(group_scores) + len(failures) != int(obj.get("next_group_idx", 0)):
            return None

        return {
            "next_group_idx": int(obj.get("next_group_idx", 0)),
            "score_sum": score_sum,
            "score_cnt": score_cnt,
            "failures": failures,
            "group_scores": group_scores,
        }
    except Exception:
        return None


def run_cma_condition_video(
    runner: Any,
    cma_groups: list[dict[str, Any]],
    condition: str,
    fps: float = 1.0,
    max_samples: int | None = 8,
    max_layers: int | None = None,
    max_heads: int | None = None,
    head_stride: int = 1,
    checkpoint_path: str | Path | None = None,
    save_every_groups: int = 10,
    resume: bool = False,
) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown CMA condition: {condition}")
    cfg = CONDITIONS[condition]
    groups = _take_rows(cma_groups, max_samples)

    layer_indices = _index_subset(runner.num_layers, max_layers, stride=1)
    head_indices = _index_subset(runner.num_heads, max_heads, stride=head_stride)

    score_sum = np.zeros((runner.num_layers, runner.num_heads), dtype=np.float64)
    score_cnt = np.zeros((runner.num_layers, runner.num_heads), dtype=np.int32)
    failures: list[dict[str, Any]] = []
    group_scores: list[dict[str, Any]] = []

    ckpt_file = Path(checkpoint_path).resolve() if checkpoint_path else None
    next_group_idx = 0
    used_checkpoint = False
    if resume and ckpt_file is not None:
        loaded = _load_ckpt(
            path=ckpt_file,
            condition=condition,
            layer_indices=layer_indices,
            head_indices=head_indices,
            num_layers=runner.num_layers,
            num_heads=runner.num_heads,
            num_input_groups=len(groups),
        )
        if loaded is not None:
            score_sum = loaded["score_sum"]
            score_cnt = loaded["score_cnt"]
            failures = loaded["failures"]
            group_scores = loaded["group_scores"]
            next_group_idx = max(0, min(len(groups), int(loaded["next_group_idx"])))
            used_checkpoint = next_group_idx > 0

    stride_save = max(1, int(save_every_groups))

    for group_idx in range(next_group_idx, len(groups)):
        row = groups[group_idx]
        try:
            per_group: list[dict[str, Any]] = []
            prompt = row[cfg["prompt_key"]]
            c1_inputs = runner.make_inputs(video_path=row["clean_video"], text_prompt=prompt, fps=fps)
            c2_inputs = runner.make_inputs(video_path=row[cfg["donor_video_key"]], text_prompt=prompt, fps=fps)
            ids_c1 = c1_inputs["input_ids"].detach().cpu().numpy()[0]

            if cfg["patch_token"] == "mention":
                phrase = str(row.get("mention_phrase", "EntityA"))
                token_idx = runner.find_token_index_for_phrase(ids_c1, phrase)
                if token_idx < 0:
                    token_idx = max(0, len(ids_c1) // 2)
            else:
                token_idx = -1

            with runner._inference_mode():
                out_c1 = runner.model(**c1_inputs, use_cache=False, return_dict=True, logits_to_keep=1)
            base_logits = out_c1.logits.detach().float().cpu().numpy()[0, -1, :]

            a1 = str(row[cfg["a1_key"]]).strip()
            a1_star = str(row[cfg["a1_star_key"]]).strip()
            a1_id = runner.token_id_for_word(a1)
            a1_star_id = runner.token_id_for_word(a1_star)
            base_term = float(base_logits[a1_star_id] - base_logits[a1_id])

            donor_by_layer = runner.capture_layer_attn_input(c2_inputs, token_index=token_idx)
            for l in layer_indices:
                full = donor_by_layer[l]
                for h in head_indices:
                    s = h * runner.head_dim
                    e = (h + 1) * runner.head_dim
                    patch_vec = full[s:e]
                    logits = runner.forward_with_single_head_patch(
                        inputs=c1_inputs,
                        layer_idx=l,
                        head_idx=h,
                        token_index=token_idx,
                        patch_vec=patch_vec,
                    )
                    s_val = float((logits[a1_star_id] - logits[a1_id]) - base_term)
                    per_group.append({"layer": l, "head": h, "score": s_val})
                    score_sum[l, h] += s_val
                    score_cnt[l, h] += 1
            group_scores.append({"group_id": row.get("group_id", ""), "scores": per_group})
        except Exception as exc:
            failures.append({"group_id": row.get("group_id", ""), "error": f"{type(exc).__name__}: {exc}"})

        if ckpt_file is not None and ((group_idx + 1) % stride_save == 0 or (group_idx + 1) == len(groups)):
            _save_ckpt(
                path=ckpt_file,
                condition=condition,
                layer_indices=layer_indices,
                head_indices=head_indices,
                score_sum=score_sum,
                score_cnt=score_cnt,
                failures=failures,
                group_scores=group_scores,
                next_group_idx=group_idx + 1,
                num_input_groups=len(groups),
            )

    score = np.zeros_like(score_sum)
    valid = score_cnt > 0
    score[valid] = score_sum[valid] / score_cnt[valid]

    top = []
    for l in layer_indices:
        for h in head_indices:
            top.append({"layer": l, "head": h, "score": float(score[l, h])})
    top.sort(key=lambda x: x["score"], reverse=True)
    bottom = sorted(top, key=lambda x: x["score"])[:200]

    return {
        "condition": condition,
        "num_input_groups": len(groups),
        "num_failures": len(failures),
        "failures": failures[:100],
        "group_scores": group_scores,
        "scores": score.tolist(),
        "counts": score_cnt.tolist(),
        "evaluated_layers": layer_indices,
        "evaluated_heads": head_indices,
        "top_heads": top[:200],
        "bottom_heads": bottom,
        "checkpoint_path": str(ckpt_file) if ckpt_file is not None else "",
        "resume_used": bool(used_checkpoint),
        "next_group_idx": int(len(groups)),
    }


def build_head_ranking(cma_results: dict[str, dict[str, Any]], top_k: int = 50) -> dict[str, Any]:
    ranking = {}
    for cond, res in cma_results.items():
        ranking[cond] = res.get("top_heads", [])[:top_k]

    agg: dict[tuple[int, int], float] = {}
    for res in cma_results.values():
        for item in res.get("top_heads", []):
            key = (int(item["layer"]), int(item["head"]))
            agg[key] = max(agg.get(key, -1e12), float(item["score"]))
    merged = [{"layer": k[0], "head": k[1], "score": v} for k, v in agg.items()]
    merged.sort(key=lambda x: x["score"], reverse=True)

    ranking["max_across_conditions"] = merged[:top_k]
    return ranking
