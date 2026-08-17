#!/usr/bin/env python3
"""Real-video loader for Mybenchmark/video_real."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


TYPE_ID_SEMANTICS = {
    1: "action_interaction",
    2: "scene_context",
    3: "object_existence_attribute",
    4: "spatial_relation",
    5: "fine_grained_property",
    6: "event_occurrence_count",
    7: "temporal_order",
    8: "camera_motion",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_video_path(video_dir: Path, video_id: str) -> str | None:
    for ext in [".mp4", ".avi", ".mov", ".mkv"]:
        p = video_dir / f"{video_id}{ext}"
        if p.exists():
            return str(p)
    return None


def _normalize_type_ids(type_id_value: Any) -> list[int]:
    if isinstance(type_id_value, list):
        out = []
        for x in type_id_value:
            try:
                out.append(int(x))
            except Exception:
                continue
        return out
    try:
        return [int(type_id_value)]
    except Exception:
        return []


def _build_prompt_yn(question: str) -> str:
    return (
        "请根据视频内容回答问题。\n"
        f"问题：{question}\n"
        "只输出 yes 或 no，不要输出其他内容。"
    )


def _build_prompt_mc(question: str, options: list[str]) -> str:
    options_text = "\n".join(options)
    return (
        "请根据视频内容回答多项选择题。\n"
        f"问题：{question}\n"
        f"选项：\n{options_text}\n"
        "只输出 A、B、C 中的一个字母，不要输出其他内容。"
    )


def _load_split_rows(root: Path, split_name: str) -> list[dict[str, Any]]:
    path = root / f"{split_name}.json"
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_real_manifest(
    output_dir: Path,
    data_root: Path,
    seed: int = 42,
    focus_type_ids: list[int] | None = None,
    max_per_split: int = 80,
) -> dict[str, Any]:
    random.seed(seed)
    focus_set = set(focus_type_ids or [4, 7, 8, 1, 6])

    all_video_dir = data_root / "all_video"
    splits = ["s_ynqa", "m_ynqa", "s_mcqa", "m_mcqa"]
    manifest: list[dict[str, Any]] = []

    if max_per_split is not None and int(max_per_split) < 0:
        max_keep = None
    else:
        max_keep = int(max_per_split)

    for split in splits:
        rows = _load_split_rows(data_root, split)
        candidates: list[dict[str, Any]] = []
        for item in rows:
            type_ids = _normalize_type_ids(item.get("type_id"))
            if focus_set and not set(type_ids).intersection(focus_set):
                continue
            video_id = str(item.get("video_id", "")).strip()
            video_path = _resolve_video_path(all_video_dir, video_id)
            if video_path is None:
                continue

            if split.endswith("ynqa"):
                qid_key = "s_ynqa_id" if split.startswith("s_") else "m_ynqa_id"
                qid = item.get(qid_key)
                question = item.get("yn_question", "")
                expected = str(item.get("yn_answer", "")).lower().strip()
                prompt = _build_prompt_yn(question)
                answer_space = ["yes", "no"]
                answer_format = "yesno"
            else:
                qid_key = "s_mcqa_id" if split.startswith("s_") else "m_mcqa_id"
                qid = item.get(qid_key)
                question = item.get("mc_question", "")
                options = item.get("mc_option", [])
                expected = str(item.get("mc_answer", "")).upper().strip()
                prompt = _build_prompt_mc(question, options)
                answer_space = ["A", "B", "C"]
                answer_format = "mcqa"

            candidates.append(
                {
                    "sample_id": f"{split}_{qid}",
                    "split": split,
                    "qa_id": qid,
                    "video_id": video_id,
                    "video_path": video_path,
                    "prompt": prompt,
                    "question": question,
                    "expected_answer": expected,
                    "answer_space": answer_space,
                    "answer_format": answer_format,
                    "type_ids": type_ids,
                    "type_semantics": [TYPE_ID_SEMANTICS.get(t, f"type_{t}") for t in type_ids],
                }
            )
        random.shuffle(candidates)
        if max_keep is None:
            manifest.extend(candidates)
        else:
            manifest.extend(candidates[:max_keep])

    ensure_dir(output_dir)
    path = output_dir / "real_manifest.jsonl"
    write_jsonl(path, manifest)

    summary = {
        "num_samples": len(manifest),
        "manifest_path": str(path),
        "focus_type_ids": sorted(list(focus_set)),
    }
    with (output_dir / "real_manifest_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
