#!/usr/bin/env python3
"""NarrativeTrack loader for temporal entity-consistency evaluation."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


ORDERING_ANSWER_SPACE = ["a,b,c", "a,c,b", "b,a,c", "b,c,a", "c,a,b", "c,b,a"]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prompt(question: str, question_type: str) -> tuple[str, list[str]]:
    if question_type == "binary":
        suffix = "Answer only Yes or No."
        answer_space = ["Yes", "No"]
    elif question_type == "mc":
        suffix = "Answer only a, b, c, or d."
        answer_space = ["a", "b", "c", "d"]
    elif question_type == "ordering":
        suffix = "Answer only the three letters in chronological order, separated by commas."
        answer_space = ORDERING_ANSWER_SPACE
    else:
        raise ValueError(f"Unsupported NarrativeTrack question_type: {question_type}")
    return f"{question.strip()}\n{suffix}", answer_space


def _stratified_sample(rows: list[dict[str, Any]], max_samples: int, seed: int) -> list[dict[str, Any]]:
    if max_samples < 0 or max_samples >= len(rows):
        return rows

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[(row["question_type"], row["dimension"])].append(row)
    for values in strata.values():
        rng.shuffle(values)

    selected: list[dict[str, Any]] = []
    keys = sorted(strata)
    while len(selected) < max_samples:
        progressed = False
        for key in keys:
            if strata[key] and len(selected) < max_samples:
                selected.append(strata[key].pop())
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def build_narrativetrack_manifest(
    output_dir: Path,
    data_root: Path,
    seed: int = 42,
    max_samples: int = -1,
    question_types: list[str] | None = None,
) -> dict[str, Any]:
    metadata_path = data_root / "narrativetrack_qa.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"NarrativeTrack metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as handle:
        source_rows = json.load(handle)

    allowed_types = set(question_types or ["binary", "mc", "ordering"])
    manifest: list[dict[str, Any]] = []
    missing_videos: list[str] = []
    for item in source_rows:
        question_type = str(item.get("question_type", "")).strip()
        if question_type not in allowed_types:
            continue
        relative_video_path = str(item.get("video_path", "")).strip()
        video_path = data_root / relative_video_path
        if not video_path.is_file():
            missing_videos.append(relative_video_path)
            continue
        prompt, answer_space = _prompt(str(item.get("question", "")), question_type)
        manifest.append(
            {
                "sample_id": f"narrativetrack_{item['id']}",
                "source": "NarrativeTrack",
                "split": question_type,
                "qa_id": item["id"],
                "video_path": str(video_path.resolve()),
                "relative_video_path": relative_video_path,
                "prompt": prompt,
                "question": item["question"],
                "expected_answer": str(item["answer"]).strip(),
                "answer_space": answer_space,
                "answer_format": question_type,
                "question_type": question_type,
                "dimension": item.get("dimension", "unknown"),
                "track_type": item.get("track_type", "unknown"),
                "distractor_type": item.get("distractor_type", "unknown"),
                "template_type": item.get("template_type", "unknown"),
                "entity_id": item.get("entity_id", ""),
                "type_ids": [],
            }
        )

    sampled = _stratified_sample(manifest, int(max_samples), seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "real_manifest.jsonl"
    _write_jsonl(manifest_path, sampled)

    summary = {
        "source": "NarrativeTrack",
        "num_source_rows": len(source_rows),
        "num_available_rows": len(manifest),
        "num_samples": len(sampled),
        "num_missing_videos": len(set(missing_videos)),
        "manifest_path": str(manifest_path.resolve()),
        "question_types": sorted(allowed_types),
        "sampling": "deterministic_round_robin_by_question_type_and_dimension",
        "seed": seed,
    }
    with (output_dir / "real_manifest_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary
