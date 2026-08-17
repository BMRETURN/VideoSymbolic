#!/usr/bin/env python3
"""Evaluation helpers for controlled and real video tasks."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def normalize_text(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def parse_answer_by_space(
    pred_text: str,
    answer_space: list[str],
    require_completed_thinking: bool = False,
) -> str:
    answer_text = pred_text
    if require_completed_thinking:
        if "</think>" not in pred_text:
            return ""
        answer_text = pred_text.rsplit("</think>", 1)[-1]

    pred = normalize_text(answer_text)
    # First pass: exact token boundary.
    for c in answer_space:
        c_norm = c.strip().lower()
        if re.search(rf"\b{re.escape(c_norm)}\b", pred):
            return c
    # Second pass: weak substring fallback.
    for c in answer_space:
        c_norm = c.strip().lower()
        if c_norm in pred:
            return c
    return ""


def evaluate_controlled_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    by_task = defaultdict(lambda: {"correct": 0, "total": 0})
    by_scenario = defaultdict(lambda: {"correct": 0, "total": 0})
    by_camera = defaultdict(lambda: {"correct": 0, "total": 0})
    by_occlusion = defaultdict(lambda: {"correct": 0, "total": 0})
    by_input_condition = defaultdict(lambda: {"correct": 0, "total": 0})

    for row in rows:
        expected = str(row.get("expected_answer", "")).strip()
        parsed = str(row.get("parsed_answer", "")).strip()
        if not expected:
            continue
        total += 1
        ok = expected.lower() == parsed.lower()
        correct += int(ok)

        t = row.get("task_type", "unknown")
        s = row.get("scenario_type", "unknown")
        c = row.get("camera_motion", "unknown")
        o = "occlusion" if bool(row.get("occlusion", False)) else "no_occlusion"
        i = row.get("input_condition", "clean")

        by_task[t]["total"] += 1
        by_scenario[s]["total"] += 1
        by_camera[c]["total"] += 1
        by_occlusion[o]["total"] += 1
        by_input_condition[i]["total"] += 1
        if ok:
            by_task[t]["correct"] += 1
            by_scenario[s]["correct"] += 1
            by_camera[c]["correct"] += 1
            by_occlusion[o]["correct"] += 1
            by_input_condition[i]["correct"] += 1

    def to_acc_map(dct: dict[str, dict[str, int]]) -> dict[str, Any]:
        out = {}
        for k, v in dct.items():
            out[k] = {
                "accuracy": (v["correct"] / v["total"]) if v["total"] > 0 else 0.0,
                "correct": v["correct"],
                "total": v["total"],
            }
        return out

    return {
        "accuracy": (correct / total) if total > 0 else 0.0,
        "correct": correct,
        "total": total,
        "by_task_type": to_acc_map(by_task),
        "by_scenario_type": to_acc_map(by_scenario),
        "by_camera_motion": to_acc_map(by_camera),
        "by_occlusion": to_acc_map(by_occlusion),
        "by_input_condition": to_acc_map(by_input_condition),
    }


def evaluate_real_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    by_split = defaultdict(lambda: {"correct": 0, "total": 0})
    by_type = defaultdict(lambda: {"correct": 0, "total": 0})
    metadata_fields = ["question_type", "dimension", "track_type", "distractor_type", "template_type"]
    by_metadata = {
        field: defaultdict(lambda: {"correct": 0, "total": 0}) for field in metadata_fields
    }

    for row in rows:
        expected = str(row.get("expected_answer", "")).strip().lower()
        parsed = str(row.get("parsed_answer", "")).strip().lower()
        if not expected:
            continue
        total += 1
        ok = expected == parsed
        correct += int(ok)

        split = row.get("split", "unknown")
        by_split[split]["total"] += 1
        if ok:
            by_split[split]["correct"] += 1

        for t in row.get("type_ids", []):
            key = str(t)
            by_type[key]["total"] += 1
            if ok:
                by_type[key]["correct"] += 1

        for field in metadata_fields:
            key = str(row.get(field, "unknown"))
            by_metadata[field][key]["total"] += 1
            if ok:
                by_metadata[field][key]["correct"] += 1

    def to_acc_map(dct: dict[str, dict[str, int]]) -> dict[str, Any]:
        out = {}
        for k, v in dct.items():
            out[k] = {
                "accuracy": (v["correct"] / v["total"]) if v["total"] > 0 else 0.0,
                "correct": v["correct"],
                "total": v["total"],
            }
        return out

    result = {
        "accuracy": (correct / total) if total > 0 else 0.0,
        "correct": correct,
        "total": total,
        "by_split": to_acc_map(by_split),
        "by_type_id": to_acc_map(by_type),
    }
    result.update({f"by_{field}": to_acc_map(values) for field, values in by_metadata.items()})
    return result
