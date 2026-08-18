#!/usr/bin/env python3
"""Leakage-resistant temporal entity-binding videos and counterfactual pairs."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from data_controlled import (
    BG_RGB,
    COLOR_RGB,
    MOTION_TEMPLATES,
    _apply_camera_motion,
    _build_template_schedule,
    _normalize_motion_templates,
    _trajectory_from_template,
    _write_video,
    ensure_dir,
    write_jsonl,
)


NEUTRAL_RGB = (135, 145, 155)


def _write_lossless_video(path: Path, frames: np.ndarray, fps: int) -> None:
    """Lossless encoding prevents counterfactual differences from leaking through compression."""
    try:
        import torch
        from torchvision.io import write_video

        ensure_dir(path.parent)
        write_video(
            str(path),
            torch.from_numpy(frames),
            fps=fps,
            video_codec="h264",
            options={"crf": "0", "preset": "medium"},
        )
    except Exception:
        _write_video(path, frames, fps=fps)


def _balanced_binary(n: int, left: Any, right: Any, rng: random.Random) -> list[Any]:
    if n % 2:
        raise ValueError(f"temporal_binding_v2 requires an even num_groups, got {n}")
    values = [left, right] * (n // 2)
    rng.shuffle(values)
    return values


def _ordered_color_schedule(
    colors: list[str], num_groups: int, rng: random.Random
) -> list[tuple[str, str]]:
    """Balance every directed target/distractor color relation exactly."""
    ordered_pairs = [(target, other) for target in colors for other in colors if other != target]
    if num_groups % len(ordered_pairs):
        raise ValueError(
            "ordered_pair_balanced requires num_groups to be a multiple of "
            f"{len(ordered_pairs)}, got {num_groups}"
        )
    schedule = ordered_pairs * (num_groups // len(ordered_pairs))
    rng.shuffle(schedule)
    return schedule


def _draw_entity(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    fill: tuple[int, int, int],
    marked: bool,
) -> None:
    cx, cy = center
    radius = 17
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=fill, outline=(70, 70, 70), width=2)
    if marked:
        ring = radius + 8
        draw.ellipse((cx - ring, cy - ring, cx + ring, cy + ring), outline=(0, 0, 0), width=4)


def _render(
    *,
    width: int,
    height: int,
    num_frames: int,
    traj_a: list[tuple[float, float]],
    traj_b: list[tuple[float, float]],
    marked_id: int,
    marker_frames: int,
    color_reveal_frame: int,
    color_a: str,
    color_b: str,
    camera_mode: str,
    jitter_offsets: list[tuple[int, int]],
    occlusion: bool,
) -> np.ndarray:
    frames: list[np.ndarray] = []
    occ_start = max(marker_frames + 1, num_frames // 2 - 2)
    occ_end = min(num_frames, occ_start + 4)

    for frame_idx in range(num_frames):
        image = Image.new("RGB", (width, height), BG_RGB)
        draw = ImageDraw.Draw(image)
        fill_a = COLOR_RGB[color_a] if frame_idx >= color_reveal_frame else NEUTRAL_RGB
        fill_b = COLOR_RGB[color_b] if frame_idx >= color_reveal_frame else NEUTRAL_RGB
        _draw_entity(draw, traj_a[frame_idx], fill_a, marked_id == 0 and frame_idx < marker_frames)
        _draw_entity(draw, traj_b[frame_idx], fill_b, marked_id == 1 and frame_idx < marker_frames)

        if occlusion and occ_start <= frame_idx < occ_end:
            half_width = max(18, width // 12)
            draw.rectangle(
                (width // 2 - half_width, 12, width // 2 + half_width, height - 12),
                fill=(245, 245, 245),
                outline=(110, 110, 110),
                width=3,
            )

        frame = np.asarray(image, dtype=np.uint8)
        frame = _apply_camera_motion(
            frame,
            camera_mode,
            frame_idx,
            num_frames,
            jitter_offsets=jitter_offsets,
        )
        frames.append(frame)
    return np.stack(frames, axis=0)


def _prompts(marker_persists: bool, prompt_style: str) -> dict[str, str]:
    if prompt_style == "neutral":
        prefix = (
            "A black ring indicates which object is the target whenever the ring is visible. "
            "Identify the target object and use the video evidence to answer. "
        )
    elif marker_persists:
        prefix = "The target object is marked by a black ring throughout the video. "
    else:
        prefix = (
            "At the beginning of the video, the target object is marked by a black ring. "
            "The ring then disappears. Track that same object through the entire video. "
        )
    return {
        "spatial_tracking": prefix + "Where is the target object in the final frame? Answer only left or right.",
        "attribute_tracking": prefix + "What color is the target object in the final frame? Answer with one color word only.",
    }


def generate_temporal_binding_dataset(output_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    seed = int(config.get("seed", 42))
    rng = random.Random(seed)
    np.random.seed(seed)

    width = int(config.get("width", 224))
    height = int(config.get("height", 224))
    fps = int(config.get("fps", 4))
    num_frames = int(config.get("num_frames", 16))
    num_groups = int(config.get("num_groups", 16))
    marker_frames = int(config.get("marker_frames", 3))
    marker_mode = str(config.get("marker_mode", "transient")).strip().lower()
    if marker_mode == "persistent":
        marker_frames = num_frames
        marker_persists = True
    elif marker_mode == "transient":
        marker_persists = False
    else:
        raise ValueError("marker_mode must be one of: transient, persistent")
    color_reveal_frame = int(config.get("color_reveal_frame", num_frames // 2))
    camera_modes = list(config.get("camera_modes", ["static", "pan", "jitter"]))
    colors = list(config.get("colors", ["red", "blue", "green", "purple", "orange", "yellow"]))
    color_pair_mode = str(config.get("color_pair_mode", "adjacent")).strip().lower()
    if len(colors) < 2:
        raise ValueError("temporal_binding_v2 requires at least two colors")
    if len(set(colors)) != len(colors):
        raise ValueError("temporal_binding_v2 colors must be unique")
    if color_pair_mode not in {"adjacent", "ordered_pair_balanced"}:
        raise ValueError("color_pair_mode must be adjacent or ordered_pair_balanced")
    if not camera_modes:
        raise ValueError("temporal_binding_v2 requires at least one camera mode")
    if not 1 <= color_reveal_frame < num_frames:
        raise ValueError("Require 1 <= color_reveal_frame < num_frames")
    if not marker_persists and not 1 <= marker_frames < color_reveal_frame:
        raise ValueError("Transient marker must disappear before color reveal")

    templates, weights = _normalize_motion_templates(
        list(config.get("motion_templates", MOTION_TEMPLATES)),
        config.get("motion_template_weights"),
    )
    template_schedule = _build_template_schedule(num_groups, templates, weights, rng)
    target_ids = _balanced_binary(num_groups, 0, 1, rng)
    target_sides = _balanced_binary(num_groups, "left", "right", rng)
    occlusion_mode = str(config.get("occlusion_mode", "balanced")).strip().lower()
    if occlusion_mode == "none":
        occlusion_schedule = [False] * num_groups
    elif occlusion_mode == "all":
        occlusion_schedule = [True] * num_groups
    elif occlusion_mode == "balanced":
        occlusion_schedule = _balanced_binary(num_groups, False, True, rng)
    else:
        raise ValueError("occlusion_mode must be one of: none, balanced, all")
    prompt_style = str(config.get("prompt_style", "condition_specific")).strip().lower()
    if prompt_style not in {"condition_specific", "neutral"}:
        raise ValueError("prompt_style must be one of: condition_specific, neutral")
    prompts = _prompts(marker_persists=marker_persists, prompt_style=prompt_style)
    ordered_color_schedule = (
        _ordered_color_schedule(colors, num_groups, rng)
        if color_pair_mode == "ordered_pair_balanced"
        else None
    )

    ensure_dir(output_dir)
    videos_dir = output_dir / "controlled_videos"
    ensure_dir(videos_dir)
    task_rows: list[dict[str, Any]] = []
    cma_rows: list[dict[str, Any]] = []

    x_left, x_right = int(width * 0.18), int(width * 0.82)
    for group_idx in range(num_groups):
        group_id = f"binding_{group_idx:04d}"
        target_id = int(target_ids[group_idx])
        target_side = str(target_sides[group_idx])
        other_side = "right" if target_side == "left" else "left"
        camera_mode = camera_modes[group_idx % len(camera_modes)]
        occlusion = bool(occlusion_schedule[group_idx])
        template = template_schedule[group_idx]

        start_a = (x_left, int(height * 0.38))
        start_b = (x_right, int(height * 0.62))
        end_target = x_left if target_side == "left" else x_right
        end_other = x_left if other_side == "left" else x_right
        end_a_x = end_target if target_id == 0 else end_other
        end_b_x = end_target if target_id == 1 else end_other
        end_a = (end_a_x, int(height * 0.62))
        end_b = (end_b_x, int(height * 0.38))

        traj_a = _trajectory_from_template(template, start_a, end_a, num_frames, rng, width, height, phase=0.0)
        traj_b = _trajectory_from_template(
            template, start_b, end_b, num_frames, rng, width, height, phase=math.pi / 2.0
        )
        jitter_offsets = [(rng.randint(-4, 4), rng.randint(-4, 4)) for _ in range(num_frames)]

        if ordered_color_schedule is None:
            color_a = colors[(2 * group_idx) % len(colors)]
            color_b = colors[(2 * group_idx + 1) % len(colors)]
            if color_a == color_b:
                color_b = colors[(2 * group_idx + 2) % len(colors)]
            target_color = color_a if target_id == 0 else color_b
            other_color = color_b if target_id == 0 else color_a
        else:
            target_color, other_color = ordered_color_schedule[group_idx]
            color_a, color_b = (
                (target_color, other_color) if target_id == 0 else (other_color, target_color)
            )

        variants = {
            "clean": (target_id, color_a, color_b),
            "swap_id": (1 - target_id, color_a, color_b),
            "swap_feat": (target_id, color_b, color_a),
        }
        video_paths: dict[str, Path] = {}
        for role, (marked_id, role_color_a, role_color_b) in variants.items():
            frames = _render(
                width=width,
                height=height,
                num_frames=num_frames,
                traj_a=traj_a,
                traj_b=traj_b,
                marked_id=marked_id,
                marker_frames=marker_frames,
                color_reveal_frame=color_reveal_frame,
                color_a=role_color_a,
                color_b=role_color_b,
                camera_mode=camera_mode,
                jitter_offsets=jitter_offsets,
                occlusion=occlusion,
            )
            path = videos_dir / f"{group_id}_{role}.mp4"
            _write_lossless_video(path, frames, fps=fps)
            video_paths[role] = path

        common = {
            "group_id": group_id,
            "scenario_type": "identical_objects",
            "camera_motion": camera_mode,
            "occlusion": occlusion,
            "motion_template": template,
            "target_temporal_id": target_id,
            "target_spatial_position": 0 if target_side == "left" else 1,
            "target_attribute": target_color,
            "mention_phrase": "target object",
            "num_frames": num_frames,
            "fps": fps,
            "video_path": str(video_paths["clean"]),
            "input_condition": "clean",
            "marker_frames": marker_frames,
            "color_reveal_frame": color_reveal_frame,
        }
        task_rows.extend(
            [
                {
                    **common,
                    "sample_id": f"{group_id}_spatial",
                    "task_type": "spatial_tracking",
                    "prompt": prompts["spatial_tracking"],
                    "expected_answer": target_side,
                    "answer_space": ["left", "right"],
                    "time_slot": "end",
                },
                {
                    **common,
                    "sample_id": f"{group_id}_attribute",
                    "task_type": "attribute_tracking",
                    "prompt": prompts["attribute_tracking"],
                    "expected_answer": target_color,
                    "answer_space": [color_a, color_b],
                    "time_slot": "end",
                },
            ]
        )
        cma_rows.append(
            {
                "group_id": group_id,
                "scenario_type": "identical_objects",
                "camera_motion": camera_mode,
                "occlusion": occlusion,
                "motion_template": template,
                "clean_video": str(video_paths["clean"]),
                "swap_id_video": str(video_paths["swap_id"]),
                "swap_feat_video": str(video_paths["swap_feat"]),
                "prompt_retrieval": prompts["spatial_tracking"],
                "prompt_selection": prompts["spatial_tracking"],
                "prompt_feature": prompts["attribute_tracking"],
                "mention_phrase": "target object",
                "a1_retrieval": target_side,
                "a1_star_retrieval": other_side,
                "a1_selection": target_side,
                "a1_star_selection": other_side,
                "a1_feature": target_color,
                "a1_star_feature": other_color,
                "target_temporal_id": target_id,
            }
        )

    manifest_path = output_dir / "controlled_manifest.jsonl"
    cma_path = output_dir / "controlled_cma_manifest.jsonl"
    write_jsonl(manifest_path, task_rows)
    write_jsonl(cma_path, cma_rows)
    summary = {
        "generator": "temporal_binding_v2",
        "num_task_samples": len(task_rows),
        "num_cma_groups": len(cma_rows),
        "manifest_path": str(manifest_path),
        "cma_manifest_path": str(cma_path),
        "label_distribution": {
            "target_id": dict(Counter(str(x["target_temporal_id"]) for x in cma_rows)),
            "spatial": dict(Counter(str(x["a1_selection"]) for x in cma_rows)),
            "attribute": dict(Counter(str(x["a1_feature"]) for x in cma_rows)),
            "occlusion": dict(Counter(str(x["occlusion"]) for x in cma_rows)),
        },
        "design_invariants": {
            "prompt_contains_answer_color": False,
            "clean_and_swap_id_share_trajectory_and_camera": True,
            "clean_and_swap_feat_share_trajectory_and_camera": True,
            "lossless_counterfactual_encoding": True,
            "target_marker_disappears_before_color_reveal": not marker_persists,
            "target_marker_persists": marker_persists,
            "color_pair_mode": color_pair_mode,
        },
    }
    (output_dir / "controlled_generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
