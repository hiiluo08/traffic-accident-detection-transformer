"""Per-video feature extraction pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from traffic_accident.constants import FEATURE_DIM_TOTAL, IMG_SIZE
from traffic_accident.features.extractors import detect_vehicle_bboxes, dino_transform, extract_dinov2_features
from traffic_accident.features.optical_flow import compute_local_optical_flow_fast
from traffic_accident.features.physical import compute_physical_dynamics_features
from traffic_accident.features.video import sample_video_frames


def extract_video_features(
    video_path: Path | str,
    yolo_model: Any,
    dinov2_model: Any,
    device: torch.device,
    frame_sample_rate: int = 5,
    yolo_batch_size: int = 16,
    dino_batch_size: int = 32,
) -> tuple[
    np.ndarray | None,
    list[list[tuple[int, int, int, int]]] | None,
    list[dict[str, float]] | None,
    int | None,
    int | None,
    np.ndarray | None,
]:
    frames, img_w, img_h = sample_video_frames(video_path, frame_sample_rate=frame_sample_rate)
    if len(frames) < 2:
        return None, None, None, None, None, None

    num_frames = len(frames)
    all_bboxes = detect_vehicle_bboxes(frames, yolo_model, batch_size=yolo_batch_size)

    rgb_tensors = []
    flow_tensors = []
    all_flow_mags = []

    for i in range(num_frames):
        rgb_img = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        rgb_tensors.append(dino_transform(rgb_img))

        if i > 0:
            flow_rgb, flow_mags = compute_local_optical_flow_fast(frames[i - 1], frames[i], all_bboxes[i], img_h, img_w, IMG_SIZE)
        else:
            flow_rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            flow_mags = {}

        flow_tensors.append(dino_transform(flow_rgb))
        all_flow_mags.append(flow_mags)

    rgb_features = extract_dinov2_features(rgb_tensors, dinov2_model, device, batch_size=dino_batch_size)
    flow_features = extract_dinov2_features(flow_tensors, dinov2_model, device, batch_size=dino_batch_size)
    physical_features = compute_physical_dynamics_features(all_bboxes, num_frames)

    features = np.concatenate([rgb_features, flow_features, physical_features], axis=1).astype(np.float32)

    if features.shape[1] != FEATURE_DIM_TOTAL:
        raise ValueError(f"Feature dim sai: nhận {features.shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")

    return features, all_bboxes, all_flow_mags, img_w, img_h, physical_features
