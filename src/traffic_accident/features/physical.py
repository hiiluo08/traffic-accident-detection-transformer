"""Physical dynamics features: OSD and ARD."""

from __future__ import annotations

import numpy as np


def compute_physical_dynamics_features(all_bboxes, num_frames: int) -> np.ndarray:
    areas = np.zeros(num_frames, dtype=np.float32)
    aspect_ratios = np.zeros(num_frames, dtype=np.float32)

    for frame_idx, frame_bboxes in enumerate(all_bboxes[:num_frames]):
        if not frame_bboxes:
            continue

        boxes = np.asarray(frame_bboxes, dtype=np.float32)
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        h_safe = np.maximum(h, 1e-6)

        frame_areas = np.abs(w * h)
        frame_ars = np.abs(w / h_safe)

        areas[frame_idx] = np.sum(frame_areas)
        aspect_ratios[frame_idx] = np.mean(frame_ars)

    osd = np.zeros(num_frames, dtype=np.float32)
    ard = np.zeros(num_frames, dtype=np.float32)
    osd[1:] = areas[1:] - areas[:-1]
    ard[1:] = aspect_ratios[1:] - aspect_ratios[:-1]

    osd_norm = (osd / (np.max(np.abs(osd)) + 1e-6)).reshape(-1, 1)
    ard_norm = (ard / (np.max(np.abs(ard)) + 1e-6)).reshape(-1, 1)

    return np.concatenate([osd_norm, ard_norm], axis=1).astype(np.float32)
