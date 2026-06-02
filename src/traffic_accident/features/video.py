"""Video frame sampling utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def sample_video_frames(video_path: Path | str, frame_sample_rate: int = 5) -> tuple[list[np.ndarray], int | None, int | None]:
    if frame_sample_rate <= 0:
        raise ValueError("frame_sample_rate must be a positive integer")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], None, None

    frames = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_sample_rate == 0:
                h_orig, w_orig = frame.shape[:2]
                if w_orig <= 0:
                    frame_idx += 1
                    continue
                new_w = 640
                new_h = int((h_orig / w_orig) * new_w)
                frames.append(cv2.resize(frame, (new_w, new_h)))

            frame_idx += 1
    finally:
        cap.release()

    if not frames:
        return [], None, None

    img_h, img_w = frames[0].shape[:2]
    return frames, img_w, img_h
