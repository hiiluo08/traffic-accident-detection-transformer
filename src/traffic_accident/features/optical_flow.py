"""Vehicle-mask-restricted local optical flow."""

from __future__ import annotations

import cv2
import numpy as np


def compute_local_optical_flow_fast(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    bboxes: list[tuple[int, int, int, int]],
    img_h: int,
    img_w: int,
    img_size: int = 224,
) -> tuple[np.ndarray, dict[str, float]]:
    prev_224 = cv2.resize(prev_frame, (img_size, img_size))
    curr_224 = cv2.resize(curr_frame, (img_size, img_size))

    prev_gray = cv2.cvtColor(prev_224, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_224, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)

    mask = np.zeros((img_size, img_size), dtype=np.uint8)
    flow_magnitudes: dict[str, float] = {}

    for idx, (x1, y1, x2, y2) in enumerate(bboxes):
        sx1 = int((x1 / img_w) * img_size)
        sx2 = int((x2 / img_w) * img_size)
        sy1 = int((y1 / img_h) * img_size)
        sy2 = int((y2 / img_h) * img_size)

        sx1, sx2 = max(0, min(sx1, sx2)), max(sx1, min(sx2, img_size))
        sy1, sy2 = max(0, min(sy1, sy2)), max(sy1, min(sy2, img_size))

        if sx2 - sx1 < 2 or sy2 - sy1 < 2:
            continue

        mask[sy1:sy2, sx1:sx2] = 255
        mag = np.sqrt(flow[sy1:sy2, sx1:sx2, 0] ** 2 + flow[sy1:sy2, sx1:sx2, 1] ** 2)
        flow_magnitudes[str(idx)] = float(np.mean(mag)) if mag.size > 0 else 0.0

    masked_flow = cv2.bitwise_and(flow, flow, mask=mask)
    magnitude, angle = cv2.cartToPolar(masked_flow[..., 0], masked_flow[..., 1])

    hsv = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), flow_magnitudes
