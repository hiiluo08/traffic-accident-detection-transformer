"""Lazy DINOv2 and YOLOv5 feature extractor helpers."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

from traffic_accident.constants import DINO_BATCH_SIZE, IMG_SIZE, VEHICLE_CLASS_IDS, YOLO_CONF_THRESH

DINO_TRANSFORM = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])


def dino_transform(image_rgb_or_bgr: np.ndarray) -> torch.Tensor:
    return DINO_TRANSFORM(image_rgb_or_bgr)


def load_feature_extractors(device: torch.device) -> tuple[Any, Any]:
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    dinov2 = dinov2.to(device).eval()
    if device.type == "cuda":
        dinov2 = dinov2.half()
    return dinov2, dinov2


def load_yolo_model(device: torch.device, conf_thresh: float = YOLO_CONF_THRESH) -> Any:
    yolo = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    yolo.conf = conf_thresh
    yolo.classes = VEHICLE_CLASS_IDS
    yolo.to(device)
    return yolo


def detect_vehicle_bboxes(
    frames: list[np.ndarray],
    yolo_model: Any,
    batch_size: int = 16,
) -> list[list[tuple[int, int, int, int]]]:
    all_bboxes = []
    prev_bboxes = []

    for i in range(0, len(frames), batch_size):
        batch_frames = frames[i:i + batch_size]
        batch_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in batch_frames]
        results = yolo_model(batch_rgb, size=640)

        for det in results.xyxy:
            detections = det.cpu().numpy()
            if len(detections) > 0:
                bboxes = [(int(d[0]), int(d[1]), int(d[2]), int(d[3])) for d in detections]
                prev_bboxes = bboxes
            else:
                bboxes = prev_bboxes if prev_bboxes else []
            all_bboxes.append(bboxes)

    return all_bboxes


@torch.no_grad()
def extract_dinov2_features(
    tensors: list[torch.Tensor],
    dinov2_model: Any,
    device: torch.device,
    batch_size: int = DINO_BATCH_SIZE,
) -> np.ndarray:
    features = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i:i + batch_size]).to(device)
        if device.type == "cuda":
            batch = batch.half()
        batch_features = dinov2_model(batch)
        features.append(batch_features.float().cpu().numpy())
    if not features:
        return np.empty((0, 768), dtype=np.float32)
    return np.concatenate(features, axis=0).astype(np.float32)
