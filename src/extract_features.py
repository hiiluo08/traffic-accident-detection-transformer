"""
src/extract_features.py
Trích xuất RGB + Optical Flow features từ video thô → lưu .npy
Chạy một lần trước khi training.

Usage:
    python src/extract_features.py
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torchvision import transforms, models
from tqdm import tqdm

from config import (
    VIDEO_ACCIDENT_DIR, VIDEO_NORMAL_DIR,
    FEATURE_ACC_DIR, FEATURE_NOR_DIR,
    FRAME_SAMPLE_STEP,
)


# ── Device ────────────────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    cudnn.benchmark = True
print(f"Device: {device}")

# ── Pre-trained ResNet50 (dùng làm feature extractor) ────────────────────────
def build_extractor() -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()   # Bỏ lớp FC cuối → output 2048-d
    return model.to(device).eval()

# ── Image transform ───────────────────────────────────────────────────────────
frame_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def compute_dense_optical_flow(prev_frame: np.ndarray,
                                next_frame: np.ndarray) -> np.ndarray:
    """
    Tính Dense Optical Flow (Farneback) giữa 2 frame liên tiếp.
    Trả về ảnh màu HSV → BGR (3 kênh, đồng định dạng với RGB frame).
    """
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])

    hsv = np.zeros((*prev_gray.shape, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def extract_and_save_features(video_path: str, save_path: str,
                               rgb_extractor: nn.Module,
                               flow_extractor: nn.Module) -> None:
    """
    Pipeline trích xuất đặc trưng theo paper:
      1. Lấy mỗi frame thứ FRAME_SAMPLE_STEP
      2. Trích RGB features bằng ResNet50 → (T, 2048)
      3. Tính Dense Optical Flow → trích flow features → (T, 2048)
      4. Concatenate → (T, 4096) → lưu .npy
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = list(range(0, total_frames, FRAME_SAMPLE_STEP))

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 2:
        print(f"  ⚠️  Video quá ngắn, bỏ qua: {video_path}")
        return

    # ── RGB features ──────────────────────────────────────────────────────────
    rgb_tensors = [
        frame_transform(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        for f in frames
    ]
    rgb_batch = torch.stack(rgb_tensors).to(device)   # (T, 3, 224, 224)
    with torch.no_grad():
        rgb_features = rgb_extractor(rgb_batch)        # (T, 2048)

    # ── Optical Flow features ──────────────────────────────────────────────────
    flow_tensors = []
    for i in range(len(frames) - 1):
        flow_rgb = compute_dense_optical_flow(frames[i], frames[i + 1])
        flow_tensors.append(frame_transform(flow_rgb))
    flow_tensors.append(flow_tensors[-1])              # Pad frame cuối

    flow_batch = torch.stack(flow_tensors).to(device)  # (T, 3, 224, 224)
    with torch.no_grad():
        flow_features = flow_extractor(flow_batch)     # (T, 2048)

    # ── Concatenate & Save ────────────────────────────────────────────────────
    combined = torch.cat([rgb_features, flow_features], dim=1)  # (T, 4096)
    np.save(save_path, combined.cpu().numpy())


def run_extraction() -> None:
    """Chạy trích xuất cho toàn bộ dataset."""
    rgb_extractor  = build_extractor()
    flow_extractor = build_extractor()   # Dùng riêng theo paper

    os.makedirs(FEATURE_ACC_DIR, exist_ok=True)
    os.makedirs(FEATURE_NOR_DIR, exist_ok=True)

    pairs = [
        (VIDEO_ACCIDENT_DIR, FEATURE_ACC_DIR, "accident"),
        (VIDEO_NORMAL_DIR,   FEATURE_NOR_DIR, "normal"),
    ]

    for vid_dir, feat_dir, class_name in pairs:
        video_files = os.listdir(vid_dir)
        for video_name in tqdm(video_files, desc=f"Extracting [{class_name}]"):
            video_path = os.path.join(vid_dir, video_name)
            save_path  = os.path.join(feat_dir,
                                      video_name.replace(".mp4", ".npy"))
            if not os.path.exists(save_path):
                extract_and_save_features(
                    video_path, save_path,
                    rgb_extractor, flow_extractor,
                )


if __name__ == "__main__":
    run_extraction()
