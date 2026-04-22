"""
04_inference_demo.py
Tạo GIF inference demo: chạy model trên video mẫu, overlay nhãn + confidence.

Chế độ:
  - DEMO_MODE = True  → Không cần model, dùng confidence mô phỏng (đủ để làm GIF)
  - DEMO_MODE = False → Load model thật, cần checkpoint .pth

Output: visualize/assets/inference_demo.gif
"""

import os
import math
import cv2
import imageio
import numpy as np

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "visualize", "assets", "inference_demo.gif")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# ▼▼▼  CẤU HÌNH  ▼▼▼
# ══════════════════════════════════════════════════════════════════════════════
DEMO_MODE   = True    # True → không cần model; False → load model thật
CKPT_PATH   = ""      # Đường dẫn checkpoint nếu DEMO_MODE = False

VIDEO_PAIRS = [
    # (đường dẫn video,                                                    nhãn thật,   GT confidence mô phỏng)
    (os.path.join(BASE_DIR, "videos", "accident", "000001.mp4"), "ACCIDENT", 0.94),
    (os.path.join(BASE_DIR, "videos", "normal",   "000047.mp4"), "NORMAL",   0.89),
]

FRAME_W     = 640
FRAME_H     = 360
FPS_OUT     = 12          # FPS của GIF output
FRAME_SKIP  = 3           # Lấy 1 frame mỗi FRAME_SKIP frame (giảm dung lượng)
MAX_FRAMES  = 60          # Tối đa frame mỗi video
# ══════════════════════════════════════════════════════════════════════════════

# ── Màu sắc ───────────────────────────────────────────────────────────────────
COLOR_ACC   = (60,  20,  220)   # BGR đỏ
COLOR_NOR   = (34, 177,  76)    # BGR xanh lá
BG_DARK     = (15,  15,  15)
WHITE       = (230, 230, 230)
GRAY        = (140, 140, 140)


def sigmoid_confidence(frame_idx: int, total: int, base_conf: float, label: str) -> float:
    """Mô phỏng confidence tăng dần rồi ổn định (demo mode)."""
    t = frame_idx / max(total - 1, 1)
    warmup = 1 / (1 + math.exp(-10 * (t - 0.2)))
    noise  = np.random.normal(0, 0.012)
    return float(np.clip(base_conf * warmup + noise, 0.50, 0.999))


def draw_hud(frame: np.ndarray, label: str, conf: float,
             frame_idx: int, total_frames: int) -> np.ndarray:
    """Vẽ HUD overlay lên frame: label box + confidence bar + progress."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    color   = COLOR_ACC if label == "ACCIDENT" else COLOR_NOR

    # ── Panel trên (label + confidence) ──────────────────────────────────────
    panel_h = 70
    cv2.rectangle(overlay, (0, 0), (w, panel_h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    frame[:panel_h] = overlay[:panel_h]   # apply blended

    # Kẻ viền dưới panel
    cv2.line(frame, (0, panel_h), (w, panel_h), color, 2)

    # Icon + Label text
    icon = "⚠" if label == "ACCIDENT" else "✓"
    label_disp = f"  {label}"
    (lw, lh), _ = cv2.getTextSize(label_disp, cv2.FONT_HERSHEY_DUPLEX, 0.95, 2)
    cv2.putText(frame, label_disp, (14, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.95, color, 2, cv2.LINE_AA)

    # Confidence text
    conf_txt = f"{conf:.1%}"
    cv2.putText(frame, conf_txt, (w - 100, 42),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, WHITE, 1, cv2.LINE_AA)

    # Confidence bar
    bar_x, bar_y = 14, 55
    bar_w, bar_h = w - 28, 8
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50,50,50), -1)
    fill_w = int(bar_w * conf)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)

    # ── Progress bar phía dưới ────────────────────────────────────────────────
    prog_h = 4
    prog_y = h - prog_h
    cv2.rectangle(frame, (0, prog_y), (w, h), (30, 30, 30), -1)
    prog_fill = int(w * (frame_idx + 1) / max(total_frames, 1))
    cv2.rectangle(frame, (0, prog_y), (prog_fill, h), color, -1)

    # Frame counter nhỏ (góc phải dưới)
    fc_txt = f"{frame_idx+1}/{total_frames}"
    cv2.putText(frame, fc_txt, (w - 90, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRAY, 1, cv2.LINE_AA)

    return frame


def add_transition_slide(label: str, n_reps: int = 10) -> list:
    """Slide chuyển cảnh giữa 2 video."""
    color = COLOR_ACC if label == "ACCIDENT" else COLOR_NOR
    slide = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    slide[:] = BG_DARK

    txt = f"Demo: {label}"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
    cx = (FRAME_W - tw) // 2
    cy = (FRAME_H + th) // 2
    cv2.putText(slide, txt, (cx, cy), cv2.FONT_HERSHEY_DUPLEX, 1.1, color, 2, cv2.LINE_AA)
    cv2.rectangle(slide, (cx-12, cy-th-12), (cx+tw+12, cy+12), color, 2)

    return [cv2.cvtColor(slide, cv2.COLOR_BGR2RGB)] * n_reps


def process_video_demo(video_path: str, label: str, base_conf: float) -> list:
    """Xử lý video ở chế độ demo (không cần model)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  [{label}] {os.path.basename(video_path)}: {total} frames")

    raw_frames = []
    idx = 0
    while len(raw_frames) < MAX_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % FRAME_SKIP == 0:
            raw_frames.append(cv2.resize(frame, (FRAME_W, FRAME_H)))
        idx += 1
    cap.release()

    np.random.seed(42)
    gif_frames = []
    for i, frame in enumerate(raw_frames):
        conf = sigmoid_confidence(i, len(raw_frames), base_conf, label)
        frame_hud = draw_hud(frame.copy(), label, conf, i, len(raw_frames))
        gif_frames.append(cv2.cvtColor(frame_hud, cv2.COLOR_BGR2RGB))

    return gif_frames


def process_video_real(video_path: str, label_gt: str, model, device) -> list:
    """Xử lý video với model thật."""
    import torch
    from torchvision import transforms, models
    import torch.nn as nn

    frame_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    def compute_dense_optical_flow(prev, next_):
        pg = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
        ng = cv2.cvtColor(next_, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(pg, ng, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv = np.zeros((*pg.shape, 3), dtype=np.uint8)
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 1] = 255
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    cap = cv2.VideoCapture(video_path)
    raw_frames = []
    idx = 0
    ret, prev = cap.read()
    if prev is not None:
        raw_frames.append(prev)
    while len(raw_frames) < MAX_FRAMES * FRAME_SKIP:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
    cap.release()

    sampled = raw_frames[::FRAME_SKIP][:MAX_FRAMES]

    # Trích features
    rgb_ext  = models.resnet50(weights=None); rgb_ext.fc  = nn.Identity(); rgb_ext  = rgb_ext.to(device).eval()
    flow_ext = models.resnet50(weights=None); flow_ext.fc = nn.Identity(); flow_ext = flow_ext.to(device).eval()

    rgb_tensors, flow_tensors = [], []
    for i, f in enumerate(sampled):
        t_rgb = frame_transform(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        rgb_tensors.append(t_rgb)
        if i > 0:
            flo = compute_dense_optical_flow(sampled[i-1], f)
            flow_tensors.append(frame_transform(flo))
    flow_tensors.append(flow_tensors[-1])

    import torch
    with torch.no_grad():
        rgb_feat  = rgb_ext(torch.stack(rgb_tensors).to(device))
        flow_feat = flow_ext(torch.stack(flow_tensors).to(device))
        combined  = torch.cat([rgb_feat, flow_feat], dim=1).unsqueeze(0)
        logits    = model(combined)
        probs     = torch.softmax(logits, dim=1)[0]
        pred      = probs.argmax().item()
        conf      = probs[pred].item()

    label_pred = "ACCIDENT" if pred == 1 else "NORMAL"
    print(f"  [{label_gt}] Predict: {label_pred} ({conf:.1%})")

    gif_frames = []
    for i, frame in enumerate(sampled):
        frame_rs  = cv2.resize(frame, (FRAME_W, FRAME_H))
        frame_hud = draw_hud(frame_rs.copy(), label_pred, conf, i, len(sampled))
        gif_frames.append(cv2.cvtColor(frame_hud, cv2.COLOR_BGR2RGB))

    return gif_frames


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🎯 Đang tạo Inference Demo GIF...")

    if not DEMO_MODE:
        import torch
        import torch.nn as nn
        import sys
        sys.path.insert(0, BASE_DIR)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"  Device: {device}")

        # Load model — import từ notebook hoặc định nghĩa lại
        # from DADN_TAD import AccidentDetector   # nếu export thành .py
        # model = AccidentDetector().to(device)
        # ckpt  = torch.load(CKPT_PATH, map_location=device)
        # model.load_state_dict(ckpt["model"])
        # model.eval()
        raise NotImplementedError("Cần uncomment phần load model ở trên khi DEMO_MODE=False")

    all_frames = []
    for (vid_path, label, base_conf) in VIDEO_PAIRS:
        print(f"\n📹 Xử lý: {label}")
        trans = add_transition_slide(label, n_reps=8)
        all_frames.extend(trans)

        if DEMO_MODE:
            frames = process_video_demo(vid_path, label, base_conf)
        else:
            frames = process_video_real(vid_path, label, model, device)

        all_frames.extend(frames)

    print(f"\n💾 Đang lưu GIF ({len(all_frames)} frames) → {OUTPUT_PATH}")
    imageio.mimsave(
        OUTPUT_PATH,
        all_frames,
        fps=FPS_OUT,
        loop=0,
    )
    print(f"✅ Xong! File: {OUTPUT_PATH}")
    print(f"   Kích thước: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")
