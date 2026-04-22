"""
02_optical_flow_demo.py
Tạo GIF so sánh: RGB Frame (trái) vs Dense Optical Flow HSV (phải)
Xử lý cả video accident và normal, ghép thành 1 GIF dài.
Output: visualize/assets/optical_flow.gif
"""

import cv2
import imageio
import numpy as np
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEOS_DIR     = os.path.join(BASE_DIR, "videos")
OUTPUT_PATH    = os.path.join(BASE_DIR, "visualize", "assets", "optical_flow.gif")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
FRAME_W   = 320   # Width của mỗi panel (trái / phải)
FRAME_H   = 240
FPS       = 6    # Giảm để GIF chậm hơn (5=rất chậm, 8=vừa, 12=nhanh)
MAX_FRAMES = 60   # Giới hạn số frame mỗi video (tránh GIF quá nặng)
SKIP       = 2    # Lấy 1 frame mỗi SKIP frame để giảm size

# ── Màu sắc cho label ─────────────────────────────────────────────────────────
LABEL_COLORS = {
    "ACCIDENT": (60,  20,  220),   # Đỏ đậm
    "NORMAL":   (34, 177,  76),    # Xanh lá
}

# ── Font ──────────────────────────────────────────────────────────────────────
FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SCALE = 0.55
THICKNESS  = 1


def compute_dense_optical_flow(prev_frame: np.ndarray, next_frame: np.ndarray) -> np.ndarray:
    """Tính Dense Optical Flow (Farneback) → trả về ảnh HSV màu hóa (BGR)."""
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    next_gray = cv2.cvtColor(next_frame, cv2.COLOR_BGR2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, next_gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0
    )
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*prev_gray.shape, 3), dtype=np.uint8)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_label_bar(frame: np.ndarray, label: str, frame_idx: int, total: int) -> np.ndarray:
    """Vẽ thanh thông tin phía trên frame."""
    bar_h   = 36
    full_w  = frame.shape[1]
    bar     = np.zeros((bar_h, full_w, 3), dtype=np.uint8)
    color   = LABEL_COLORS.get(label, (200, 200, 200))

    # Background gradient nhẹ
    bar[:] = (20, 20, 20)
    cv2.rectangle(bar, (0, 0), (full_w, bar_h), color, 2)

    # Class label
    cv2.putText(bar, f"[ {label} ]", (8, 24), FONT, FONT_SCALE + 0.1, color, THICKNESS + 1)

    # Frame counter
    txt_frame = f"Frame {frame_idx+1}/{total}"
    tw, _ = cv2.getTextSize(txt_frame, FONT, FONT_SCALE, THICKNESS)[0], None
    cv2.putText(bar, txt_frame, (full_w - 130, 24), FONT, FONT_SCALE, (180, 180, 180), THICKNESS)

    return np.vstack([bar, frame])


def draw_column_headers(panel_w: int, divider_w: int = 2) -> np.ndarray:
    """Vẽ header 'RGB Frame | Optical Flow' phía trên cặp panel."""
    total_w = panel_w * 2 + divider_w
    h_bar = np.zeros((28, total_w, 3), dtype=np.uint8)
    h_bar[:] = (35, 35, 35)
    cv2.putText(h_bar, "RGB Frame",    (panel_w // 2 - 55,  20), FONT, 0.55, (230, 230, 230), 1)
    cv2.putText(h_bar, "Optical Flow", (panel_w + divider_w + panel_w // 2 - 65, 20), FONT, 0.55, (230, 230, 230), 1)
    # Đường phân cách dọc căn giữa
    mid = panel_w + divider_w // 2
    cv2.line(h_bar, (mid, 0), (mid, 28), (80, 80, 80), 1)
    return h_bar


def process_video(video_path: str, label: str, max_frames: int = MAX_FRAMES) -> list:
    """Đọc video, tính optical flow, ghép side-by-side, trả về list frame RGB."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"  [{label}] {os.path.basename(video_path)}: {total} frames")

    frames_raw = []
    idx = 0
    ret, prev = cap.read()
    if not ret:
        return []

    frames_raw.append(prev)
    while len(frames_raw) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        idx += 1
        if idx % SKIP == 0:
            frames_raw.append(frame)
    cap.release()

    header = draw_column_headers(FRAME_W, divider_w=2)
    gif_frames = []
    for i in range(1, len(frames_raw)):
        curr = frames_raw[i]
        prev_f = frames_raw[i - 1]

        flow_bgr   = compute_dense_optical_flow(prev_f, curr)
        panel_rgb  = cv2.resize(curr,     (FRAME_W, FRAME_H))
        panel_flow = cv2.resize(flow_bgr, (FRAME_W, FRAME_H))

        # Đường kẻ dọc giữa
        divider = np.full((FRAME_H, 2, 3), 60, dtype=np.uint8)
        combined = np.hstack([panel_rgb, divider, panel_flow])

        # Ghép header cột + thanh label + nội dung
        full = np.vstack([header, combined])
        full = draw_label_bar(full, label, i - 1, len(frames_raw) - 1)

        gif_frames.append(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))

    return gif_frames


def add_divider_slide(width: int, height: int, label: str, n_frames: int = 8) -> list:
    """Thêm slide chuyển cảnh giữa 2 video."""
    color = LABEL_COLORS.get(label, (200, 200, 200))
    slide = np.zeros((height, width, 3), dtype=np.uint8)
    slide[:] = (18, 18, 18)

    text = f"Next: {label}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
    cx = (width - tw) // 2
    cy = (height + th) // 2
    cv2.putText(slide, text, (cx, cy), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
    cv2.rectangle(slide, (cx - 10, cy - th - 10), (cx + tw + 10, cy + 10), color, 2)

    return [cv2.cvtColor(slide, cv2.COLOR_BGR2RGB)] * n_frames


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("🎬 Đang tạo Optical Flow GIF...")

    # Auto-scan: lấy tất cả .mp4 trong mỗi class folder, sort để ổn định
    video_pairs = []  # list of (path, label)
    for label in ["ACCIDENT", "NORMAL"]:
        folder = os.path.join(VIDEOS_DIR, label.lower())
        mp4s   = sorted(f for f in os.listdir(folder) if f.lower().endswith(".mp4"))
        for fname in mp4s:
            video_pairs.append((os.path.join(folder, fname), label))

    print(f"  Tìm thấy {len(video_pairs)} video: "
          + ", ".join(f"{lb}/{os.path.basename(p)}" for p, lb in video_pairs))

    all_frames = []
    for vid_path, label in video_pairs:
        print(f"\n📹 Xử lý video [{label}]: {os.path.basename(vid_path)}")
        trans = add_divider_slide(FRAME_W * 2 + 2, FRAME_H + 64, label)
        all_frames.extend(trans)
        frames = process_video(vid_path, label)
        all_frames.extend(frames)

    print(f"\n💾 Đang lưu GIF ({len(all_frames)} frames) → {OUTPUT_PATH}")
    imageio.mimsave(
        OUTPUT_PATH,
        all_frames,
        fps=FPS,
        loop=0,
    )
    print(f"✅ Xong! File: {OUTPUT_PATH}")
    print(f"   Kích thước: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")
