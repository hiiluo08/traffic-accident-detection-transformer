"""
01_pipeline_animation.py
Tạo GIF hoạt ảnh minh họa pipeline đầy đủ:
  Video → Frame Sampling → ResNet50 (RGB+Flow) → Concat → Transformer → Prediction
Output: visualize/assets/pipeline.gif
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.gridspec as gridspec

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "visualize", "assets", "pipeline.gif")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ── Màu sắc theme ─────────────────────────────────────────────────────────────
BG      = "#0d1117"
ACCENT  = "#58a6ff"   # Xanh dương GitHub
GREEN   = "#3fb950"
RED     = "#f85149"
ORANGE  = "#d29922"
PURPLE  = "#bc8cff"
GRAY    = "#8b949e"
WHITE   = "#e6edf3"

BLOCKS = [
    # (id,  label,            sublabel,              x,     color,    icon)
    (0,  "Input Video",       "T frames",            0.04,  ACCENT,   "🎥"),
    (1,  "Frame Sampling",    "every 5th frame",     0.19,  ORANGE,   "🖼"),
    (2,  "RGB Stream",        "ResNet-50 → 2048-d",  0.36,  GREEN,    "🟢"),
    (3,  "Flow Stream",       "ResNet-50 → 2048-d",  0.36,  PURPLE,   "🌊"),
    (4,  "Concatenate",       "[T × 4096]",          0.54,  ORANGE,   "🔗"),
    (5,  "Transformer\nEncoder", "3 layers, 8 heads", 0.70,  ACCENT,   "⚡"),
    (6,  "Prediction",        "ACCIDENT / NORMAL",   0.87,  RED,      "🎯"),
]

# Kết nối giữa các khối (từ, đến)
EDGES = [
    (0, 1),
    (1, 2), (1, 3),
    (2, 4), (3, 4),
    (4, 5),
    (5, 6),
]

# Y position cho từng block
BLOCK_Y = {
    0: 0.50,
    1: 0.50,
    2: 0.72,   # RGB stream — trên
    3: 0.28,   # Flow stream — dưới
    4: 0.50,
    5: 0.50,
    6: 0.50,
}

BOX_W = 0.115
BOX_H = 0.16


def draw_background(ax):
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # Grid mờ
    for x in np.arange(0.1, 1.0, 0.1):
        ax.axvline(x, color="#ffffff08", lw=0.5)
    for y in np.arange(0.1, 1.0, 0.1):
        ax.axhline(y, color="#ffffff08", lw=0.5)


def draw_block(ax, bid, label, sublabel, cx, cy, color, icon, alpha=1.0, glow=False):
    """Vẽ một block trong pipeline."""
    bx = cx - BOX_W / 2
    by = cy - BOX_H / 2

    # Glow effect
    if glow:
        for r in [0.018, 0.012, 0.007]:
            glow_box = FancyBboxPatch(
                (bx - r, by - r), BOX_W + 2*r, BOX_H + 2*r,
                boxstyle="round,pad=0.01",
                facecolor=color, edgecolor="none",
                alpha=0.12 * alpha, zorder=2,
                transform=ax.transAxes
            )
            ax.add_patch(glow_box)

    # Box chính
    box = FancyBboxPatch(
        (bx, by), BOX_W, BOX_H,
        boxstyle="round,pad=0.015",
        facecolor=color + "22",
        edgecolor=color,
        linewidth=2.0 * alpha,
        alpha=alpha,
        zorder=3,
        transform=ax.transAxes
    )
    ax.add_patch(box)

    # Icon
    ax.text(cx, cy + 0.035, icon, fontsize=16,
            ha="center", va="center", alpha=alpha,
            transform=ax.transAxes, zorder=4)

    # Label chính
    ax.text(cx, cy - 0.015, label, fontsize=8.5, fontweight="bold",
            ha="center", va="center", color=WHITE, alpha=alpha,
            transform=ax.transAxes, zorder=4,
            multialignment="center")

    # Sub-label
    ax.text(cx, cy - 0.058, sublabel, fontsize=6.8,
            ha="center", va="center", color=GRAY, alpha=alpha * 0.85,
            transform=ax.transAxes, zorder=4)


def draw_arrow(ax, x0, y0, x1, y1, color, alpha=1.0):
    """Vẽ mũi tên từ (x0,y0) → (x1,y1)."""
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.8,
            alpha=alpha,
            connectionstyle="arc3,rad=0.0",
        ),
        zorder=2
    )


# ── Tính toán điểm kết nối cạnh của box ──────────────────────────────────────
def edge_points(bid_from, bid_to):
    """Trả về (x0,y0) và (x1,y1) tại cạnh của box."""
    cx0, cy0 = BLOCKS[bid_from][3], BLOCK_Y[bid_from]
    cx1, cy1 = BLOCKS[bid_to][3],   BLOCK_Y[bid_to]
    hw = BOX_W / 2
    hh = BOX_H / 2
    # Xuất phát từ cạnh phải hoặc dưới
    if abs(cy0 - cy1) < 0.05:   # Cùng hàng ngang → mũi tên ngang
        return (cx0 + hw, cy0), (cx1 - hw, cy1)
    elif cy0 < cy1:              # Đi lên (flow → concat)
        return (cx0, cy0 + hh), (cx1 - hw, cy1)
    else:                        # Đi xuống (rgb → concat)
        return (cx0, cy0 - hh), (cx1 - hw, cy1)


# ── Tổng số frame animation ────────────────────────────────────────────────────
# Mỗi block hiện ra + giữ 1 chút + mũi tên + pause cuối
FRAMES_PER_BLOCK = 6
HOLD_FRAMES      = 12
TOTAL_FRAMES     = len(BLOCKS) * FRAMES_PER_BLOCK + HOLD_FRAMES


def make_animation():
    fig = plt.figure(figsize=(14, 5), facecolor=BG)
    ax  = fig.add_axes([0, 0.12, 1, 0.82])
    ax.set_facecolor(BG)

    # Title
    title_ax = fig.add_axes([0, 0.88, 1, 0.12])
    title_ax.set_facecolor(BG)
    title_ax.axis("off")
    title_ax.text(
        0.5, 0.55,
        "Traffic Accident Detection — System Pipeline",
        ha="center", va="center", color=WHITE,
        fontsize=13, fontweight="bold",
        transform=title_ax.transAxes
    )
    title_ax.text(
        0.5, 0.05,
        "ResNet-50 Feature Extraction  →  Positional Encoding  →  Transformer Encoder  →  Classification",
        ha="center", va="center", color=GRAY,
        fontsize=8.5, transform=title_ax.transAxes
    )

    def update(frame):
        ax.cla()
        draw_background(ax)

        # Số block đã "xuất hiện" xong
        n_revealed = min(frame // FRAMES_PER_BLOCK, len(BLOCKS))
        # Block đang animate vào (fade-in)
        current_idx = frame // FRAMES_PER_BLOCK
        progress_in_block = (frame % FRAMES_PER_BLOCK) / FRAMES_PER_BLOCK

        for i, (bid, label, sublabel, cx, color, icon) in enumerate(BLOCKS):
            cy = BLOCK_Y[bid]
            if i < n_revealed:
                glow = (i == n_revealed - 1)  # Glow khối vừa xuất hiện
                draw_block(ax, bid, label, sublabel, cx, cy, color, icon, alpha=1.0, glow=glow)
            elif i == current_idx and current_idx < len(BLOCKS):
                # Fade-in block hiện tại
                alpha_in = progress_in_block
                draw_block(ax, bid, label, sublabel, cx, cy, color, icon, alpha=alpha_in)

        # Vẽ mũi tên cho các block đã xuất hiện
        for (fr, to) in EDGES:
            if fr < n_revealed and to < n_revealed:
                (x0, y0), (x1, y1) = edge_points(fr, to)
                c0 = BLOCKS[fr][4]
                draw_arrow(ax, x0, y0, x1, y1, color=c0, alpha=0.85)

        # Watermark nhỏ
        ax.text(0.995, 0.02, "DADN-TAD", ha="right", va="bottom",
                color=GRAY, fontsize=7, alpha=0.5,
                transform=ax.transAxes)

    anim = FuncAnimation(fig, update, frames=TOTAL_FRAMES, interval=120)

    print(f"💾 Đang lưu pipeline GIF ({TOTAL_FRAMES} frames) → {OUTPUT_PATH}")
    writer = PillowWriter(fps=8)
    anim.save(OUTPUT_PATH, writer=writer, dpi=110)
    plt.close(fig)
    print(f"✅ Xong! File: {OUTPUT_PATH}")
    print(f"   Kích thước: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")


if __name__ == "__main__":
    print("🎬 Đang tạo Pipeline Animation GIF...")
    make_animation()
