"""
03_training_curves_animation.py
Tạo GIF animate đường cong Train/Val Loss và Accuracy theo epoch.

Cách dùng:
  1. Paste history thật từ wandb / training log vào biến HISTORY bên dưới.
  2. Nếu chưa có, script tự tạo dữ liệu mô phỏng (demo mode).

Output: visualize/assets/training_curves.gif
"""

import os
import math
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.animation import FuncAnimation, PillowWriter

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(BASE_DIR, "visualize", "assets", "training_curves.gif")
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# ▼▼▼  CẤU HÌNH WANDB API  ▼▼▼
# ══════════════════════════════════════════════════════════════════════════════
WANDB_ENTITY  = "DADN_AI"
WANDB_PROJECT = "DADN-TAD-paper-reproduction"
WANDB_RUN_ID  = None   # None → tự lấy run mới nhất; hoặc điền ID cụ thể, vd: "abc12345"

# Tên các metrics được log trong notebook (phải khớp với key trong wandb.log())
METRIC_KEYS = {
    "train_loss": "train_loss",
    "val_loss":   "val_loss",
    "train_acc":  "train_acc",
    "val_acc":    "val_acc",
}
# ══════════════════════════════════════════════════════════════════════════════


def fetch_history_from_wandb() -> dict:
    """Kéo lịch sử training từ wandb API."""
    try:
        import wandb
    except ImportError:
        raise ImportError("Chưa cài wandb: pip install wandb")

    api = wandb.Api()

    if WANDB_RUN_ID:
        path = f"{WANDB_ENTITY}/{WANDB_PROJECT}/{WANDB_RUN_ID}"
        print(f"  🔗 Đang fetch run: {path}")
        run = api.run(path)
    else:
        print(f"  🔗 Đang lấy run mới nhất từ {WANDB_ENTITY}/{WANDB_PROJECT} ...")
        runs = api.runs(
            f"{WANDB_ENTITY}/{WANDB_PROJECT}",
            order="-created_at",    # Mới nhất trước
        )
        run = next(iter(runs), None)
        if run is None:
            raise RuntimeError("Không tìm thấy run nào trong project!")
        print(f"  ✅ Run tìm được: '{run.name}' (id={run.id}, state={run.state})")

    # Lấy toàn bộ history (trả về DataFrame)
    df = run.history(samples=10_000, pandas=True)

    missing = [v for v in METRIC_KEYS.values() if v not in df.columns]
    if missing:
        print(f"  ⚠️  Các cột không tìm thấy trong history: {missing}")
        print(f"     Các cột có sẵn: {list(df.columns)}")
        raise KeyError(f"Thiếu cột: {missing}")

    history = {}
    for key, col in METRIC_KEYS.items():
        series = df[col].dropna()
        history[key] = series.tolist()
        print(f"  📊 {key}: {len(series)} epochs  "
              f"(min={series.min():.4f}, max={series.max():.4f})")

    # Đảm bảo tất cả cùng độ dài (cắt theo cái ngắn nhất)
    min_len = min(len(v) for v in history.values())
    history = {k: v[:min_len] for k, v in history.items()}
    print(f"  → Tổng số epoch dùng được: {min_len}")

    return history

# ── Config ────────────────────────────────────────────────────────────────────
NUM_EPOCHS   = 20
FPS_GIF      = 5   # Tốc độ GIF (frames/s) — thấp hơn để đọc rõ hơn
DPI          = 110

# ── Màu sắc ───────────────────────────────────────────────────────────────────
BG        = "#0d1117"
GRID_C    = "#21262d"
WHITE     = "#e6edf3"
GRAY      = "#8b949e"
BLUE      = "#58a6ff"
BLUE_SOFT = "#1f6feb"
RED       = "#f85149"
RED_SOFT  = "#6e1c1a"
GREEN     = "#3fb950"
GOLD      = "#e3b341"


def generate_demo_history(n_epochs: int = 20, seed: int = 42) -> dict:
    """Sinh dữ liệu mô phỏng training hợp lý (nếu chưa có log thật)."""
    rng = np.random.default_rng(seed)
    epochs = np.arange(n_epochs)

    # Loss giảm dần với noise
    base_loss = 0.75 * np.exp(-epochs * 0.18) + 0.18
    train_loss = (base_loss + rng.normal(0, 0.015, n_epochs)).clip(0.1, 1.0)
    val_loss   = (base_loss + 0.06 + rng.normal(0, 0.025, n_epochs)).clip(0.1, 1.0)

    # Accuracy tăng dần
    base_acc  = 1 - 0.68 * np.exp(-epochs * 0.20)
    train_acc = (base_acc - 0.03 + rng.normal(0, 0.012, n_epochs)).clip(0.5, 1.0)
    val_acc   = (base_acc - 0.07 + rng.normal(0, 0.020, n_epochs)).clip(0.5, 1.0)

    return {
        "train_loss": train_loss.tolist(),
        "val_loss":   val_loss.tolist(),
        "train_acc":  train_acc.tolist(),
        "val_acc":    val_acc.tolist(),
    }


def smooth(values, w=2):
    """Running average nhẹ để đường cong mượt hơn."""
    out = []
    for i, v in enumerate(values):
        lo, hi = max(0, i - w), min(len(values), i + w + 1)
        out.append(float(np.mean(values[lo:hi])))
    return out


def make_animation(history: dict):
    n = len(history["train_loss"])
    best_val_acc_epoch = int(np.argmax(history["val_acc"]))
    best_val_acc       = history["val_acc"][best_val_acc_epoch]
    best_val_loss_ep   = int(np.argmin(history["val_loss"]))

    epochs_full = list(range(1, n + 1))
    # Pad nhẹ trục x
    xlim = (0.5, n + 0.5)

    # Tính lim trục y có padding
    all_loss = history["train_loss"] + history["val_loss"]
    all_acc  = history["train_acc"]  + history["val_acc"]
    loss_ylim = (max(0, min(all_loss) - 0.06), max(all_loss) + 0.06)
    acc_ylim  = (max(0, min(all_acc)  - 0.05), min(1.0, max(all_acc)  + 0.05))

    # ── Figure setup ──────────────────────────────────────────────────────────
    fig, (ax_loss, ax_acc) = plt.subplots(
        1, 2, figsize=(13, 5.2),
        facecolor=BG,
        gridspec_kw={"wspace": 0.32}
    )
    fig.suptitle(
        "Training Results — Traffic Accident Detection (Transformer)",
        color=WHITE, fontsize=12, fontweight="bold", y=0.97
    )

    for ax in (ax_loss, ax_acc):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors=GRAY, labelsize=8)
        ax.xaxis.label.set_color(GRAY)
        ax.yaxis.label.set_color(GRAY)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_C)
        ax.grid(True, color=GRID_C, lw=0.8, linestyle="--", alpha=0.7)
        ax.set_xlim(*xlim)

    ax_loss.set_title("Loss",     color=WHITE, fontsize=11, pad=8)
    ax_loss.set_xlabel("Epoch",   color=GRAY, fontsize=9)
    ax_loss.set_ylabel("Loss",    color=GRAY, fontsize=9)
    ax_loss.set_ylim(*loss_ylim)

    ax_acc.set_title("Accuracy",  color=WHITE, fontsize=11, pad=8)
    ax_acc.set_xlabel("Epoch",    color=GRAY, fontsize=9)
    ax_acc.set_ylabel("Accuracy", color=GRAY, fontsize=9)
    ax_acc.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=1))
    ax_acc.set_ylim(*acc_ylim)

    # Line objects (bắt đầu rỗng)
    line_tl, = ax_loss.plot([], [], color=BLUE,  lw=2.2, label="Train", marker="o", markersize=3.5)
    line_vl, = ax_loss.plot([], [], color=RED,   lw=2.2, label="Val",   marker="o", markersize=3.5, linestyle="--")
    line_ta, = ax_acc.plot( [], [], color=BLUE,  lw=2.2, label="Train", marker="o", markersize=3.5)
    line_va, = ax_acc.plot( [], [], color=GREEN, lw=2.2, label="Val",   marker="o", markersize=3.5, linestyle="--")

    for ax in (ax_loss, ax_acc):
        ax.legend(facecolor="#21262d", edgecolor=GRID_C, labelcolor=WHITE, fontsize=8.5)

    # Dot hiện tại (điểm sáng di chuyển)
    dot_tl = ax_loss.plot([], [], "o", color=BLUE,  markersize=7, zorder=5)[0]
    dot_vl = ax_loss.plot([], [], "o", color=RED,   markersize=7, zorder=5)[0]
    dot_ta = ax_acc.plot([], [],  "o", color=BLUE,  markersize=7, zorder=5)[0]
    dot_va = ax_acc.plot([], [],  "o", color=GREEN, markersize=7, zorder=5)[0]

    # Epoch counter text
    epoch_txt = fig.text(0.5, 0.02, "", ha="center", color=GRAY, fontsize=9)

    # Best val acc marker (ẩn đến cuối)
    star_loss = ax_loss.axvline(x=best_val_loss_ep + 1, color=GOLD, lw=1.3, ls=":", alpha=0)
    star_acc  = ax_acc.axvline( x=best_val_acc_epoch+1, color=GOLD, lw=1.3, ls=":", alpha=0)
    best_txt  = ax_acc.text(
        best_val_acc_epoch + 1.2, best_val_acc,
        f"Best {best_val_acc:.1%}", color=GOLD, fontsize=8, alpha=0,
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#21262d", edgecolor=GOLD, alpha=0.8)
    )

    # Số frame animation: n epoch + hold cuối
    HOLD = 10
    total_frames = n + HOLD

    def update(frame):
        ep = min(frame, n - 1)   # epoch index (0-based)
        xs = epochs_full[:ep + 1]

        for line, key in [(line_tl, "train_loss"), (line_vl, "val_loss"),
                          (line_ta, "train_acc"),  (line_va, "val_acc")]:
            line.set_data(xs, history[key][:ep + 1])

        # Di chuyển dot đến điểm cuối
        for dot, key, ax_ in [
            (dot_tl, "train_loss", ax_loss), (dot_vl, "val_loss", ax_loss),
            (dot_ta, "train_acc",  ax_acc),  (dot_va, "val_acc",  ax_acc),
        ]:
            dot.set_data([xs[-1]], [history[key][ep]])

        epoch_txt.set_text(f"Epoch {ep + 1} / {n}")

        # Hiện best marker ở epoch cuối
        if frame >= n - 1:
            for obj in (star_loss, star_acc):
                obj.set_alpha(0.7)
            best_txt.set_alpha(1.0)
            epoch_txt.set_text(
                f"Training Complete — Best Val Acc: {best_val_acc:.1%} @ Epoch {best_val_acc_epoch + 1}"
            )
            epoch_txt.set_color(GOLD)

    anim = FuncAnimation(fig, update, frames=total_frames, interval=1000 // FPS_GIF)
    print(f"💾 Đang lưu Training Curves GIF ({total_frames} frames) → {OUTPUT_PATH}")
    anim.save(OUTPUT_PATH, writer=PillowWriter(fps=FPS_GIF), dpi=DPI)
    plt.close(fig)
    print(f"✅ Xong! File: {OUTPUT_PATH}")
    print(f"   Kích thước: {os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB")


if __name__ == "__main__":
    print("📈 Đang tạo Training Curves GIF...")

    try:
        print("\n🌐 Đang kết nối wandb API...")
        history = fetch_history_from_wandb()
        print("  ✅ Lấy dữ liệu thật từ wandb thành công!")
    except Exception as e:
        print(f"\n  ⚠️  Không lấy được data từ wandb: {e}")
        print("  → Fallback sang dữ liệu mô phỏng (demo mode)")
        history = generate_demo_history(NUM_EPOCHS)

    print(f"\n  Số epoch: {len(history['train_loss'])}")
    make_animation(history)
