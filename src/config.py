"""
src/config.py
Toàn bộ hyperparameters và đường dẫn dùng chung trong project.
Chỉnh sửa ở đây, không cần đụng vào các file khác.
"""

import os

# ── Đường dẫn gốc ─────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Dataset (Google Drive / local) ────────────────────────────────────────────
DATA_DIR          = os.getenv("DATA_DIR", "/content/drive/MyDrive/ĐAĐN traffic-accident-detection/CCD")
VIDEO_ACCIDENT_DIR = os.path.join(DATA_DIR, "accident")
VIDEO_NORMAL_DIR   = os.path.join(DATA_DIR, "normal")
FEATURE_DIR        = os.path.join(DATA_DIR, "features")
FEATURE_ACC_DIR    = os.path.join(FEATURE_DIR, "accident")
FEATURE_NOR_DIR    = os.path.join(FEATURE_DIR, "normal")
CHECKPOINT_DIR     = os.path.join(DATA_DIR, "checkpoints")

# ── Trích xuất đặc trưng ──────────────────────────────────────────────────────
FRAME_SAMPLE_STEP = 5        # Lấy mỗi frame thứ 5 (theo paper)

# ── Model hyper-parameters ───────────────────────────────────────────────────
INPUT_DIM       = 4096       # RGB (2048) + Flow (2048)
D_MODEL         = 512
NHEAD           = 8
NUM_LAYERS      = 3
DIM_FEEDFORWARD = 2048
DROPOUT         = 0.1
NUM_CLASSES     = 2

# ── Training hyper-parameters ─────────────────────────────────────────────────
LEARNING_RATE   = 1e-5
BATCH_SIZE      = 4
NUM_EPOCHS      = 20
WEIGHT_DECAY    = 1e-4
CLASS_WEIGHTS   = [1.0, 2.0]  # [normal, accident] — up-weight accident

# ── Data split ────────────────────────────────────────────────────────────────
TEST_SIZE       = 0.10        # 10% test
VAL_SIZE        = 0.125       # 12.5% of train → ~11.25% total val
RANDOM_STATE    = 42

# ── Wandb ─────────────────────────────────────────────────────────────────────
WANDB_ENTITY    = "DADN_AI"
WANDB_PROJECT   = "DADN-TAD-paper-reproduction"
