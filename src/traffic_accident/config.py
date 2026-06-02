"""Runtime configuration for the ACCIDENT multitask pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from . import constants as C


@dataclass(frozen=True)
class AccidentConfig:
    kaggle_input_root: Path = Path(os.getenv("KAGGLE_INPUT_ROOT", "/kaggle/input"))
    kaggle_working_dir: Path = Path(os.getenv("KAGGLE_WORKING_DIR", "/kaggle/working"))
    dataset_root: Path | None = None
    h5_input_path: Path = Path(
        os.getenv(
            "ACCIDENT_H5_INPUT_PATH",
            "/kaggle/input/datasets/hluo00810/dadn-features/accident_features_dinov2_with_osd_ard_v1.h5",
        )
    )
    h5_output_path: Path = Path(
        os.getenv(
            "ACCIDENT_H5_OUTPUT_PATH",
            "/kaggle/working/accident_features_dinov2_with_osd_ard_v1.h5",
        )
    )
    checkpoint_dir: Path = Path(os.getenv("ACCIDENT_CKPT_DIR", "/kaggle/working/checkpoints"))
    checkpoint_name: str = "sota_pcgrad_osd_ard_model.pth"

    seed: int = 42
    frame_sample_rate: int = C.FRAME_SAMPLE_RATE
    img_size: int = C.IMG_SIZE
    yolo_conf_thresh: float = C.YOLO_CONF_THRESH
    yolo_batch_size: int = C.YOLO_BATCH_SIZE
    dino_batch_size: int = C.DINO_BATCH_SIZE
    feature_dim_total: int = C.FEATURE_DIM_TOTAL
    max_len: int = C.MAX_LEN
    sigma: float = 2.0

    batch_size: int = C.BATCH_SIZE
    num_classes: int = C.NUM_CLASSES
    base_lr: float = C.BASE_LR
    weight_decay: float = C.WEIGHT_DECAY
    eta_min: float = C.ETA_MIN
    max_epochs: int = C.MAX_EPOCHS
    patience: int = C.PATIENCE
    tta_steps: int = C.TTA_STEPS
    optimal_binary_threshold: float = C.OPTIMAL_BINARY_THRESHOLD

    def with_overrides(self, **kwargs: object) -> "AccidentConfig":
        return replace(self, **{key: value for key, value in kwargs.items() if value is not None})

    @property
    def checkpoint_path(self) -> Path:
        return self.checkpoint_dir / self.checkpoint_name


def path_or_none(value: str | None) -> Path | None:
    if value is None or value == "":
        return None
    return Path(value)
