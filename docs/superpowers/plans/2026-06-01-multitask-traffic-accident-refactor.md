# Multitask Traffic Accident Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the old CCD/ResNet binary accident detector under `src/` with a modular ACCIDENT Benchmark multitask pipeline that matches `multitask-traffic-accident-detection.ipynb`.

**Architecture:** Build a focused `traffic_accident` package under `src/` with separate modules for environment/config, dataset discovery, HDF5 feature storage, feature extraction, model definition, training, evaluation, and CLI entrypoints. Keep `src/extract_features.py`, `src/train.py`, and `src/evaluate.py` as thin compatibility wrappers that delegate to the package CLIs.

**Tech Stack:** Python 3.10+, PyTorch, torchvision, OpenCV, NumPy, pandas, h5py, scikit-learn, tqdm, ultralytics/YOLOv5 via `torch.hub`, DINOv2 via `torch.hub`, pytest for smoke/unit tests.

---

## Files to Create, Modify, and Preserve

### Create

- `src/traffic_accident/__init__.py` — package exports and version string.
- `src/traffic_accident/constants.py` — feature dimensions, class names, crash type mapping, HDF5 group names.
- `src/traffic_accident/config.py` — `AccidentConfig` dataclass and CLI/env override helpers.
- `src/traffic_accident/environment.py` — seed/device/Kaggle detection helpers.
- `src/traffic_accident/data/__init__.py` — data package exports.
- `src/traffic_accident/data/discovery.py` — dataset root discovery and video path scanning.
- `src/traffic_accident/data/labels.py` — metadata CSV parsing and label normalization.
- `src/traffic_accident/data/splits.py` — stratified train/validation/test split creation and filtering.
- `src/traffic_accident/data/hdf5_utils.py` — HDF5 group validation, JSON scalar loading, complete-video checks.
- `src/traffic_accident/data/hdf5_dataset.py` — `AccidentHDF5Dataset` and `collate_fn`.
- `src/traffic_accident/features/__init__.py` — feature package exports.
- `src/traffic_accident/features/extractors.py` — lazy DINOv2/YOLO loading and DINO tensor transforms.
- `src/traffic_accident/features/video.py` — sampled frame reading and resizing.
- `src/traffic_accident/features/optical_flow.py` — vehicle-mask local Farneback optical flow.
- `src/traffic_accident/features/physical.py` — OSD/ARD feature computation.
- `src/traffic_accident/features/pipeline.py` — per-video feature extraction orchestration.
- `src/traffic_accident/features/writer.py` — Phase 1 HDF5 writer and resume handling.
- `src/traffic_accident/models/__init__.py` — model package exports.
- `src/traffic_accident/models/components.py` — Gaussian noise, positional encoding, temporal attention pooling.
- `src/traffic_accident/models/fusion.py` — cross-attention RGB/flow/OSD/ARD fusion.
- `src/traffic_accident/models/multitask.py` — `MultiTaskAccidentTransformer`.
- `src/traffic_accident/training/__init__.py` — training package exports.
- `src/traffic_accident/training/losses.py` — OHEM focal loss, supervised contrastive loss, uncertainty-weighted loss.
- `src/traffic_accident/training/pcgrad.py` — two-task PCGrad gradient surgery.
- `src/traffic_accident/training/loops.py` — one-epoch train and validation loops.
- `src/traffic_accident/training/runner.py` — split preparation, dataloaders, optimizer, scheduler, checkpointing, final evaluation.
- `src/traffic_accident/evaluation/__init__.py` — evaluation package exports.
- `src/traffic_accident/evaluation/spatial.py` — hybrid bbox/flow spatial localization helper.
- `src/traffic_accident/evaluation/sota.py` — TTA evaluation and classification report.
- `src/traffic_accident/cli/__init__.py` — CLI package marker.
- `src/traffic_accident/cli/extract_features.py` — Phase 1 extraction CLI.
- `src/traffic_accident/cli/train.py` — Phase 2 training CLI.
- `src/traffic_accident/cli/evaluate.py` — checkpoint evaluation CLI.
- `src/traffic_accident/cli/inspect_hdf5.py` — HDF5 structure inspection CLI.
- `tests/test_config_and_imports.py` — import-light and config smoke tests.
- `tests/test_hdf5_dataset.py` — small synthetic HDF5 dataset behavior tests.
- `tests/test_model_forward.py` — synthetic model forward shape test.

### Modify / Replace

- `src/config.py` — replace old CCD config with compatibility re-export from `traffic_accident.config`.
- `src/dataset.py` — replace old `.npy` dataset with compatibility re-export from `traffic_accident.data.hdf5_dataset`.
- `src/model.py` — replace old binary `AccidentDetector` with compatibility alias/export for `MultiTaskAccidentTransformer`.
- `src/extract_features.py` — replace old ResNet feature extraction with wrapper to `traffic_accident.cli.extract_features.main`.
- `src/train.py` — replace old WandB/CCD training with wrapper to `traffic_accident.cli.train.main`.
- `src/evaluate.py` — create or replace with wrapper to `traffic_accident.cli.evaluate.main`.
- `README.md` — replace old Method 4/CCD/4096-d documentation with ACCIDENT multitask/HDF5 workflow.
- `requirements.txt` — update dependencies for notebook-refactored pipeline.

### Preserve Without Editing

- `multitask-traffic-accident-detection.ipynb`
- `features/`
- `videos/`
- `docs/` except this plan file and the approved spec file
- `visualize/`

---

## Task 1: Establish Constants, Configuration, and Environment Helpers

**Files:**
- Create: `src/traffic_accident/__init__.py`
- Create: `src/traffic_accident/constants.py`
- Create: `src/traffic_accident/config.py`
- Create: `src/traffic_accident/environment.py`
- Modify: `src/config.py`
- Test: `tests/test_config_and_imports.py`

- [ ] **Step 1: Create the package marker**

Create `src/traffic_accident/__init__.py` with this content:

```python
"""ACCIDENT Benchmark multitask traffic accident detection package."""

__version__ = "0.1.0"
```

- [ ] **Step 2: Create constants matching the notebook**

Create `src/traffic_accident/constants.py` with this content:

```python
"""Shared constants for the ACCIDENT multitask pipeline."""

FRAME_SAMPLE_RATE = 5
IMG_SIZE = 224
YOLO_CONF_THRESH = 0.3
YOLO_BATCH_SIZE = 16
DINO_BATCH_SIZE = 32

FEATURE_DIM_RGB = 768
FEATURE_DIM_FLOW = 768
FEATURE_DIM_PHYSICAL = 2
FEATURE_DIM_TOTAL = FEATURE_DIM_RGB + FEATURE_DIM_FLOW + FEATURE_DIM_PHYSICAL

MAX_LEN = 500
NUM_CLASSES = 5
BATCH_SIZE = 32
BASE_LR = 1e-4
WEIGHT_DECAY = 1e-3
ETA_MIN = 1e-6
MAX_EPOCHS = 30
PATIENCE = 6
TTA_STEPS = 3
OPTIMAL_BINARY_THRESHOLD = 0.20
BINARY_THRESHOLDS = [OPTIMAL_BINARY_THRESHOLD]

CRASH_TYPE_TO_ID = {
    "head-on": 0,
    "rear-end": 1,
    "t-bone": 2,
    "sideswipe": 3,
}
DEFAULT_CRASH_TYPE_ID = 4
CLASS_NAMES = ["Head-on", "Rear-end", "T-bone", "Sideswipe", "Single"]
VEHICLE_CLASS_IDS = [2, 3, 5, 7]

HDF5_REQUIRED_GROUPS = [
    "features",
    "bboxes",
    "flow_mags",
    "physical_dynamics",
    "metadata",
]
FEATURE_LAYOUT = "rgb_dinov2_768 + flow_dinov2_768 + osd_1 + ard_1"
```

- [ ] **Step 3: Create configuration dataclass with Kaggle/local defaults**

Create `src/traffic_accident/config.py` with this content:

```python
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
```

- [ ] **Step 4: Create environment helpers with import-light behavior**

Create `src/traffic_accident/environment.py` with this content:

```python
"""Environment, reproducibility, and device helpers."""

from __future__ import annotations

from pathlib import Path
import os
import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[✓] Seed cố định: {seed}")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_kaggle_environment(kaggle_input_root: Path = Path("/kaggle/input")) -> bool:
    return kaggle_input_root.exists() and Path("/kaggle/working").exists()
```

- [ ] **Step 5: Replace old top-level config with compatibility exports**

Replace `src/config.py` with this content:

```python
"""Compatibility exports for the refactored ACCIDENT multitask pipeline."""

from traffic_accident.config import AccidentConfig, path_or_none
from traffic_accident.constants import *

__all__ = ["AccidentConfig", "path_or_none"]
```

- [ ] **Step 6: Add import-light config tests**

Create `tests/test_config_and_imports.py` with this content:

```python
import importlib

from traffic_accident.config import AccidentConfig
from traffic_accident.constants import FEATURE_DIM_TOTAL


def test_feature_dimension_matches_notebook_layout():
    assert FEATURE_DIM_TOTAL == 1538


def test_default_config_uses_notebook_hyperparameters():
    config = AccidentConfig()
    assert config.frame_sample_rate == 5
    assert config.img_size == 224
    assert config.batch_size == 32
    assert config.max_epochs == 30
    assert config.optimal_binary_threshold == 0.20


def test_importing_package_modules_does_not_load_torch_hub(monkeypatch):
    import torch

    def fail_load(*args, **kwargs):
        raise AssertionError("torch.hub.load must not run during imports")

    monkeypatch.setattr(torch.hub, "load", fail_load)
    importlib.import_module("traffic_accident.config")
    importlib.import_module("traffic_accident.data.discovery")
    importlib.import_module("traffic_accident.models.multitask")
```

- [ ] **Step 7: Run the config/import test**

Run:

```powershell
$env:PYTHONPATH = "src"; pytest tests/test_config_and_imports.py -v
```

Expected output contains:

```text
3 passed
```

- [ ] **Step 8: Commit Task 1 changes**

```bash
git add src/traffic_accident/__init__.py src/traffic_accident/constants.py src/traffic_accident/config.py src/traffic_accident/environment.py src/config.py tests/test_config_and_imports.py
git commit -m "refactor: add accident config and environment helpers"
```

---

## Task 2: Add Dataset Discovery, Label Parsing, Splits, and HDF5 Utilities

**Files:**
- Create: `src/traffic_accident/data/__init__.py`
- Create: `src/traffic_accident/data/discovery.py`
- Create: `src/traffic_accident/data/labels.py`
- Create: `src/traffic_accident/data/splits.py`
- Create: `src/traffic_accident/data/hdf5_utils.py`

- [ ] **Step 1: Create data package exports**

Create `src/traffic_accident/data/__init__.py` with this content:

```python
"""Data discovery, label parsing, splits, and HDF5 dataset utilities."""
```

- [ ] **Step 2: Create dataset root and video discovery**

Create `src/traffic_accident/data/discovery.py` with this content:

```python
"""ACCIDENT dataset discovery helpers."""

from __future__ import annotations

from pathlib import Path


def resolve_accident_dataset_root(dataset_root: str | Path | None = None, kaggle_input_root: str | Path = "/kaggle/input") -> Path:
    if dataset_root is not None:
        root = Path(dataset_root)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")
        return root

    input_root = Path(kaggle_input_root)
    preferred_roots = [
        input_root / "accident",
        input_root / "accident-benchmark",
        input_root / "picekl-accident",
        input_root / "datasets" / "picekl" / "accident",
        input_root / "datasets" / "picekl" / "accident" / "versions" / "9",
    ]

    for root in preferred_roots:
        if (root / "metadata-real.csv").exists() or (root / "real_videos").exists():
            return root

    if input_root.exists():
        for csv_path in input_root.rglob("metadata-real.csv"):
            return csv_path.parent

        csv_files = list(input_root.rglob("*.csv"))
        mp4_files = list(input_root.rglob("*.mp4"))
        if csv_files and mp4_files:
            return csv_files[0].parent

    raise FileNotFoundError(
        "Could not locate ACCIDENT dataset root. Pass --dataset-root locally or attach the ACCIDENT dataset on Kaggle."
    )


def scan_video_paths(root_path: str | Path) -> dict[str, str]:
    root = Path(root_path)
    video_paths: dict[str, str] = {}
    for video_path in root.rglob("*.mp4"):
        video_paths[video_path.stem] = str(video_path)
    return video_paths
```

- [ ] **Step 3: Create label parser matching notebook behavior**

Create `src/traffic_accident/data/labels.py` with this content:

```python
"""Metadata CSV parsing for ACCIDENT labels."""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from traffic_accident.constants import CRASH_TYPE_TO_ID, DEFAULT_CRASH_TYPE_ID


def parse_all_labels(root_path: str | Path, video_paths_dict: dict[str, str]) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    type_counts: dict[str, int] = defaultdict(int)
    source_counts = {"real": 0, "synthetic": 0}
    root = Path(root_path)

    for csv_path in root.rglob("*.csv"):
        is_synthetic = "synthetic" in str(csv_path).lower()
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_path = row.get("path", "") or row.get("rgb_path", "")
                if not raw_path:
                    continue

                video_id = os.path.basename(raw_path).replace(".mp4", "")
                if video_id not in video_paths_dict:
                    continue

                try:
                    peak_frame = int(float(row.get("accident_frame", 0)))
                except ValueError:
                    peak_frame = 0

                try:
                    cx = float(row.get("center_x", 0))
                    cy = float(row.get("center_y", 0))
                    width = float(row.get("width", 1))
                    height = float(row.get("height", 1))
                    bbox_x = cx / width if cx > 1 else cx
                    bbox_y = cy / height if cy > 1 else cy
                except ValueError:
                    bbox_x, bbox_y = 0.5, 0.5

                crash_type_str = row.get("type", "single-vehicle").strip().lower()
                crash_type = CRASH_TYPE_TO_ID.get(crash_type_str, DEFAULT_CRASH_TYPE_ID)

                labels[video_id] = {
                    "peak_frame": peak_frame,
                    "bbox_x": bbox_x,
                    "bbox_y": bbox_y,
                    "crash_type": crash_type,
                    "crash_type_str": crash_type_str,
                    "is_synthetic": is_synthetic,
                }
                type_counts[crash_type_str] += 1
                source_counts["synthetic" if is_synthetic else "real"] += 1

    print(f"[✓] Parsed {len(labels)} labels from {root}")
    print(f"[i] Source counts: {source_counts}")
    print(f"[i] Type counts: {dict(type_counts)}")
    return labels
```

- [ ] **Step 4: Create split helpers**

Create `src/traffic_accident/data/splits.py` with this content:

```python
"""Train/validation/test split helpers."""

from __future__ import annotations

from typing import Any

from sklearn.model_selection import train_test_split


def create_video_splits_custom(labels_dict: dict[str, dict[str, Any]], train_ratio: float = 0.7, val_ratio: float = 0.15) -> dict[str, list[str]]:
    video_ids = list(labels_dict.keys())
    crash_types = [labels_dict[vid]["crash_type"] for vid in video_ids]

    train_ids, temp_ids, _, temp_labels = train_test_split(
        video_ids,
        crash_types,
        train_size=train_ratio,
        random_state=42,
        stratify=crash_types,
    )
    val_relative_ratio = val_ratio / (1.0 - train_ratio)
    val_ids, test_ids, _, _ = train_test_split(
        temp_ids,
        temp_labels,
        train_size=val_relative_ratio,
        random_state=42,
        stratify=temp_labels,
    )
    return {"train": list(train_ids), "val": list(val_ids), "test": list(test_ids)}


def filter_splits_by_available_ids(splits: dict[str, list[str]], available_ids: set[str]) -> dict[str, list[str]]:
    return {split_name: [vid for vid in ids if vid in available_ids] for split_name, ids in splits.items()}
```

- [ ] **Step 5: Create HDF5 utility functions**

Create `src/traffic_accident/data/hdf5_utils.py` with this content:

```python
"""HDF5 helpers shared by extraction, dataset loading, and evaluation."""

from __future__ import annotations

import json
from typing import Any

import h5py
import numpy as np

from traffic_accident.constants import HDF5_REQUIRED_GROUPS


def recreate_dataset(group: h5py.Group, name: str, data: Any, **kwargs: Any) -> h5py.Dataset:
    if name in group:
        del group[name]
    return group.create_dataset(name, data=data, **kwargs)


def ensure_required_groups(h5f: h5py.File) -> None:
    missing = [group_name for group_name in HDF5_REQUIRED_GROUPS if group_name not in h5f]
    if missing:
        raise KeyError(f"HDF5 file is missing required groups: {missing}")


def complete_h5_video_ids(h5f: h5py.File) -> set[str]:
    if not all(group_name in h5f for group_name in HDF5_REQUIRED_GROUPS):
        return set()

    complete_ids = set(h5f["features"].keys())
    for group_name in HDF5_REQUIRED_GROUPS[1:]:
        complete_ids &= set(h5f[group_name].keys())
    return complete_ids


def load_h5_json_dataset(h5_dataset: h5py.Dataset) -> Any:
    raw_value = h5_dataset[()]

    if isinstance(raw_value, np.ndarray) and raw_value.shape == ():
        raw_value = raw_value.item()
    if isinstance(raw_value, np.generic):
        raw_value = raw_value.item()

    if isinstance(raw_value, (bytes, np.bytes_)):
        json_text = raw_value.decode("utf-8")
    elif isinstance(raw_value, str):
        json_text = raw_value
    else:
        raise TypeError(f"Không hỗ trợ kiểu dữ liệu JSON trong HDF5: {type(raw_value)}")

    return json.loads(json_text)
```

- [ ] **Step 6: Run import checks for data modules**

Run:

```powershell
$env:PYTHONPATH = "src"; python -c "from traffic_accident.data.discovery import resolve_accident_dataset_root, scan_video_paths; from traffic_accident.data.labels import parse_all_labels; from traffic_accident.data.splits import create_video_splits_custom; from traffic_accident.data.hdf5_utils import complete_h5_video_ids; print('data imports ok')"
```

Expected output:

```text
data imports ok
```

- [ ] **Step 7: Commit Task 2 changes**

```bash
git add src/traffic_accident/data
git commit -m "refactor: add accident data discovery and hdf5 utilities"
```

---

## Task 3: Implement HDF5 Dataset Loading and Compatibility Dataset Export

**Files:**
- Create: `src/traffic_accident/data/hdf5_dataset.py`
- Modify: `src/dataset.py`
- Test: `tests/test_hdf5_dataset.py`

- [ ] **Step 1: Create HDF5 dataset implementation**

Create `src/traffic_accident/data/hdf5_dataset.py` with this content:

```python
"""PyTorch Dataset backed by the notebook-compatible HDF5 feature store."""

from __future__ import annotations

from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class AccidentHDF5Dataset(Dataset):
    def __init__(self, h5_path: str | Path, video_ids: list[str], frame_sample_rate: int = 5, max_len: int = 500, sigma: float = 2.0):
        self.h5_path = str(h5_path)
        self.video_ids = list(video_ids)
        self.frame_sample_rate = frame_sample_rate
        self.max_len = max_len
        self.sigma = sigma

    def __len__(self) -> int:
        return len(self.video_ids)

    def __getitem__(self, idx: int):
        vid = self.video_ids[idx]
        with h5py.File(self.h5_path, "r") as h5f:
            features = torch.tensor(h5f[f"features/{vid}"][()], dtype=torch.float32)
            meta = h5f["metadata"][vid]
            peak_frame_orig = int(meta["peak_frame"][()])
            cls_lbl = int(meta["crash_type"][()])
            gt_x = float(meta["bbox_x"][()])
            gt_y = float(meta["bbox_y"][()])

        total_len = features.size(0)
        peak_idx = max(0, peak_frame_orig // self.frame_sample_rate)
        start_idx = 0

        if total_len > self.max_len:
            start_idx = min(max(peak_idx - self.max_len // 2, 0), total_len - self.max_len)
            features = features[start_idx:start_idx + self.max_len]

        window_len = features.size(0)
        adjusted_peak = peak_idx - start_idx
        temp_lbl = torch.zeros(self.max_len, dtype=torch.float32)
        if 0 <= adjusted_peak < window_len:
            positions = torch.arange(window_len, dtype=torch.float32)
            gaussian = torch.exp(-((positions - adjusted_peak) ** 2) / (2 * self.sigma ** 2))
            temp_lbl[:window_len] = gaussian

        spat_lbl = torch.tensor([gt_x, gt_y], dtype=torch.float32).clamp(0, 1)

        mask = torch.zeros(self.max_len, dtype=torch.bool)
        if window_len < self.max_len:
            pad = torch.zeros(self.max_len - window_len, features.size(1), dtype=torch.float32)
            features = torch.cat([features, pad], dim=0)
            mask[window_len:] = True

        return (
            features,
            temp_lbl,
            spat_lbl,
            torch.tensor(cls_lbl, dtype=torch.long),
            mask,
            vid,
            torch.tensor(start_idx, dtype=torch.long),
        )


def collate_fn(batch):
    feats, temp, spat, cls_lbl, mask, vids, frame_offsets = zip(*batch)
    return (
        torch.stack(feats),
        torch.stack(temp),
        torch.stack(spat),
        torch.stack(cls_lbl),
        torch.stack(mask),
        vids,
        torch.stack(frame_offsets),
    )
```

- [ ] **Step 2: Replace top-level dataset file with compatibility exports**

Replace `src/dataset.py` with this content:

```python
"""Compatibility exports for the HDF5 ACCIDENT dataset."""

from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn

__all__ = ["AccidentHDF5Dataset", "collate_fn"]
```

- [ ] **Step 3: Add synthetic HDF5 dataset test**

Create `tests/test_hdf5_dataset.py` with this content:

```python
import h5py
import numpy as np
import torch

from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn


def write_sample_h5(path):
    with h5py.File(path, "w") as h5f:
        h5f.create_group("features")
        h5f.create_group("bboxes")
        h5f.create_group("flow_mags")
        h5f.create_group("physical_dynamics")
        metadata = h5f.create_group("metadata")
        h5f["features"].create_dataset("video_1", data=np.ones((4, 1538), dtype=np.float32))
        h5f["bboxes"].create_dataset("video_1", data=b"[]")
        h5f["flow_mags"].create_dataset("video_1", data=b"[]")
        h5f["physical_dynamics"].create_dataset("video_1", data=np.zeros((4, 2), dtype=np.float32))
        meta = metadata.create_group("video_1")
        meta.create_dataset("peak_frame", data=10)
        meta.create_dataset("bbox_x", data=1.25)
        meta.create_dataset("bbox_y", data=-0.25)
        meta.create_dataset("crash_type", data=2)
        meta.create_dataset("is_synthetic", data=False)


def test_hdf5_dataset_pads_and_clamps_spatial_target(tmp_path):
    h5_path = tmp_path / "sample.h5"
    write_sample_h5(h5_path)

    dataset = AccidentHDF5Dataset(h5_path, ["video_1"], max_len=6)
    features, temp, spat, cls_lbl, mask, vid, start_idx = dataset[0]

    assert features.shape == (6, 1538)
    assert temp.shape == (6,)
    assert torch.equal(spat, torch.tensor([1.0, 0.0]))
    assert cls_lbl.item() == 2
    assert mask.tolist() == [False, False, False, False, True, True]
    assert vid == "video_1"
    assert start_idx.item() == 0


def test_collate_fn_stacks_tensor_fields(tmp_path):
    h5_path = tmp_path / "sample.h5"
    write_sample_h5(h5_path)

    dataset = AccidentHDF5Dataset(h5_path, ["video_1"], max_len=6)
    batch = collate_fn([dataset[0], dataset[0]])

    assert batch[0].shape == (2, 6, 1538)
    assert batch[1].shape == (2, 6)
    assert batch[2].shape == (2, 2)
    assert batch[3].shape == (2,)
    assert batch[4].shape == (2, 6)
    assert batch[5] == ("video_1", "video_1")
    assert batch[6].shape == (2,)
```

- [ ] **Step 4: Run dataset tests**

Run:

```powershell
$env:PYTHONPATH = "src"; pytest tests/test_hdf5_dataset.py -v
```

Expected output contains:

```text
2 passed
```

- [ ] **Step 5: Commit Task 3 changes**

```bash
git add src/traffic_accident/data/hdf5_dataset.py src/dataset.py tests/test_hdf5_dataset.py
git commit -m "refactor: add accident hdf5 dataset"
```

---

## Task 4: Implement Feature Extraction Modules

**Files:**
- Create: `src/traffic_accident/features/__init__.py`
- Create: `src/traffic_accident/features/video.py`
- Create: `src/traffic_accident/features/optical_flow.py`
- Create: `src/traffic_accident/features/physical.py`
- Create: `src/traffic_accident/features/extractors.py`
- Create: `src/traffic_accident/features/pipeline.py`

- [ ] **Step 1: Create feature package marker**

Create `src/traffic_accident/features/__init__.py` with this content:

```python
"""Feature extraction package for RGB, local optical flow, and physical dynamics."""
```

- [ ] **Step 2: Create frame sampling helper**

Create `src/traffic_accident/features/video.py` with this content:

```python
"""Video frame sampling utilities."""

from __future__ import annotations

import cv2


def sample_video_frames(video_path: str, frame_sample_rate: int = 5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return [], None, None

    frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_sample_rate == 0:
            h_orig, w_orig = frame.shape[:2]
            new_w = 640
            new_h = int((h_orig / w_orig) * new_w)
            frames.append(cv2.resize(frame, (new_w, new_h)))

        frame_idx += 1

    cap.release()

    if not frames:
        return [], None, None

    img_h, img_w = frames[0].shape[:2]
    return frames, img_w, img_h
```

- [ ] **Step 3: Create local optical flow helper**

Create `src/traffic_accident/features/optical_flow.py` with this content:

```python
"""Vehicle-mask-restricted local optical flow."""

from __future__ import annotations

import cv2
import numpy as np


def compute_local_optical_flow_fast(prev_frame, curr_frame, bboxes, img_h: int, img_w: int, img_size: int = 224):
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
```

- [ ] **Step 4: Create OSD/ARD physical dynamics helper**

Create `src/traffic_accident/features/physical.py` with this content:

```python
"""Physical dynamics features: OSD and ARD."""

from __future__ import annotations

import numpy as np


def compute_physical_dynamics_features(all_bboxes, num_frames: int) -> np.ndarray:
    areas = np.zeros(num_frames, dtype=np.float32)
    aspect_ratios = np.zeros(num_frames, dtype=np.float32)

    for frame_idx, frame_bboxes in enumerate(all_bboxes[:num_frames]):
        if not frame_bboxes:
            continue

        boxes = np.asarray(frame_bboxes, dtype=np.float32)
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        h_safe = np.maximum(h, 1e-6)

        frame_areas = np.abs(w * h)
        frame_ars = np.abs(w / h_safe)

        areas[frame_idx] = np.sum(frame_areas)
        aspect_ratios[frame_idx] = np.mean(frame_ars)

    osd = np.zeros(num_frames, dtype=np.float32)
    ard = np.zeros(num_frames, dtype=np.float32)
    osd[1:] = areas[1:] - areas[:-1]
    ard[1:] = aspect_ratios[1:] - aspect_ratios[:-1]

    osd_norm = (osd / (np.max(np.abs(osd)) + 1e-6)).reshape(-1, 1)
    ard_norm = (ard / (np.max(np.abs(ard)) + 1e-6)).reshape(-1, 1)

    return np.concatenate([osd_norm, ard_norm], axis=1).astype(np.float32)
```

- [ ] **Step 5: Create lazy extractor loading and tensor transforms**

Create `src/traffic_accident/features/extractors.py` with this content:

```python
"""Lazy DINOv2 and YOLOv5 feature extractor helpers."""

from __future__ import annotations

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


def load_feature_extractors(device: torch.device):
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
    dinov2 = dinov2.to(device).eval()
    if device.type == "cuda":
        dinov2 = dinov2.half()
    return dinov2, dinov2


def load_yolo_model(device: torch.device, conf_thresh: float = YOLO_CONF_THRESH):
    yolo = torch.hub.load("ultralytics/yolov5", "yolov5s", pretrained=True)
    yolo.conf = conf_thresh
    yolo.classes = VEHICLE_CLASS_IDS
    yolo.to(device)
    return yolo


def detect_vehicle_bboxes(frames, yolo_model, batch_size: int = 16):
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
def extract_dinov2_features(tensors: list[torch.Tensor], dinov2_model, device: torch.device, batch_size: int = DINO_BATCH_SIZE) -> np.ndarray:
    features = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i:i + batch_size]).to(device)
        if device.type == "cuda":
            batch = batch.half()
        batch_features = dinov2_model(batch)
        features.append(batch_features.float().cpu().numpy())
    return np.concatenate(features, axis=0).astype(np.float32)
```

- [ ] **Step 6: Create per-video feature pipeline**

Create `src/traffic_accident/features/pipeline.py` with this content:

```python
"""Per-video feature extraction pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from traffic_accident.constants import FEATURE_DIM_TOTAL, IMG_SIZE
from traffic_accident.features.extractors import detect_vehicle_bboxes, dino_transform, extract_dinov2_features
from traffic_accident.features.optical_flow import compute_local_optical_flow_fast
from traffic_accident.features.physical import compute_physical_dynamics_features
from traffic_accident.features.video import sample_video_frames


def extract_video_features(video_path: str, yolo_model, dinov2_model, device, frame_sample_rate: int = 5, yolo_batch_size: int = 16, dino_batch_size: int = 32):
    frames, img_w, img_h = sample_video_frames(video_path, frame_sample_rate=frame_sample_rate)
    if len(frames) < 2:
        return None, None, None, None, None, None

    num_frames = len(frames)
    all_bboxes = detect_vehicle_bboxes(frames, yolo_model, batch_size=yolo_batch_size)

    rgb_tensors = []
    flow_tensors = []
    all_flow_mags = []

    for i in range(num_frames):
        rgb_img = cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)
        rgb_tensors.append(dino_transform(rgb_img))

        if i > 0:
            flow_rgb, flow_mags = compute_local_optical_flow_fast(frames[i - 1], frames[i], all_bboxes[i], img_h, img_w, IMG_SIZE)
        else:
            flow_rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            flow_mags = {}

        flow_tensors.append(dino_transform(flow_rgb))
        all_flow_mags.append(flow_mags)

    rgb_features = extract_dinov2_features(rgb_tensors, dinov2_model, device, batch_size=dino_batch_size)
    flow_features = extract_dinov2_features(flow_tensors, dinov2_model, device, batch_size=dino_batch_size)
    physical_features = compute_physical_dynamics_features(all_bboxes, num_frames)

    features = np.concatenate([rgb_features, flow_features, physical_features], axis=1).astype(np.float32)

    if features.shape[1] != FEATURE_DIM_TOTAL:
        raise ValueError(f"Feature dim sai: nhận {features.shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")

    return features, all_bboxes, all_flow_mags, img_w, img_h, physical_features
```

- [ ] **Step 7: Run feature-module import check without loading torch hub**

Run:

```powershell
$env:PYTHONPATH = "src"; python -c "from traffic_accident.features.video import sample_video_frames; from traffic_accident.features.physical import compute_physical_dynamics_features; from traffic_accident.features.pipeline import extract_video_features; print('feature imports ok')"
```

Expected output:

```text
feature imports ok
```

- [ ] **Step 8: Commit Task 4 changes**

```bash
git add src/traffic_accident/features
git commit -m "refactor: add dinov2 yolo flow feature pipeline"
```

---

## Task 5: Implement HDF5 Feature Writer and Extraction CLI

**Files:**
- Create: `src/traffic_accident/features/writer.py`
- Create: `src/traffic_accident/cli/__init__.py`
- Create: `src/traffic_accident/cli/extract_features.py`
- Modify: `src/extract_features.py`

- [ ] **Step 1: Create HDF5 writer**

Create `src/traffic_accident/features/writer.py` with this content:

```python
"""HDF5 writer for Phase 1 feature extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
from tqdm import tqdm

from traffic_accident.constants import FEATURE_DIM_TOTAL, FEATURE_LAYOUT, HDF5_REQUIRED_GROUPS
from traffic_accident.data.hdf5_utils import complete_h5_video_ids, recreate_dataset
from traffic_accident.features.pipeline import extract_video_features


def initialize_h5(h5f: h5py.File, frame_sample_rate: int) -> None:
    h5f.attrs["feature_dim"] = FEATURE_DIM_TOTAL
    h5f.attrs["feature_layout"] = FEATURE_LAYOUT
    h5f.attrs["frame_sample_rate"] = frame_sample_rate
    for group_name in HDF5_REQUIRED_GROUPS:
        h5f.require_group(group_name)


def write_video_to_h5(h5f: h5py.File, video_id: str, labels: dict[str, Any], features, all_bboxes, all_flow_mags, physical_features) -> None:
    recreate_dataset(h5f["features"], video_id, features, compression="gzip")
    recreate_dataset(h5f["physical_dynamics"], video_id, physical_features, compression="gzip")
    recreate_dataset(h5f["bboxes"], video_id, json.dumps(all_bboxes).encode("utf-8"))
    recreate_dataset(h5f["flow_mags"], video_id, json.dumps(all_flow_mags).encode("utf-8"))

    if video_id in h5f["metadata"]:
        del h5f["metadata"][video_id]
    meta = h5f["metadata"].create_group(video_id)
    meta.create_dataset("peak_frame", data=int(labels["peak_frame"]))
    meta.create_dataset("bbox_x", data=float(labels["bbox_x"]))
    meta.create_dataset("bbox_y", data=float(labels["bbox_y"]))
    meta.create_dataset("crash_type", data=int(labels["crash_type"]))
    meta.create_dataset("is_synthetic", data=bool(labels["is_synthetic"]))


def extract_dataset_to_h5(output_h5: str | Path, video_paths: dict[str, str], labels: dict[str, dict[str, Any]], yolo_model, dinov2_model, device, frame_sample_rate: int = 5, yolo_batch_size: int = 16, dino_batch_size: int = 32) -> None:
    output_path = Path(output_h5)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        h5f = h5py.File(output_path, "a")
    except OSError:
        backup_path = output_path.with_name(output_path.stem + "_corrupted_backup" + output_path.suffix)
        output_path.rename(backup_path)
        print(f"[!] HDF5 lỗi, đã đổi tên sang {backup_path}")
        h5f = h5py.File(output_path, "w")

    with h5f:
        initialize_h5(h5f, frame_sample_rate)
        complete_ids = complete_h5_video_ids(h5f)
        candidate_ids = [vid for vid in labels.keys() if vid in video_paths and vid not in complete_ids]

        for video_id in tqdm(candidate_ids, desc="Extracting ACCIDENT features"):
            result = extract_video_features(
                video_paths[video_id],
                yolo_model,
                dinov2_model,
                device,
                frame_sample_rate=frame_sample_rate,
                yolo_batch_size=yolo_batch_size,
                dino_batch_size=dino_batch_size,
            )
            features, all_bboxes, all_flow_mags, img_w, img_h, physical_features = result
            if features is None:
                print(f"[!] Skipping short/unreadable video: {video_id}")
                continue
            write_video_to_h5(h5f, video_id, labels[video_id], features, all_bboxes, all_flow_mags, physical_features)
            h5f.flush()
```

- [ ] **Step 2: Create CLI package marker**

Create `src/traffic_accident/cli/__init__.py` with this content:

```python
"""Command-line entrypoints for the ACCIDENT multitask pipeline."""
```

- [ ] **Step 3: Create extraction CLI**

Create `src/traffic_accident/cli/extract_features.py` with this content:

```python
"""CLI for Phase 1 HDF5 feature extraction."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none
from traffic_accident.data.discovery import resolve_accident_dataset_root, scan_video_paths
from traffic_accident.data.labels import parse_all_labels
from traffic_accident.environment import get_device, seed_everything
from traffic_accident.features.extractors import load_feature_extractors, load_yolo_model
from traffic_accident.features.writer import extract_dataset_to_h5


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract ACCIDENT DINOv2 + local-flow + OSD/ARD features into HDF5.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--output-h5", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = AccidentConfig(seed=args.seed).with_overrides(
        dataset_root=path_or_none(args.dataset_root),
        h5_output_path=path_or_none(args.output_h5),
    )
    seed_everything(config.seed)
    device = get_device()

    dataset_root = resolve_accident_dataset_root(config.dataset_root, config.kaggle_input_root)
    video_paths = scan_video_paths(dataset_root)
    labels = parse_all_labels(dataset_root, video_paths)

    dinov2_model, _ = load_feature_extractors(device)
    yolo_model = load_yolo_model(device, config.yolo_conf_thresh)
    extract_dataset_to_h5(
        config.h5_output_path,
        video_paths,
        labels,
        yolo_model,
        dinov2_model,
        device,
        frame_sample_rate=config.frame_sample_rate,
        yolo_batch_size=config.yolo_batch_size,
        dino_batch_size=config.dino_batch_size,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Replace old extraction script with wrapper**

Replace `src/extract_features.py` with this content:

```python
"""Compatibility wrapper for Phase 1 ACCIDENT feature extraction."""

from traffic_accident.cli.extract_features import main


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Verify extraction CLI help does not load models**

Run:

```powershell
$env:PYTHONPATH = "src"; python -m traffic_accident.cli.extract_features --help
```

Expected output contains:

```text
Extract ACCIDENT DINOv2 + local-flow + OSD/ARD features into HDF5.
--dataset-root
--output-h5
```

- [ ] **Step 6: Commit Task 5 changes**

```bash
git add src/traffic_accident/features/writer.py src/traffic_accident/cli/__init__.py src/traffic_accident/cli/extract_features.py src/extract_features.py
git commit -m "refactor: add hdf5 extraction writer and cli"
```

---

## Task 6: Implement Model Components and Multitask Transformer

**Files:**
- Create: `src/traffic_accident/models/__init__.py`
- Create: `src/traffic_accident/models/components.py`
- Create: `src/traffic_accident/models/fusion.py`
- Create: `src/traffic_accident/models/multitask.py`
- Modify: `src/model.py`
- Test: `tests/test_model_forward.py`

- [ ] **Step 1: Create model package exports**

Create `src/traffic_accident/models/__init__.py` with this content:

```python
"""Model components for multitask traffic accident detection."""

from .multitask import MultiTaskAccidentTransformer

__all__ = ["MultiTaskAccidentTransformer"]
```

- [ ] **Step 2: Create reusable model components**

Create `src/traffic_accident/models/components.py` with this content:

```python
"""Reusable neural network components."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    def __init__(self, std: float = 0.05):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.std > 0:
            return x + torch.randn_like(x) * self.std
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.25, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TemporalAttentionPooling(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.score(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask, -1e4)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.sum(x * weights, dim=1)
```

- [ ] **Step 3: Create cross-attention fusion**

Create `src/traffic_accident/models/fusion.py` with this content:

```python
"""Cross-attention fusion for RGB, local flow, OSD, and ARD features."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, feature_dim: int = 768, d_model: int = 512, nhead: int = 8, dropout: float = 0.25):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(feature_dim)
        self.norm_k = nn.LayerNorm(feature_dim)
        self.proj = nn.Sequential(
            nn.Linear(feature_dim * 3 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        rgb = x[:, :, :768]
        flow = x[:, :, 768:1536]
        osd = x[:, :, 1536:1537]
        ard = x[:, :, 1537:]

        q = self.norm_q(flow)
        k = self.norm_k(rgb)
        attn_out, _ = self.cross_attn(query=q, key=k, value=rgb, key_padding_mask=mask)
        fused = torch.cat([rgb, flow, attn_out, osd, ard], dim=-1)
        return self.proj(fused)
```

- [ ] **Step 4: Create multitask model**

Create `src/traffic_accident/models/multitask.py` with this content:

```python
"""Notebook-equivalent multitask accident Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from traffic_accident.models.components import GaussianNoise, PositionalEncoding, TemporalAttentionPooling
from traffic_accident.models.fusion import CrossAttentionFusion


class MultiTaskAccidentTransformer(nn.Module):
    def __init__(self, input_dim: int = 1538, d_model: int = 512, nhead: int = 8, num_layers: int = 3, dim_ff: int = 2048, dropout: float = 0.25, num_classes: int = 5):
        super().__init__()
        self.noise = GaussianNoise(std=0.05)
        self.fusion = CrossAttentionFusion(feature_dim=768, d_model=d_model, nhead=nhead, dropout=dropout)
        self.bi_gru = nn.GRU(input_size=d_model, hidden_size=d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_ff,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.temporal_head = nn.Linear(d_model, 1)
        self.attn_pool = TemporalAttentionPooling(d_model)
        self.spatial_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
            nn.Sigmoid(),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
        self.binary_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None, mixup_lam=None, mixup_index=None):
        x = self.noise(x)
        if self.training:
            frame_mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) < 0.80).float()
            if src_key_padding_mask is not None:
                frame_mask = frame_mask.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
            x = x * frame_mask

        x = self.fusion(x, mask=src_key_padding_mask)
        x, _ = self.bi_gru(x)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)

        temporal_out = self.temporal_head(x).squeeze(-1)
        if src_key_padding_mask is not None:
            temporal_out = temporal_out.masked_fill(src_key_padding_mask, -1e4)

        pooled = self.attn_pool(x, mask=src_key_padding_mask)
        if mixup_lam is not None and mixup_index is not None and self.training:
            pooled = mixup_lam * pooled + (1 - mixup_lam) * pooled[mixup_index]

        return temporal_out, self.spatial_head(pooled), self.cls_head(pooled), self.binary_head(pooled), pooled
```

- [ ] **Step 5: Replace top-level model file with compatibility exports**

Replace `src/model.py` with this content:

```python
"""Compatibility exports for the ACCIDENT multitask model."""

from traffic_accident.models.multitask import MultiTaskAccidentTransformer

AccidentDetector = MultiTaskAccidentTransformer

__all__ = ["MultiTaskAccidentTransformer", "AccidentDetector"]
```

- [ ] **Step 6: Add model smoke test**

Create `tests/test_model_forward.py` with this content:

```python
import torch

from traffic_accident.models.multitask import MultiTaskAccidentTransformer


def test_multitask_model_forward_shapes():
    model = MultiTaskAccidentTransformer(d_model=64, nhead=8, num_layers=1, dim_ff=128, dropout=0.1)
    model.eval()
    x = torch.randn(2, 7, 1538)
    mask = torch.zeros(2, 7, dtype=torch.bool)
    mask[0, -2:] = True

    with torch.no_grad():
        temporal, spatial, cls_logits, binary_logits, pooled = model(x, src_key_padding_mask=mask)

    assert temporal.shape == (2, 7)
    assert spatial.shape == (2, 2)
    assert cls_logits.shape == (2, 5)
    assert binary_logits.shape == (2, 1)
    assert pooled.shape == (2, 64)
    assert torch.all(temporal[0, -2:] == -1e4)
```

- [ ] **Step 7: Run model smoke test**

Run:

```powershell
$env:PYTHONPATH = "src"; pytest tests/test_model_forward.py -v
```

Expected output contains:

```text
1 passed
```

- [ ] **Step 8: Commit Task 6 changes**

```bash
git add src/traffic_accident/models src/model.py tests/test_model_forward.py
git commit -m "refactor: add multitask accident transformer"
```

---

## Task 7: Implement Losses and PCGrad

**Files:**
- Create: `src/traffic_accident/training/__init__.py`
- Create: `src/traffic_accident/training/losses.py`
- Create: `src/traffic_accident/training/pcgrad.py`

- [ ] **Step 1: Create training package marker**

Create `src/traffic_accident/training/__init__.py` with this content:

```python
"""Training utilities for multitask accident detection."""
```

- [ ] **Step 2: Create losses matching notebook formulas**

Create `src/traffic_accident/training/losses.py` with this content:

```python
"""Loss functions used by the notebook training flow."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OHEMFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 2.0, label_smoothing: float = 0.05, keep_ratio: float = 0.7):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.keep_ratio = keep_ratio

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, label_smoothing=self.label_smoothing, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        num_keep = max(1, int(focal_loss.size(0) * self.keep_ratio))
        sorted_loss, _ = torch.sort(focal_loss, descending=True)
        return sorted_loss[:num_keep].mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features, dim=1)
        logits = torch.div(torch.matmul(features, features.T), self.temperature)
        logits = logits - torch.max(logits, dim=1, keepdim=True)[0].detach()
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=features.device)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
        return -mean_log_prob_pos.mean()


class HierarchicalSupConLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(5))

    def weighted_sum(self, cls_loss, binary_loss, con_loss, temporal_loss, spatial_loss):
        losses = [cls_loss, binary_loss, con_loss, temporal_loss, spatial_loss]
        total = 0.0
        for index, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[index])
            total = total + precision * loss + self.log_vars[index]
        return total
```

- [ ] **Step 3: Create PCGrad implementation**

Create `src/traffic_accident/training/pcgrad.py` with this content:

```python
"""PCGrad gradient surgery for two grouped multitask losses."""

from __future__ import annotations

import torch


def apply_pcgrad_for_two_tasks(optimizer, loss_A, loss_B, model, scaler) -> None:
    scaler.scale(loss_A).backward(retain_graph=True)
    grad_A = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)

    scaler.scale(loss_B).backward()
    grad_B = [p.grad.clone() if p.grad is not None else None for p in model.parameters()]
    optimizer.zero_grad(set_to_none=True)

    dot_product = torch.tensor(0.0, device=next(model.parameters()).device)
    norm_A_sq = torch.tensor(0.0, device=dot_product.device)
    norm_B_sq = torch.tensor(0.0, device=dot_product.device)
    for gA, gB in zip(grad_A, grad_B):
        if gA is not None and gB is not None:
            dot_product = dot_product + torch.sum(gA * gB)
            norm_A_sq = norm_A_sq + torch.sum(gA ** 2)
            norm_B_sq = norm_B_sq + torch.sum(gB ** 2)

    for p, gA, gB in zip(model.parameters(), grad_A, grad_B):
        if gA is not None and gB is not None:
            if dot_product < 0:
                proj_A = gA - (dot_product / (norm_B_sq + 1e-8)) * gB
                proj_B = gB - (dot_product / (norm_A_sq + 1e-8)) * gA
                p.grad = proj_A + proj_B
            else:
                p.grad = gA + gB
        elif gA is not None:
            p.grad = gA
        elif gB is not None:
            p.grad = gB

    scaler.step(optimizer)
    scaler.update()
```

- [ ] **Step 4: Run loss and PCGrad import check**

Run:

```powershell
$env:PYTHONPATH = "src"; python -c "from traffic_accident.training.losses import OHEMFocalLoss, SupConLoss, HierarchicalSupConLoss; from traffic_accident.training.pcgrad import apply_pcgrad_for_two_tasks; print('training losses ok')"
```

Expected output:

```text
training losses ok
```

- [ ] **Step 5: Commit Task 7 changes**

```bash
git add src/traffic_accident/training
git commit -m "refactor: add multitask losses and pcgrad"
```

---

## Task 8: Implement Training Loops, Training Runner, and Train CLI

**Files:**
- Create: `src/traffic_accident/training/loops.py`
- Create: `src/traffic_accident/training/runner.py`
- Create: `src/traffic_accident/cli/train.py`
- Modify: `src/train.py`

- [ ] **Step 1: Create train/validation loop with notebook loss groups**

Create `src/traffic_accident/training/loops.py` with this content:

```python
"""Training and validation loops for the multitask model."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from traffic_accident.training.pcgrad import apply_pcgrad_for_two_tasks


def binary_targets_from_class(class_labels: torch.Tensor) -> torch.Tensor:
    return (class_labels == 4).float().unsqueeze(1)


def maybe_mixup(batch_size: int, device: torch.device, probability: float = 0.5):
    if np.random.rand() >= probability:
        return None, None
    lam = np.random.beta(1.0, 1.0)
    index = torch.randperm(batch_size, device=device)
    return float(lam), index


def train_one_epoch_v6(model, loader, optimizer, scaler, criteria: dict, device: torch.device) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, temp_targets, spat_targets, cls_labels, mask, _, _ in tqdm(loader, desc="Train"):
        features = features.to(device)
        temp_targets = temp_targets.to(device)
        spat_targets = spat_targets.to(device)
        cls_labels = cls_labels.to(device)
        mask = mask.to(device)
        binary_targets = binary_targets_from_class(cls_labels).to(device)

        optimizer.zero_grad(set_to_none=True)
        mixup_lam, mixup_index = maybe_mixup(features.size(0), device)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            temporal_logits, spatial_pred, cls_logits, binary_logits, pooled = model(
                features,
                src_key_padding_mask=mask,
                mixup_lam=mixup_lam,
                mixup_index=mixup_index,
            )
            cls_loss = criteria["classification"](cls_logits, cls_labels)
            binary_loss = F.binary_cross_entropy_with_logits(binary_logits, binary_targets)
            con_loss = criteria["contrastive"](pooled, cls_labels)
            temporal_loss = F.binary_cross_entropy_with_logits(temporal_logits, temp_targets, reduction="none")
            temporal_loss = temporal_loss.masked_fill(mask, 0.0).sum() / (~mask).sum().clamp_min(1)
            spatial_loss = F.smooth_l1_loss(spatial_pred, spat_targets)
            group_a = cls_loss + binary_loss + con_loss
            group_b = temporal_loss + spatial_loss
            loss = group_a + group_b

        apply_pcgrad_for_two_tasks(optimizer, group_a, group_b, model, scaler)
        preds = torch.argmax(cls_logits.detach(), dim=1)
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)
        total_loss += loss.detach().item() * cls_labels.size(0)

    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


@torch.no_grad()
def validate_v6(model, loader, criteria: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, temp_targets, spat_targets, cls_labels, mask, _, _ in tqdm(loader, desc="Val"):
        features = features.to(device)
        temp_targets = temp_targets.to(device)
        spat_targets = spat_targets.to(device)
        cls_labels = cls_labels.to(device)
        mask = mask.to(device)
        binary_targets = binary_targets_from_class(cls_labels).to(device)

        temporal_logits, spatial_pred, cls_logits, binary_logits, pooled = model(features, src_key_padding_mask=mask)
        cls_loss = criteria["classification"](cls_logits, cls_labels)
        binary_loss = F.binary_cross_entropy_with_logits(binary_logits, binary_targets)
        con_loss = criteria["contrastive"](pooled, cls_labels)
        temporal_loss = F.binary_cross_entropy_with_logits(temporal_logits, temp_targets, reduction="none")
        temporal_loss = temporal_loss.masked_fill(mask, 0.0).sum() / (~mask).sum().clamp_min(1)
        spatial_loss = F.smooth_l1_loss(spatial_pred, spat_targets)
        loss = cls_loss + binary_loss + con_loss + temporal_loss + spatial_loss

        preds = torch.argmax(cls_logits, dim=1)
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)
        total_loss += loss.item() * cls_labels.size(0)

    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}
```

- [ ] **Step 2: Create training runner**

Create `src/traffic_accident/training/runner.py` with this content:

```python
"""High-level training runner for Phase 2."""

from __future__ import annotations

from collections import Counter

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from traffic_accident.config import AccidentConfig
from traffic_accident.data.discovery import resolve_accident_dataset_root, scan_video_paths
from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn
from traffic_accident.data.hdf5_utils import complete_h5_video_ids, ensure_required_groups
from traffic_accident.data.labels import parse_all_labels
from traffic_accident.data.splits import create_video_splits_custom, filter_splits_by_available_ids
from traffic_accident.environment import get_device, seed_everything
from traffic_accident.evaluation.sota import evaluate_sota_pipeline
from traffic_accident.models.multitask import MultiTaskAccidentTransformer
from traffic_accident.training.loops import train_one_epoch_v6, validate_v6
from traffic_accident.training.losses import OHEMFocalLoss, SupConLoss


def build_class_weights(labels, train_ids, device):
    counts = Counter(labels[vid]["crash_type"] for vid in train_ids)
    total = sum(counts.values())
    weights = []
    for class_id in range(5):
        class_count = max(counts.get(class_id, 1), 1)
        weights.append(np.sqrt(total / class_count))
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights / weights.mean()


def build_sampler(labels, train_ids):
    counts = Counter(labels[vid]["crash_type"] for vid in train_ids)
    sample_weights = [1.0 / max(counts[labels[vid]["crash_type"]], 1) for vid in train_ids]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def run_training(config: AccidentConfig) -> None:
    seed_everything(config.seed)
    device = get_device()

    dataset_root = resolve_accident_dataset_root(config.dataset_root, config.kaggle_input_root)
    video_paths = scan_video_paths(dataset_root)
    labels = parse_all_labels(dataset_root, video_paths)
    splits = create_video_splits_custom(labels)

    with h5py.File(config.h5_input_path, "r") as h5f:
        ensure_required_groups(h5f)
        available_ids = complete_h5_video_ids(h5f)
    splits_ready = filter_splits_by_available_ids(splits, available_ids)

    train_dataset = AccidentHDF5Dataset(config.h5_input_path, splits_ready["train"], config.frame_sample_rate, config.max_len, config.sigma)
    val_dataset = AccidentHDF5Dataset(config.h5_input_path, splits_ready["val"], config.frame_sample_rate, config.max_len, config.sigma)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, sampler=build_sampler(labels, splits_ready["train"]), collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MultiTaskAccidentTransformer(num_classes=config.num_classes).to(device)
    class_weights = build_class_weights(labels, splits_ready["train"], device)
    criteria = {
        "classification": OHEMFocalLoss(weight=class_weights),
        "contrastive": SupConLoss(temperature=0.1),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs, eta_min=config.eta_min)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    patience_count = 0

    for epoch in range(config.max_epochs):
        train_metrics = train_one_epoch_v6(model, train_loader, optimizer, scaler, criteria, device)
        val_metrics = validate_v6(model, val_loader, criteria, device)
        scheduler.step()
        print(f"Epoch {epoch + 1:03d} | train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_count = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": best_val_loss}, config.checkpoint_path)
            print(f"[✓] Saved best checkpoint: {config.checkpoint_path}")
        else:
            patience_count += 1
            if patience_count >= config.patience:
                print("[i] Early stopping triggered")
                break

    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    evaluate_sota_pipeline(model, config.h5_input_path, splits_ready["test"], device, tta_steps=config.tta_steps, frame_sample_rate=config.frame_sample_rate, max_len=config.max_len)
```

- [ ] **Step 3: Create training CLI**

Create `src/traffic_accident/cli/train.py` with this content:

```python
"""CLI for Phase 2 training and automatic final evaluation."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none
from traffic_accident.training.runner import run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the ACCIDENT multitask Transformer and evaluate the best checkpoint.")
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--h5", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = AccidentConfig().with_overrides(
        dataset_root=path_or_none(args.dataset_root),
        h5_input_path=path_or_none(args.h5),
        checkpoint_dir=path_or_none(args.checkpoint_dir),
        max_epochs=args.epochs,
        batch_size=args.batch_size,
    )
    run_training(config)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Replace old training script with wrapper**

Replace `src/train.py` with this content:

```python
"""Compatibility wrapper for ACCIDENT multitask training."""

from traffic_accident.cli.train import main


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Verify training CLI help**

Run:

```powershell
$env:PYTHONPATH = "src"; python -m traffic_accident.cli.train --help
```

Expected output contains:

```text
Train the ACCIDENT multitask Transformer and evaluate the best checkpoint.
--dataset-root
--h5
--checkpoint-dir
```

- [ ] **Step 6: Commit Task 8 changes**

```bash
git add src/traffic_accident/training/loops.py src/traffic_accident/training/runner.py src/traffic_accident/cli/train.py src/train.py
git commit -m "refactor: add multitask training runner and cli"
```

---

## Task 9: Implement Evaluation and HDF5 Inspection CLIs

**Files:**
- Create: `src/traffic_accident/evaluation/__init__.py`
- Create: `src/traffic_accident/evaluation/spatial.py`
- Create: `src/traffic_accident/evaluation/sota.py`
- Create: `src/traffic_accident/cli/evaluate.py`
- Create: `src/traffic_accident/cli/inspect_hdf5.py`
- Modify/Create: `src/evaluate.py`

- [ ] **Step 1: Create evaluation package exports**

Create `src/traffic_accident/evaluation/__init__.py` with this content:

```python
"""Evaluation utilities for ACCIDENT multitask predictions."""
```

- [ ] **Step 2: Create spatial helper**

Create `src/traffic_accident/evaluation/spatial.py` with this content:

```python
"""Hybrid spatial localization helper using model output, bboxes, and flow magnitudes."""

from __future__ import annotations


def predict_spatial_location(spatial_pred, bboxes=None, flow_mags=None) -> tuple[float, float]:
    x = float(spatial_pred[0])
    y = float(spatial_pred[1])
    if not bboxes:
        return max(0.0, min(x, 1.0)), max(0.0, min(y, 1.0))

    if flow_mags:
        best_key = max(flow_mags, key=flow_mags.get)
        try:
            box = bboxes[int(best_key)]
            x1, y1, x2, y2 = box
            return (x1 + x2) / 2.0, (y1 + y2) / 2.0
        except (IndexError, ValueError, TypeError):
            pass

    x1, y1, x2, y2 = bboxes[0]
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0
```

- [ ] **Step 3: Create SOTA evaluation helper**

Create `src/traffic_accident/evaluation/sota.py` with this content:

```python
"""Notebook-compatible TTA evaluation."""

from __future__ import annotations

import h5py
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from tqdm import tqdm

from traffic_accident.constants import CLASS_NAMES, OPTIMAL_BINARY_THRESHOLD
from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn


@torch.no_grad()
def evaluate_sota_pipeline(model, h5_path, video_ids, device, tta_steps: int = 3, frame_sample_rate: int = 5, max_len: int = 500):
    dataset = AccidentHDF5Dataset(h5_path, list(video_ids), frame_sample_rate=frame_sample_rate, max_len=max_len)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    model.eval()

    y_true = []
    y_pred = []

    for features, _, _, cls_lbl, mask, _, _ in tqdm(loader, desc="Evaluate"):
        features = features.to(device)
        mask = mask.to(device)
        cls_logits_sum = None
        binary_logits_sum = None

        for _ in range(tta_steps):
            _, _, cls_logits, binary_logits, _ = model(features, src_key_padding_mask=mask)
            cls_logits_sum = cls_logits if cls_logits_sum is None else cls_logits_sum + cls_logits
            binary_logits_sum = binary_logits if binary_logits_sum is None else binary_logits_sum + binary_logits

        cls_logits_avg = cls_logits_sum / tta_steps
        binary_logits_avg = binary_logits_sum / tta_steps
        binary_prob = torch.sigmoid(binary_logits_avg).squeeze(1)
        non_single_pred = torch.argmax(cls_logits_avg[:, :4], dim=1)
        final_pred = torch.where(
            binary_prob > OPTIMAL_BINARY_THRESHOLD,
            torch.full_like(non_single_pred, 4),
            non_single_pred,
        )
        y_true.extend(cls_lbl.tolist())
        y_pred.extend(final_pred.cpu().tolist())

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, labels=list(range(5)), zero_division=0)
    print(report)
    return report


def load_checkpoint_for_evaluation(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state", checkpoint.get("model", checkpoint))
    model.load_state_dict(state)
    return model


def h5_all_feature_ids(h5_path) -> list[str]:
    with h5py.File(h5_path, "r") as h5f:
        return list(h5f["features"].keys())
```

- [ ] **Step 4: Create evaluation CLI**

Create `src/traffic_accident/cli/evaluate.py` with this content:

```python
"""CLI for checkpoint-only evaluation."""

from __future__ import annotations

import argparse

from traffic_accident.config import AccidentConfig, path_or_none
from traffic_accident.environment import get_device, seed_everything
from traffic_accident.evaluation.sota import evaluate_sota_pipeline, h5_all_feature_ids, load_checkpoint_for_evaluation
from traffic_accident.models.multitask import MultiTaskAccidentTransformer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate an ACCIDENT multitask checkpoint with TTA.")
    parser.add_argument("--h5", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tta-steps", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = AccidentConfig().with_overrides(
        h5_input_path=path_or_none(args.h5),
        tta_steps=args.tta_steps,
    )
    seed_everything(config.seed)
    device = get_device()
    model = MultiTaskAccidentTransformer(num_classes=config.num_classes).to(device)
    model = load_checkpoint_for_evaluation(model, args.checkpoint, device)
    video_ids = h5_all_feature_ids(config.h5_input_path)
    evaluate_sota_pipeline(model, config.h5_input_path, video_ids, device, tta_steps=config.tta_steps, frame_sample_rate=config.frame_sample_rate, max_len=config.max_len)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Create HDF5 inspection CLI**

Create `src/traffic_accident/cli/inspect_hdf5.py` with this content:

```python
"""Inspect notebook-compatible ACCIDENT HDF5 feature files."""

from __future__ import annotations

import argparse

import h5py

from traffic_accident.constants import FEATURE_DIM_TOTAL, HDF5_REQUIRED_GROUPS
from traffic_accident.data.hdf5_utils import complete_h5_video_ids, ensure_required_groups


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect an ACCIDENT HDF5 feature file.")
    parser.add_argument("--h5", type=str, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    with h5py.File(args.h5, "r") as h5f:
        ensure_required_groups(h5f)
        print(f"Groups: {list(h5f.keys())}")
        print(f"Required groups: {HDF5_REQUIRED_GROUPS}")
        print(f"Feature dim attr: {h5f.attrs.get('feature_dim')}")
        complete_ids = sorted(complete_h5_video_ids(h5f))
        print(f"Complete videos: {len(complete_ids)}")
        if complete_ids:
            sample_id = complete_ids[0]
            shape = h5f[f"features/{sample_id}"].shape
            print(f"Sample: {sample_id}")
            print(f"Feature shape: {shape}")
            if shape[1] != FEATURE_DIM_TOTAL:
                raise ValueError(f"Feature dim sai: nhận {shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Replace/create top-level evaluation wrapper**

Replace or create `src/evaluate.py` with this content:

```python
"""Compatibility wrapper for ACCIDENT multitask checkpoint evaluation."""

from traffic_accident.cli.evaluate import main


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Verify CLI help output**

Run:

```powershell
$env:PYTHONPATH = "src"; python -m traffic_accident.cli.evaluate --help; python -m traffic_accident.cli.inspect_hdf5 --help
```

Expected output contains:

```text
Evaluate an ACCIDENT multitask checkpoint with TTA.
Inspect an ACCIDENT HDF5 feature file.
```

- [ ] **Step 8: Commit Task 9 changes**

```bash
git add src/traffic_accident/evaluation src/traffic_accident/cli/evaluate.py src/traffic_accident/cli/inspect_hdf5.py src/evaluate.py
git commit -m "refactor: add accident evaluation and inspection cli"
```

---

## Task 10: Update README and Requirements

**Files:**
- Modify: `README.md`
- Modify: `requirements.txt`

- [ ] **Step 1: Replace requirements**

Replace `requirements.txt` with this content:

```text
torch>=2.0.0
torchvision>=0.15.0
opencv-python>=4.8.0
numpy>=1.24.0
pandas>=2.0.0
h5py>=3.10.0
scikit-learn>=1.3.0
tqdm>=4.65.0
matplotlib>=3.7.0
ultralytics>=8.0.0
Pillow>=10.0.0
pytest>=8.0.0
```

- [ ] **Step 2: Replace README with ACCIDENT multitask documentation**

Replace `README.md` with documentation that includes these exact sections and facts:

```markdown
# 🚗 Multitask Traffic Accident Detection on ACCIDENT Benchmark

This project refactors the notebook `multitask-traffic-accident-detection.ipynb` into a modular Python package under `src/traffic_accident/`.

## Overview

The pipeline detects traffic accidents with three multitask outputs:

- **When:** temporal accident localization over sampled frames.
- **Where:** normalized spatial accident location `[x, y]`.
- **What:** 5-class crash type classification: Head-on, Rear-end, T-bone, Sideswipe, Single.

## Feature Pipeline

Each sampled frame is represented by a 1538-dimensional vector:

- RGB DINOv2 ViT-B/14 feature: 768 dimensions.
- Local optical-flow DINOv2 feature: 768 dimensions.
- Physical dynamics: OSD and ARD, 2 dimensions.

Features are stored in HDF5 with groups:

- `features/{video_id}`
- `physical_dynamics/{video_id}`
- `bboxes/{video_id}`
- `flow_mags/{video_id}`
- `metadata/{video_id}`

## Commands

Inspect an existing HDF5 feature file:

```bash
PYTHONPATH=src python -m traffic_accident.cli.inspect_hdf5 --h5 features/accident_features_dinov2_with_osd_ard_v1.h5
```

Extract features:

```bash
PYTHONPATH=src python -m traffic_accident.cli.extract_features \
  --dataset-root /path/to/accident \
  --output-h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5
```

Train and automatically evaluate the best checkpoint:

```bash
PYTHONPATH=src python -m traffic_accident.cli.train \
  --dataset-root /path/to/accident \
  --h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5
```

Evaluate an existing checkpoint:

```bash
PYTHONPATH=src python -m traffic_accident.cli.evaluate \
  --h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5 \
  --checkpoint /path/to/sota_pcgrad_osd_ard_model.pth
```

## Kaggle and Local Configuration

On Kaggle, defaults follow the notebook paths under `/kaggle/input` and `/kaggle/working`.

Locally, pass paths through CLI arguments or environment variables:

```bash
export ACCIDENT_H5_INPUT_PATH=/path/to/features.h5
export ACCIDENT_H5_OUTPUT_PATH=/path/to/features.h5
export ACCIDENT_CKPT_DIR=/path/to/checkpoints
```

## Verification

Local smoke checks:

```bash
PYTHONPATH=src python -m compileall src
PYTHONPATH=src pytest -v
```

Full extraction and training require the ACCIDENT dataset and a GPU environment.
```

Keep the existing visual asset links only if the referenced files still exist and the captions do not claim the old CCD/ResNet method.

- [ ] **Step 3: Run documentation dependency sanity check**

Run:

```powershell
python -m pip check
```

Expected output when the environment is consistent:

```text
No broken requirements found.
```

If the current environment does not have all packages installed, record the missing packages in the task output and continue to the compile/test verification after installation is performed by the user.

- [ ] **Step 4: Commit Task 10 changes**

```bash
git add README.md requirements.txt
git commit -m "docs: document accident multitask pipeline"
```

---

## Task 11: Run Final Structural Verification

**Files:**
- Read-only verification over `src/`, `tests/`, `README.md`, and `requirements.txt`.

- [ ] **Step 1: Compile all source files**

Run:

```powershell
$env:PYTHONPATH = "src"; python -m compileall src
```

Expected output contains successful compilation lines and exits with code `0`.

- [ ] **Step 2: Run all tests**

Run:

```powershell
$env:PYTHONPATH = "src"; pytest -v
```

Expected output contains:

```text
passed
```

The exact number of passing tests should match the tests created in Tasks 1, 3, and 6.

- [ ] **Step 3: Verify CLIs expose expected help text**

Run:

```powershell
$env:PYTHONPATH = "src"; python -m traffic_accident.cli.extract_features --help; python -m traffic_accident.cli.train --help; python -m traffic_accident.cli.evaluate --help; python -m traffic_accident.cli.inspect_hdf5 --help
```

Expected output contains:

```text
Extract ACCIDENT DINOv2 + local-flow + OSD/ARD features into HDF5.
Train the ACCIDENT multitask Transformer and evaluate the best checkpoint.
Evaluate an ACCIDENT multitask checkpoint with TTA.
Inspect an ACCIDENT HDF5 feature file.
```

- [ ] **Step 4: Verify import-light behavior with torch hub blocked**

Run:

```powershell
$env:PYTHONPATH = "src"; python -c "import torch; torch.hub.load=lambda *a, **k: (_ for _ in ()).throw(RuntimeError('hub blocked')); import traffic_accident.config; import traffic_accident.data.discovery; import traffic_accident.models.multitask; print('import-light ok')"
```

Expected output:

```text
import-light ok
```

- [ ] **Step 5: Inspect an HDF5 file if one exists locally**

If `features/accident_features_dinov2_with_osd_ard_v1.h5` exists, run:

```powershell
$env:PYTHONPATH = "src"; python -m traffic_accident.cli.inspect_hdf5 --h5 features/accident_features_dinov2_with_osd_ard_v1.h5
```

Expected output contains:

```text
Groups:
Complete videos:
Feature shape:
```

If the file is absent, record this verification as skipped because full HDF5 artifacts are outside the repository scope.

- [ ] **Step 6: Review git diff for accidental data/notebook edits**

Run:

```powershell
git diff --name-only
```

Expected changed paths are limited to:

```text
README.md
requirements.txt
src/...
tests/...
docs/superpowers/plans/2026-06-01-multitask-traffic-accident-refactor.md
```

No changes should appear under:

```text
multitask-traffic-accident-detection.ipynb
features/
videos/
visualize/
```

- [ ] **Step 7: Commit final verification adjustments if needed**

If the previous tasks were committed individually and no final fixes were needed, skip this commit. If final verification required code changes, commit them with:

```bash
git add README.md requirements.txt src tests
git commit -m "test: verify accident multitask refactor"
```

---

## Self-Review

### Spec Coverage

- Approved dual Kaggle/local support is covered by Task 1 config, Task 2 discovery, and CLI overrides in Tasks 5, 8, and 9.
- Replacing old `src/` method is covered by compatibility replacement steps in Tasks 1, 3, 5, 6, 8, and 9.
- Preserving notebook, `features/`, `videos/`, `docs/`, and `visualize/` is covered by the preserve list and Task 11 diff verification.
- HDF5 layout and completion checks are covered by Tasks 2, 3, 5, and 9.
- YOLOv5s, DINOv2, local optical flow, OSD, and ARD feature extraction are covered by Tasks 4 and 5.
- Multitask model architecture is covered by Task 6.
- OHEM focal loss, supervised contrastive loss, uncertainty container, PCGrad, AMP, weighted sampling, cosine scheduler, early stopping, and final checkpoint reload/evaluation are covered by Tasks 7 and 8.
- TTA evaluation and binary threshold rule are covered by Task 9.
- README and requirements updates are covered by Task 10.
- Structural verification is covered by Task 11.

### Placeholder Scan

This plan avoids unresolved markers and names every file that will be created, modified, tested, or preserved. Code steps provide concrete file contents or exact implementation snippets. Verification steps include exact commands and expected outputs.

### Type and Signature Consistency

- `AccidentConfig` fields used by CLI and runner are defined in Task 1.
- `AccidentHDF5Dataset` output order is consumed consistently by training and evaluation loops.
- `MultiTaskAccidentTransformer.forward` returns `(temporal_logits, spatial_pred, cls_logits, binary_logits, pooled)` consistently across Tasks 6, 8, and 9.
- Feature extraction returns `(features, all_bboxes, all_flow_mags, img_w, img_h, physical_features)` consistently across Tasks 4 and 5.
