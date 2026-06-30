# 🚗 Multitask Traffic Accident Detection on ACCIDENT Benchmark

This project refactors the notebook [multitask-traffic-accident-detection.ipynb](multitask-traffic-accident-detection.ipynb) into a modular Python package under [src/traffic_accident/](src/traffic_accident/).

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

Feature extraction follows the notebook logic:

1. Sample every 5th video frame and resize width to 640 while preserving aspect ratio.
2. Detect vehicles with YOLOv5s for COCO classes car, motorcycle, bus, and truck.
3. Extract RGB semantic features using DINOv2 ViT-B/14.
4. Compute Farneback optical flow only inside detected vehicle masks and extract DINOv2 features from the flow visualization.
5. Compute physical dynamics features:
   - **OSD:** object-size difference from total detected-box area changes.
   - **ARD:** aspect-ratio difference from mean detected-box aspect-ratio changes.
6. Concatenate `[rgb_768, flow_768, osd_1, ard_1]` into `[T, 1538]` float32 features.

Features are stored in HDF5 with groups:

- `features/{video_id}`
- `physical_dynamics/{video_id}`
- `bboxes/{video_id}`
- `flow_mags/{video_id}`
- `metadata/{video_id}`

## Model

The model is a multitask Transformer pipeline with:

- Cross-attention fusion between local-flow and RGB DINOv2 features.
- BiGRU temporal modeling.
- Sinusoidal positional encoding.
- Transformer encoder layers.
- Temporal, spatial, 5-class crash-type, and binary single-vs-non-single heads.

Training uses the notebook's main techniques: DropFrame, optional manifold mixup, OHEM focal loss, supervised contrastive loss, PCGrad, AMP, weighted sampling, cosine scheduling, early stopping, and final best-checkpoint evaluation.

## Experimental Results

Ablation on the ACCIDENT test set shows that adding imbalance handling, PCGrad, and physical dynamics steadily improves accident recognition performance:

| Model | Architecture configuration | Accuracy | Macro F1 |
|-------|-----------------------------|----------|----------|
| Baseline | DINOv2 + Cross-Attention (RGB & Flow) | ~72.00% | 0.68 |
| + Imbalance | Baseline + OHEM + SupCon | 75.14% | 0.73 |
| + PCGrad | Baseline + Imbalance + PCGrad | 77.08% | 0.75 |
| **Ours** | **+ PCGrad + Physical Dynamics (OSD & ARD)** | **78.18%** | **0.78** |

The final model improves over the baseline by **+6.18 percentage points in accuracy** and **+0.10 Macro F1**, indicating that physical dynamics features help the model distinguish accident patterns beyond RGB and optical-flow representations alone.

## Project Structure

```text
src/
├── traffic_accident/
│   ├── config.py
│   ├── constants.py
│   ├── environment.py
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── cli/
├── extract_features.py
├── train.py
└── evaluate.py
```

The top-level [src/extract_features.py](src/extract_features.py), [src/train.py](src/train.py), and [src/evaluate.py](src/evaluate.py) files are compatibility wrappers for the modular CLIs.

## Installation

```bash
pip install -r requirements.txt
```

DINOv2 and YOLOv5 are loaded lazily through `torch.hub` only when feature extraction is executed.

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

On Windows PowerShell:

```powershell
$env:PYTHONPATH = "src"
$env:ACCIDENT_H5_INPUT_PATH = "D:/path/to/features.h5"
$env:ACCIDENT_H5_OUTPUT_PATH = "D:/path/to/features.h5"
$env:ACCIDENT_CKPT_DIR = "D:/path/to/checkpoints"
```

## Verification

Local smoke checks:

```bash
PYTHONPATH=src python -m compileall src
PYTHONPATH=src pytest -v
```

Full extraction and training require the ACCIDENT dataset and a GPU environment.

## Local-only Assets

The repository does not track `videos/` or `visualize/` anymore. Those folders were tied to old local/sample assets and are ignored to avoid confusion with the current ACCIDENT Benchmark workflow. Keep raw ACCIDENT videos, generated visualizations, HDF5 feature files, and checkpoints outside Git or under ignored local paths.

---

Made with ❤️ for **ĐAĐN — Artificial Intelligence** course project.
