# 🚗 Traffic Accident Detection using Transformer

<div align="center">

![Pipeline](visualize/assets/pipeline.gif)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![WandB](https://img.shields.io/badge/Weights_&_Biases-FFBE00?logo=wandb)](https://wandb.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A reproduction of **Method 4** from the paper:  
> *"Surveillance Video-Based Traffic Accident Detection Using Transformer Architecture"* (2025)

</div>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Demo](#-demo)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Results](#-results)

---

## 🔍 Overview

This project implements a **Transformer-based accident detection system** that classifies dashcam / CCTV videos as `ACCIDENT` or `NORMAL`.

**Key components:**
- **Dual-stream feature extraction**: ResNet-50 extracts spatial (RGB) and motion (Dense Optical Flow) features
- **Feature concatenation**: RGB (2048-d) + Flow (2048-d) → 4096-d per frame
- **Transformer Encoder**: 3 layers, 8 heads with sinusoidal positional encoding
- **Masked mean pooling**: handles variable-length video sequences
- **Dataset**: [Car Crash Dataset (CCD)](https://github.com/Cogito2012/CarCrashDataset) — 3000 normal + 1500 accident videos

---

## 🎬 Demo

### Optical Flow Visualization
> Side-by-side comparison: RGB frame (left) vs Dense Optical Flow HSV (right)

![Optical Flow](visualize/assets/optical_flow.gif)

### Inference Demo
> Model prediction overlay with confidence score

![Inference Demo](visualize/assets/inference_demo.gif)

### Training Curves
> Loss and Accuracy animated across epochs

![Training Curves](visualize/assets/training_curves.gif)

---

## 🏗 Architecture

```
Video Input
    │
    ▼
Frame Sampling (every 5th frame)
    │
    ├──────────────────────┐
    ▼                      ▼
ResNet-50 (RGB)     ResNet-50 (Optical Flow)
(2048-d / frame)    (2048-d / frame)
    │                      │
    └──────────┬───────────┘
               ▼
        Concatenate → [T × 4096]
               │
               ▼
     Linear Projection → [T × 512]
               │
               ▼
    Positional Encoding (Sinusoidal)
               │
               ▼
    Transformer Encoder (3 layers, 8 heads)
               │
               ▼
      Masked Mean Pooling → [512]
               │
               ▼
      Linear Classifier → [2]
               │
               ▼
    ACCIDENT / NORMAL
```

---

## 📦 Dataset

**Car Crash Dataset (CCD)**
| Split | Normal | Accident | Total |
|-------|--------|----------|-------|
| Train | ~2,363 | ~1,181   | ~3,544 |
| Val   | ~338   | ~169     | ~507  |
| Test  | ~300   | ~150     | ~450  |

Pre-extracted features (`.npy`) are stored per video as `[T × 4096]` tensors.  
> ⚠️ Raw videos and `.npy` features are **not included** in this repo (too large). See [Getting Started](#-getting-started) for setup.

---

## 📁 Project Structure

```
ĐAĐN_TTNT/
│
├── src/
│   ├── config.py            # All hyperparameters & paths
│   ├── extract_features.py  # ResNet50 RGB + Dense Optical Flow extraction
│   ├── dataset.py           # CarCrashDataset, collate_fn, DataLoaders
│   ├── model.py             # PositionalEncoding + AccidentDetector
│   └── train.py             # Training / eval / test loop + WandB logging
│
├── visualize/
│   ├── 01_pipeline_animation.py     # GIF: system pipeline
│   ├── 02_optical_flow_demo.py      # GIF: optical flow side-by-side
│   ├── 03_training_curves_animation.py  # GIF: training curves from WandB
│   ├── 04_inference_demo.py         # GIF: inference with label overlay
│   └── assets/                      # Output GIFs (used in README)
│
├── videos/
│   ├── accident/            # Sample accident videos for visualization
│   └── normal/              # Sample normal videos for visualization
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone & Install

```bash
git clone https://github.com/<your-github-username>/traffic-accident-detection-transformer.git
cd traffic-accident-detection-transformer
pip install -r requirements.txt
```

### 2. Prepare Dataset

Download [CCD dataset](https://github.com/Cogito2012/CarCrashDataset) and set the `DATA_DIR` environment variable (recommended) or edit `src/config.py`:

```bash
# Option A — environment variable (no code change needed)
export DATA_DIR="/path/to/CCD"

# Option B — edit src/config.py directly
DATA_DIR = "/path/to/CCD"   # Root folder containing accident/ and normal/
```

### 3. Extract Features (run once)

```bash
python src/extract_features.py
```

This creates `.npy` files in `DATA_DIR/features/accident/` and `DATA_DIR/features/normal/`.

### 4. Train

```bash
# Login to WandB first
wandb login

python src/train.py
```

Training automatically resumes from the latest checkpoint if one exists.

### 5. Generate Visualizations

```bash
# Pipeline animation
python visualize/01_pipeline_animation.py

# Optical flow demo (uses sample videos in videos/)
python visualize/02_optical_flow_demo.py

# Training curves (fetches data from WandB automatically)
python visualize/03_training_curves_animation.py

# Inference demo
python visualize/04_inference_demo.py
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Test Accuracy | *TBD after training* |
| Test Loss | *TBD after training* |
| Best Val Accuracy | *TBD after training* |

> Training logs are available on [WandB](https://wandb.ai/DADN_AI/DADN-TAD-paper-reproduction).
> ⚠️ Make sure the WandB project is set to **Public** (Project Settings → Privacy) before sharing this link.

---

## ⚙️ Hyperparameters

| Parameter | Value |
|-----------|-------|
| Feature dim (input) | 4096 (RGB 2048 + Flow 2048) |
| d_model | 512 |
| Attention heads | 8 |
| Encoder layers | 3 |
| FFN dim | 2048 |
| Dropout | 0.1 |
| Learning rate | 1e-5 |
| Batch size | 4 |
| Epochs | 20 |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Loss | CrossEntropyLoss (weighted 1:2) |

---

## 📄 Reference

```bibtex
@article{trafficaccident2025,
  title   = {Surveillance Video-Based Traffic Accident Detection Using Transformer Architecture},
  year    = {2025},
  url     = {https://arxiv.org/abs/2512.11350}
}
```

---

<div align="center">
Made with ❤️ for <strong>ĐAĐN — Artificial Intelligence</strong> course project
</div>
