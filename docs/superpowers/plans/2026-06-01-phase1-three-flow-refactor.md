# Phase 1 Three-Flow Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor Phase 1 in `latest.ipynb` so feature extraction directly produces per-frame vectors shaped `[T, 1538]` from RGB DINOv2, local optical-flow DINOv2, and OSD/ARD physical dynamics.

**Architecture:** Keep the notebook-based Colab workflow, but split Phase 1 into small helper functions that match the three described flows. YOLOv5s detections are computed once, reused for local optical-flow masking and OSD/ARD, then all features are concatenated before writing to HDF5.

**Tech Stack:** Python, Jupyter Notebook, OpenCV, NumPy, PyTorch, torchvision transforms, DINOv2 via `torch.hub`, YOLOv5s via `torch.hub`, h5py.

---

## File Structure

- Modify: `latest.ipynb`
  - Replace Phase 1 Cell 5 with modular helpers:
    - `sample_video_frames`
    - `load_feature_extractors`
    - `load_yolo_model`
    - `detect_vehicle_bboxes`
    - `compute_local_optical_flow_fast`
    - `compute_physical_dynamics_features`
    - `extract_dinov2_features`
    - `extract_video_features`
  - Update Phase 1 runner Cell 6 to write a new direct 1538-d HDF5 file and validate feature dimension before saving.
  - Replace the old Cell 8 HDF5-upgrade code with a small verification cell because OSD/ARD are now generated in Phase 1.

### Task 1: Replace Phase 1 extraction code with modular three-flow pipeline

**Files:**
- Modify: `latest.ipynb`, code cell under `## CELL 5: PHASE 1 - TRÍCH XUẤT ĐẶC TRƯNG NGOẠI TUYẾN`

- [ ] **Step 1: Replace Cell 5 source**

Use `NotebookEdit` to replace the Cell 5 code cell with complete code that exposes the following behavior:

```python
FRAME_SAMPLE_RATE = 5
IMG_SIZE = 224
YOLO_CONF_THRESH = 0.3
YOLO_BATCH_SIZE = 16
DINO_BATCH_SIZE = 32
FEATURE_DIM_RGB = 768
FEATURE_DIM_FLOW = 768
FEATURE_DIM_PHYSICAL = 2
FEATURE_DIM_TOTAL = FEATURE_DIM_RGB + FEATURE_DIM_FLOW + FEATURE_DIM_PHYSICAL
```

The new `extract_video_features(video_path, yolo_model, dinov2_model)` must return:

```python
features, all_bboxes, all_flow_mags, img_w, img_h, physical_features
```

where:

```python
features.shape == (T, 1538)
physical_features.shape == (T, 2)
```

- [ ] **Step 2: Ensure OSD/ARD logic matches the old Cell 8**

Implement `compute_physical_dynamics_features(all_bboxes, num_frames)` using the old logic:

```python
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
physical_features = np.concatenate([osd_norm, ard_norm], axis=1).astype(np.float32)
```

- [ ] **Step 3: Add explicit feature-dimension guard**

At the end of `extract_video_features`, assert the output dimension before returning:

```python
if features.shape[1] != FEATURE_DIM_TOTAL:
    raise ValueError(f"Feature dim sai: nhận {features.shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")
```

### Task 2: Update Phase 1 HDF5 runner

**Files:**
- Modify: `latest.ipynb`, code cell under `## CELL 6: CHẠY PHASE 1`

- [ ] **Step 1: Rename output HDF5 path**

Set direct Phase 1 output to a new file name:

```python
H5_SAVE_PATH_V3 = "/kaggle/input/datasets/hluo00810/dadn-features/accident_features_dinov2_with_osd_ard_v1.h5"
```

This avoids confusing the old 1536-d file and the previous post-processed `_with_osd_ard_v1.h5` file.

- [ ] **Step 2: Save features only when dimension is 1538**

Before `create_dataset(f'features/{vid}', ...)`, validate:

```python
if features.shape[1] != FEATURE_DIM_TOTAL:
    raise ValueError(f"{vid}: feature dim sai {features.shape[1]}, kỳ vọng {FEATURE_DIM_TOTAL}")
```

- [ ] **Step 3: Store optional physical dynamics stream separately**

In addition to concatenated `features`, save physical features for inspection:

```python
h5f.create_dataset(f'physical_dynamics/{vid}', data=physical_features, compression='gzip')
```

This does not change Phase 2 input because Phase 2 still reads `features/{vid}`.

### Task 3: Remove obsolete HDF5 upgrade workflow

**Files:**
- Modify: `latest.ipynb`, old code cell titled `CELL BỔ TRỢ (V3): TÍCH HỢP OSD & ARD TỪ BBOXES`

- [ ] **Step 1: Replace old upgrade cell**

Replace it with a verification-only cell:

```python
# ====================================================================
# CELL 8A: KIỂM TRA HDF5 1538-D SAU PHASE 1
# ====================================================================
import h5py

H5_LOCAL_PATH = "/kaggle/input/datasets/hluo00810/dadn-features/accident_features_dinov2_with_osd_ard_v1.h5"

with h5py.File(H5_LOCAL_PATH, 'r') as h5f:
    sample_vid = next(iter(h5f['features'].keys()))
    sample_features = h5f[f'features/{sample_vid}'][()]
    print(f"Video mẫu: {sample_vid}")
    print(f"Feature shape: {sample_features.shape}")
    print(f"Kỳ vọng: [T, {FEATURE_DIM_TOTAL}]")
    assert sample_features.shape[1] == FEATURE_DIM_TOTAL
    if 'physical_dynamics' in h5f and sample_vid in h5f['physical_dynamics']:
        print(f"Physical dynamics shape: {h5f[f'physical_dynamics/{sample_vid}'].shape}")

print("[✓] HDF5 đã lưu trực tiếp đặc trưng 3 luồng 1538-d từ Phase 1.")
```

### Task 4: Point training cells to the new HDF5 file

**Files:**
- Modify: `latest.ipynb`, training setup cells that assign `H5_SAVE_PATH`, `H5_LOCAL_PATH`, or `h5_path`

- [ ] **Step 1: Replace old file path**

Replace occurrences of:

```python
/kaggle/input/datasets/hluo00810/dadn-features/accident_features_dinov2_with_osd_ard_v1.h5
```

with:

```python
/kaggle/input/datasets/hluo00810/dadn-features/accident_features_dinov2_with_osd_ard_v1.h5
```

- [ ] **Step 2: Keep model input dimension unchanged**

Do not change `MultiTaskAccidentTransformer(input_dim=1538)` or the `CrossAttentionFusion` split logic because the feature layout remains:

```python
rgb = x[:, :, :768]
flow = x[:, :, 768:1536]
osd = x[:, :, 1536:1537]
ard = x[:, :, 1537:]
```

### Task 5: Validate notebook structure

**Files:**
- Read: `latest.ipynb`

- [ ] **Step 1: Parse notebook JSON**

Run:

```powershell
python -c "import json; json.load(open('latest.ipynb', encoding='utf-8')); print('OK')"
```

Expected output:

```text
OK
```

- [ ] **Step 2: Verify key strings exist**

Run a Python check that confirms:

```python
FEATURE_DIM_TOTAL = FEATURE_DIM_RGB + FEATURE_DIM_FLOW + FEATURE_DIM_PHYSICAL
compute_physical_dynamics_features
physical_dynamics
accident_features_dinov2_with_osd_ard_v1.h5
```

Expected output:

```text
OK
```

### Task 6: Review and report

**Files:**
- Inspect: `latest.ipynb`

- [ ] **Step 1: Review the diff**

Run:

```powershell
git diff -- latest.ipynb
```

Expected: Cell 5 is modularized, Cell 6 writes direct 1538-d features, old upgrade cell is replaced, and training paths point to the new HDF5 file.

- [ ] **Step 2: Report limitations**

State that local structural validation was run, but full Phase 1 extraction cannot be run locally because the notebook depends on Google Colab Drive, Kaggle dataset paths, DINOv2 hub weights, and YOLOv5s runtime.

---

## Self-Review

- Spec coverage: The plan covers the three flows, direct `[T,1538]` features, HDF5 outputs, preserving bboxes/flow_mags/metadata, and removing the old post-processing upgrade step.
- Placeholder scan: No placeholders remain.
- Type consistency: `FEATURE_DIM_TOTAL` is consistently `1538`; `extract_video_features` returns `physical_features`; Phase 2 model split remains `768 + 768 + 1 + 1`.
