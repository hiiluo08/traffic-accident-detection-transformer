# Multitask Traffic Accident Detection Refactor Design

Date: 2026-06-01

## Context

The current project code in `src/` implements the older CCD/ResNet-50 dual-stream method. The notebook `multitask-traffic-accident-detection.ipynb` now contains the intended implementation for the ACCIDENT Benchmark pipeline:

- YOLOv5s vehicle detection.
- DINOv2 ViT-B/14 RGB semantic features.
- Local optical-flow features inside detected vehicle masks.
- Physical dynamics features: OSD and ARD.
- HDF5 feature storage with 1538-dimensional frame features.
- Multi-task Transformer with temporal, spatial, 5-class crash-type, and binary heads.
- OHEM Focal Loss, supervised contrastive loss, uncertainty weighting, manifold mixup, PCGrad, AMP, early stopping, and TTA evaluation.

The refactor should preserve the notebook logic while moving it into maintainable Python folders and files.

## Decisions Approved

- Environment target: dual Kaggle/local support.
- Replacement scope: replace old `src/` method and update `README.md` plus `requirements.txt`.
- Preserve out-of-scope folders/artifacts: `features/`, `videos/`, `docs/`, and `visualize/` are not deleted as part of this refactor.
- Refactor style: modular package organized by phase/domain.

## Goals

1. Replace the old Method 4 CCD/ResNet implementation in `src/` with the notebook's new multitask ACCIDENT pipeline.
2. Keep the computational logic equivalent to the notebook.
3. Support both Kaggle paths and local paths via config, environment variables, and CLI arguments.
4. Provide independent entrypoints for feature extraction, training, evaluation, and HDF5 inspection.
5. Make imports lightweight: importing modules must not download/load DINOv2 or YOLO unless the Phase 1 extraction path is executed.

## Non-Goals

- Do not rewrite or delete the notebook.
- Do not delete large data artifacts under `features/`.
- Do not refactor visualization scripts under `visualize/` in this scope.
- Do not run full training or full feature extraction locally as verification, because those require large datasets and GPU/Kaggle resources.

## Proposed File Structure

```text
src/
├── traffic_accident/
│   ├── __init__.py
│   ├── config.py
│   ├── constants.py
│   ├── environment.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── discovery.py
│   │   ├── labels.py
│   │   ├── splits.py
│   │   ├── hdf5_dataset.py
│   │   └── hdf5_utils.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── extractors.py
│   │   ├── video.py
│   │   ├── optical_flow.py
│   │   ├── physical.py
│   │   ├── pipeline.py
│   │   └── writer.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── components.py
│   │   ├── fusion.py
│   │   └── multitask.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── losses.py
│   │   ├── pcgrad.py
│   │   ├── loops.py
│   │   └── runner.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── spatial.py
│   │   └── sota.py
│   │
│   └── cli/
│       ├── __init__.py
│       ├── extract_features.py
│       ├── train.py
│       ├── evaluate.py
│       └── inspect_hdf5.py
│
├── extract_features.py
├── train.py
└── evaluate.py
```

The top-level `src/*.py` files are compatibility wrappers that delegate to `traffic_accident.cli.*`.

## Module Responsibilities

### `config.py`

Defines an `AccidentConfig` dataclass for paths and hyperparameters. Defaults preserve the notebook values while allowing overrides through CLI arguments or environment variables.

Key values:

- `FRAME_SAMPLE_RATE = 5`
- `IMG_SIZE = 224`
- `YOLO_CONF_THRESH = 0.3`
- `YOLO_BATCH_SIZE = 16`
- `DINO_BATCH_SIZE = 32`
- `FEATURE_DIM_RGB = 768`
- `FEATURE_DIM_FLOW = 768`
- `FEATURE_DIM_PHYSICAL = 2`
- `FEATURE_DIM_TOTAL = 1538`
- `MAX_LEN = 500`
- `BATCH_SIZE = 32`
- `BASE_LR = 1e-4`
- `WEIGHT_DECAY = 1e-3`
- `ETA_MIN = 1e-6`
- `MAX_EPOCHS = 30`
- `PATIENCE = 6`
- `TTA_STEPS = 3`
- `OPTIMAL_BINARY_THRESHOLD = 0.20`

### `environment.py`

Provides:

- `seed_everything(seed=42)` matching the notebook's reproducibility setup.
- `get_device()` returning a PyTorch device.
- Kaggle/local environment detection helpers.

### `data.discovery`

Provides:

- `resolve_accident_dataset_root()` with Kaggle-first discovery and local override support.
- MP4 scanning to produce `{video_id: path}`.

### `data.labels`

Parses `metadata-real.csv` and `metadata-synthetic.csv`.

For each valid video:

- `peak_frame`
- normalized `bbox_x`, `bbox_y`
- `crash_type`
- `crash_type_str`
- `is_synthetic`

Crash type mapping:

- `head-on -> 0`
- `rear-end -> 1`
- `t-bone -> 2`
- `sideswipe -> 3`
- all other/single types -> `4`

### `data.splits`

Creates stratified train/validation/test splits using the notebook ratios:

- train: 70%
- validation: 15%
- test: 15%

### `features` package

Implements Phase 1 exactly as the notebook's three-flow extraction pipeline:

1. Sample frames every 5 frames and resize width to 640.
2. Detect vehicle boxes using YOLOv5s with classes `[2, 3, 5, 7]`.
3. Extract 768-dimensional DINOv2 features from RGB frames.
4. Compute local Farneback optical flow inside YOLO vehicle boxes and extract 768-dimensional DINOv2 features from the flow visualization images.
5. Compute physical dynamics features:
   - `Area_t = sum(width * height)` across detected boxes.
   - `AR_t = mean(width / max(height, 1e-6))` across detected boxes.
   - `OSD_t = Area_t - Area_{t-1}`.
   - `ARD_t = AR_t - AR_{t-1}`.
   - Normalize OSD and ARD independently by max absolute value plus epsilon.
6. Concatenate `[rgb_768, flow_768, osd_1, ard_1]` into `[T, 1538]` float32 features.

### HDF5 writer

Writes the same layout as the notebook:

```text
attrs:
  feature_dim = 1538
  feature_layout = "rgb_dinov2_768 + flow_dinov2_768 + osd_1 + ard_1"
  frame_sample_rate = 5

groups:
  features/{video_id}
  physical_dynamics/{video_id}
  bboxes/{video_id}
  flow_mags/{video_id}
  metadata/{video_id}/peak_frame
  metadata/{video_id}/bbox_x
  metadata/{video_id}/bbox_y
  metadata/{video_id}/crash_type
  metadata/{video_id}/is_synthetic
```

A video is considered complete only if all required groups contain that video ID. Existing incomplete datasets are recreated safely.

### `data.hdf5_dataset`

Implements `AccidentHDF5Dataset` and `collate_fn` from the notebook:

- Load `features/{video_id}` as `float32`.
- Convert original `peak_frame` to sampled-frame index via integer division by `frame_sample_rate`.
- Crop around the peak if sequence length exceeds `max_len=500`.
- Build temporal Gaussian target with `sigma=2.0`.
- Build spatial target `[bbox_x, bbox_y]` clamped to `[0, 1]`.
- Pad features to `max_len` and build a boolean padding mask.
- Return `(features, temporal_target, spatial_target, class_label, mask, video_id, start_idx)`.

### `models` package

Implements the notebook model:

- `GaussianNoise(std=0.05)`.
- Sinusoidal `PositionalEncoding` with dropout.
- `TemporalAttentionPooling`.
- `CrossAttentionFusion`:
  - split input `[T,1538]` into RGB `[768]`, flow `[768]`, OSD `[1]`, ARD `[1]`.
  - cross-attention query from normalized flow, key/value from normalized RGB.
  - concatenate RGB, flow, attention output, OSD, ARD into 2306 dimensions.
  - project to `d_model=512`.
- `MultiTaskAccidentTransformer`:
  - Gaussian noise.
  - DropFrame during training with 80% keep probability over valid frames.
  - Cross-attention fusion.
  - bidirectional GRU.
  - positional encoding.
  - three norm-first GELU Transformer encoder layers.
  - temporal head, spatial head, 5-class crash-type head, binary single-vs-non-single head.
  - manifold mixup on pooled features during training.

Model output order remains:

```text
temporal_logits, spatial_pred, cls_logits, binary_logits, pooled
```

### `training` package

Implements:

- `OHEMFocalLoss` with class weights, gamma `2.0`, label smoothing `0.05`, keep ratio `0.7`.
- `SupConLoss` with temperature `0.1`.
- `HierarchicalSupConLoss` with learnable uncertainty `log_vars` for five losses.
- Two loss groups for PCGrad:
  - Group A: crash class, binary, supervised contrastive.
  - Group B: temporal localization, spatial localization.
- `apply_pcgrad_for_two_tasks(...)` matching the notebook's gradient surgery.
- `train_one_epoch_v6(...)` with AMP, manifold mixup probability `0.5`, PCGrad, running accuracy.
- `validate_v6(...)` with validation loss and accuracy.
- Training runner:
  - safe HDF5 split filtering.
  - `WeightedRandomSampler` based on inverse class frequency.
  - class weights using the notebook square-root formula.
  - `AdamW` optimizer with separate criterion parameter group.
  - `CosineAnnealingLR`.
  - best checkpoint saved by validation loss.
  - early stopping after `PATIENCE=6` stagnant epochs.
  - after training, reload best checkpoint and evaluate the test set, matching the updated notebook.

### `evaluation` package

Implements:

- `load_h5_json_dataset(...)` supporting bytes, str, NumPy scalar, and ndarray scalar HDF5 JSON values.
- `predict_spatial_location(...)` hybrid bbox/flow magnitude localization helper.
- `evaluate_sota_pipeline(...)`:
  - TTA with `TTA_STEPS=3`.
  - average class and binary logits.
  - binary threshold `0.20`.
  - final prediction rule: predict class `4` if binary probability exceeds threshold; otherwise argmax over classes `0..3`.
  - print `classification_report` with class names `Head-on`, `Rear-end`, `T-bone`, `Sideswipe`, `Single`.

## CLI Design

### HDF5 inspection

```bash
python -m traffic_accident.cli.inspect_hdf5 --h5 features/accident_features_dinov2_with_osd_ard_v1.h5
```

Checks root groups, a sample video, feature shape, and expected feature dimension.

### Phase 1 extraction

```bash
python -m traffic_accident.cli.extract_features \
  --dataset-root /path/to/accident \
  --output-h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5
```

Runs dataset discovery, label parsing, and three-flow HDF5 extraction.

### Training and automatic final evaluation

```bash
python -m traffic_accident.cli.train \
  --dataset-root /path/to/accident \
  --h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5
```

Runs the notebook's Phase 2 training flow and final test evaluation after reloading the best checkpoint.

### Checkpoint-only evaluation

```bash
python -m traffic_accident.cli.evaluate \
  --h5 /path/to/accident_features_dinov2_with_osd_ard_v1.h5 \
  --checkpoint /path/to/sota_pcgrad_osd_ard_model.pth
```

Evaluates an existing checkpoint with TTA.

## Error Handling and Guardrails

- Missing dataset root raises a clear `FileNotFoundError` with Kaggle/local guidance.
- Missing HDF5 groups raise a clear `KeyError` listing missing groups.
- Feature dimension mismatch raises `ValueError` with actual and expected dimensions.
- Short videos with fewer than two sampled frames are skipped in Phase 1.
- HDF5 corruption during resume renames the file to `*_corrupted_backup` before starting over.
- HDF5 JSON decode errors in spatial helper fall back to `[0.5, 0.5]` and print a warning.
- DINOv2/YOLO loading happens only inside feature-extraction execution paths.

## README and Requirements Updates

`README.md` should be updated from the old CCD/ResNet Method 4 description to the current ACCIDENT multitask pipeline:

- ACCIDENT Benchmark dataset.
- Three-flow 1538-dimensional features.
- Multi-task outputs: when, where, what.
- HDF5 workflow.
- CLI commands for inspect, extract, train, evaluate.
- Kaggle/local configuration examples.

`requirements.txt` should include packages used by the notebook/refactor:

- torch
- torchvision
- opencv-python
- numpy
- pandas
- h5py
- tqdm
- scikit-learn
- matplotlib
- ultralytics

## Verification Plan

Because full extraction/training requires ACCIDENT data and GPU resources, local verification focuses on structural and smoke checks:

1. `python -m compileall src`
2. Import modules without triggering DINOv2/YOLO downloads.
3. Run `inspect_hdf5` against the local HDF5 artifact if present.
4. Run a model smoke forward pass with synthetic tensor shape `[B, T, 1538]` and mask `[B, T]` to confirm output shapes:
   - temporal logits `[B, T]`
   - spatial prediction `[B, 2]`
   - class logits `[B, 5]`
   - binary logits `[B, 1]`
   - pooled features `[B, 512]`

Full training and extraction verification should be performed on Kaggle or a local GPU machine with the ACCIDENT dataset.
