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


def write_video_to_h5(
    h5f: h5py.File,
    video_id: str,
    labels: dict[str, Any],
    features: Any,
    all_bboxes: Any,
    all_flow_mags: Any,
    physical_features: Any,
) -> None:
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


def extract_dataset_to_h5(
    output_h5: str | Path,
    video_paths: dict[str, str],
    labels: dict[str, dict[str, Any]],
    yolo_model: Any,
    dinov2_model: Any,
    device: Any,
    frame_sample_rate: int = 5,
    yolo_batch_size: int = 16,
    dino_batch_size: int = 32,
) -> None:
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
            features, all_bboxes, all_flow_mags, _img_w, _img_h, physical_features = result
            if features is None:
                print(f"[!] Skipping short/unreadable video: {video_id}")
                continue

            write_video_to_h5(h5f, video_id, labels[video_id], features, all_bboxes, all_flow_mags, physical_features)
            h5f.flush()
