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
