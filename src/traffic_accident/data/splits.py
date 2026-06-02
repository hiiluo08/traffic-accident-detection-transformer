"""Train/validation/test split helpers."""

from __future__ import annotations

from typing import Any

from sklearn.model_selection import train_test_split


def create_video_splits_custom(labels_dict: dict[str, dict[str, Any]], train_ratio: float = 0.7, val_ratio: float = 0.15) -> dict[str, list[str]]:
    if not (0 < train_ratio < 1):
        raise ValueError(f"train_ratio must satisfy 0 < train_ratio < 1, got {train_ratio}")
    if not (0 < val_ratio < 1):
        raise ValueError(f"val_ratio must satisfy 0 < val_ratio < 1, got {val_ratio}")
    if not (train_ratio + val_ratio < 1):
        raise ValueError(
            f"train_ratio + val_ratio must be < 1, got {train_ratio + val_ratio} "
            f"(train_ratio={train_ratio}, val_ratio={val_ratio})"
        )

    video_ids = list(labels_dict.keys())
    crash_types = [labels_dict[vid]["crash_type"] for vid in video_ids]

    try:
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
    except ValueError as exc:
        raise ValueError(
            "Stratified split failed due to small or imbalanced classes. "
            "Ensure each class has enough samples for both split stages."
        ) from exc

    return {"train": list(train_ids), "val": list(val_ids), "test": list(test_ids)}


def filter_splits_by_available_ids(splits: dict[str, list[str]], available_ids: set[str]) -> dict[str, list[str]]:
    return {split_name: [vid for vid in ids if vid in available_ids] for split_name, ids in splits.items()}
