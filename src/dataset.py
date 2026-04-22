"""
src/dataset.py
CarCrashDataset và collate_fn cho DataLoader.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from config import (
    FEATURE_ACC_DIR, FEATURE_NOR_DIR,
    TEST_SIZE, VAL_SIZE, RANDOM_STATE,
    BATCH_SIZE,
)


class CarCrashDataset(Dataset):
    """
    Dataset load pre-extracted features (.npy) từ disk.
    Mỗi sample: (features: Tensor[T, 4096], label: Tensor scalar)
    """

    def __init__(self, feature_paths: list, labels: list):
        self.feature_paths = feature_paths
        self.labels = labels

    def __len__(self) -> int:
        return len(self.feature_paths)

    def __getitem__(self, idx: int):
        features = np.load(self.feature_paths[idx])          # (T, 4096)
        features = torch.from_numpy(features).float()
        label    = torch.tensor(self.labels[idx], dtype=torch.long)
        return features, label


def collate_fn(batch):
    """
    Padding các video có độ dài T khác nhau trong cùng một batch.
    Trả về:
        padded : Tensor[B, T_max, 4096]
        labels : Tensor[B]
        mask   : BoolTensor[B, T_max]  — True = vị trí padding (bị mask)
    """
    features, labels = zip(*batch)
    max_len  = max(f.shape[0] for f in features)
    feat_dim = features[0].shape[1]   # 4096

    padded = torch.zeros(len(features), max_len, feat_dim)
    mask   = torch.ones(len(features), max_len, dtype=torch.bool)   # True = padded

    for i, f in enumerate(features):
        t = f.shape[0]
        padded[i, :t, :] = f
        mask[i, :t] = False           # False = real frame

    return padded, torch.stack(labels), mask


def build_dataloaders(num_workers: int = 4):
    """
    Quét feature dirs, chia train/val/test, trả về 3 DataLoader.
    """
    feature_paths, labels = [], []

    for class_name, label in [("accident", 1), ("normal", 0)]:
        feat_dir = FEATURE_ACC_DIR if class_name == "accident" else FEATURE_NOR_DIR
        for fname in os.listdir(feat_dir):
            if fname.endswith(".npy"):
                feature_paths.append(os.path.join(feat_dir, fname))
                labels.append(label)

    # Train / Test split
    train_fts, test_fts, train_labels, test_labels = train_test_split(
        feature_paths, labels,
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=labels,
    )

    # Train / Val split (từ train)
    train_fts, val_fts, train_labels, val_labels = train_test_split(
        train_fts, train_labels,
        test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=train_labels,
    )

    print(f"Dataset: Train={len(train_fts)} | Val={len(val_fts)} | Test={len(test_fts)}")

    loader_kwargs = dict(
        batch_size=BATCH_SIZE,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True,
    )

    train_loader = DataLoader(CarCrashDataset(train_fts, train_labels),
                              shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(CarCrashDataset(val_fts, val_labels),
                              shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(CarCrashDataset(test_fts, test_labels),
                              shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader
