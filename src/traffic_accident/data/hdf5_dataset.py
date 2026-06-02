"""PyTorch Dataset backed by the notebook-compatible HDF5 feature store."""

from __future__ import annotations

from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class AccidentHDF5Dataset(Dataset):
    def __init__(self, h5_path: str | Path, video_ids: list[str], frame_sample_rate: int = 5, max_len: int = 500, sigma: float = 2.0):
        if frame_sample_rate < 1:
            raise ValueError(f"frame_sample_rate must be >= 1, got {frame_sample_rate}")
        if max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {max_len}")
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")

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
