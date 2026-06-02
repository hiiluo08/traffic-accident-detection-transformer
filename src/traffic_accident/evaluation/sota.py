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
def evaluate_sota_pipeline(
    model,
    h5_path,
    video_ids,
    device,
    tta_steps: int = 3,
    frame_sample_rate: int = 5,
    max_len: int = 500,
):
    if tta_steps < 1:
        raise ValueError(f"tta_steps must be >= 1, got {tta_steps}")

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
