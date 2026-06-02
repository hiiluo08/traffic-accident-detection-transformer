"""High-level training runner for Phase 2."""

from __future__ import annotations

from collections import Counter

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from traffic_accident.config import AccidentConfig
from traffic_accident.data.discovery import resolve_accident_dataset_root, scan_video_paths
from traffic_accident.data.hdf5_dataset import AccidentHDF5Dataset, collate_fn
from traffic_accident.data.hdf5_utils import complete_h5_video_ids, ensure_required_groups
from traffic_accident.data.labels import parse_all_labels
from traffic_accident.data.splits import create_video_splits_custom, filter_splits_by_available_ids
from traffic_accident.environment import get_device, seed_everything
from traffic_accident.models.multitask import MultiTaskAccidentTransformer
from traffic_accident.training.loops import train_one_epoch_v6, validate_v6
from traffic_accident.training.losses import OHEMFocalLoss, SupConLoss


def build_class_weights(labels, train_ids, device):
    counts = Counter(labels[vid]["crash_type"] for vid in train_ids)
    total = sum(counts.values())
    weights = []
    for class_id in range(5):
        class_count = max(counts.get(class_id, 1), 1)
        weights.append(np.sqrt(total / class_count))
    weights = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights / weights.mean()


def build_sampler(labels, train_ids):
    counts = Counter(labels[vid]["crash_type"] for vid in train_ids)
    sample_weights = [1.0 / max(counts[labels[vid]["crash_type"]], 1) for vid in train_ids]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def run_training(config: AccidentConfig) -> None:
    seed_everything(config.seed)
    device = get_device()

    dataset_root = resolve_accident_dataset_root(config.dataset_root, config.kaggle_input_root)
    video_paths = scan_video_paths(dataset_root)
    labels = parse_all_labels(dataset_root, video_paths)

    with h5py.File(config.h5_input_path, "r") as h5f:
        ensure_required_groups(h5f)
        available_ids = complete_h5_video_ids(h5f)

    labels_ready = {video_id: label for video_id, label in labels.items() if video_id in available_ids}
    if not labels_ready:
        raise ValueError("No labeled videos are complete in the HDF5 feature file.")

    splits_ready = create_video_splits_custom(labels_ready)
    splits_ready = filter_splits_by_available_ids(splits_ready, set(labels_ready))

    train_dataset = AccidentHDF5Dataset(
        config.h5_input_path,
        splits_ready["train"],
        config.frame_sample_rate,
        config.max_len,
        config.sigma,
    )
    val_dataset = AccidentHDF5Dataset(
        config.h5_input_path,
        splits_ready["val"],
        config.frame_sample_rate,
        config.max_len,
        config.sigma,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=build_sampler(labels, splits_ready["train"]),
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn)

    model = MultiTaskAccidentTransformer(num_classes=config.num_classes).to(device)
    class_weights = build_class_weights(labels, splits_ready["train"], device)
    criteria = {
        "classification": OHEMFocalLoss(weight=class_weights),
        "contrastive": SupConLoss(temperature=0.1),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.base_lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs, eta_min=config.eta_min)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    patience_count = 0

    for epoch in range(config.max_epochs):
        train_metrics = train_one_epoch_v6(model, train_loader, optimizer, scaler, criteria, device)
        val_metrics = validate_v6(model, val_loader, criteria, device)
        scheduler.step()
        print(
            f"Epoch {epoch + 1:03d} | "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            patience_count = 0
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": best_val_loss}, config.checkpoint_path)
            print(f"[✓] Saved best checkpoint: {config.checkpoint_path}")
        else:
            patience_count += 1
            if patience_count >= config.patience:
                print("[i] Early stopping triggered")
                break

    from traffic_accident.evaluation.sota import evaluate_sota_pipeline

    checkpoint = torch.load(config.checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    evaluate_sota_pipeline(
        model,
        config.h5_input_path,
        splits_ready["test"],
        device,
        tta_steps=config.tta_steps,
        frame_sample_rate=config.frame_sample_rate,
        max_len=config.max_len,
    )
