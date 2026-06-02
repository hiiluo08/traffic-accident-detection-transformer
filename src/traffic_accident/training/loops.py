"""Training and validation loops for the multitask model."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from traffic_accident.training.pcgrad import apply_pcgrad_for_two_tasks


def binary_targets_from_class(class_labels: torch.Tensor) -> torch.Tensor:
    return (class_labels == 4).float().unsqueeze(1)


def maybe_mixup(batch_size: int, device: torch.device, probability: float = 0.5):
    if batch_size < 2 or np.random.rand() >= probability:
        return None, None
    lam = np.random.beta(1.0, 1.0)
    index = torch.randperm(batch_size, device=device)
    return float(lam), index


def mixed_classification_loss(criterion, logits: torch.Tensor, labels: torch.Tensor, lam, index) -> torch.Tensor:
    if lam is None or index is None:
        return criterion(logits, labels)
    return lam * criterion(logits, labels) + (1 - lam) * criterion(logits, labels[index])


def mixed_binary_loss(logits: torch.Tensor, targets: torch.Tensor, lam, index) -> torch.Tensor:
    if lam is None or index is None:
        return F.binary_cross_entropy_with_logits(logits, targets)
    return (
        lam * F.binary_cross_entropy_with_logits(logits, targets)
        + (1 - lam) * F.binary_cross_entropy_with_logits(logits, targets[index])
    )


def mixed_spatial_loss(pred: torch.Tensor, targets: torch.Tensor, lam, index) -> torch.Tensor:
    if lam is None or index is None:
        return F.smooth_l1_loss(pred, targets)
    return lam * F.smooth_l1_loss(pred, targets) + (1 - lam) * F.smooth_l1_loss(pred, targets[index])


def train_one_epoch_v6(model, loader, optimizer, scaler, criteria: dict, device: torch.device) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, temp_targets, spat_targets, cls_labels, mask, _, _ in tqdm(loader, desc="Train"):
        features = features.to(device)
        temp_targets = temp_targets.to(device)
        spat_targets = spat_targets.to(device)
        cls_labels = cls_labels.to(device)
        mask = mask.to(device)
        binary_targets = binary_targets_from_class(cls_labels).to(device)

        optimizer.zero_grad(set_to_none=True)
        mixup_lam, mixup_index = maybe_mixup(features.size(0), device)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            temporal_logits, spatial_pred, cls_logits, binary_logits, pooled = model(
                features,
                src_key_padding_mask=mask,
                mixup_lam=mixup_lam,
                mixup_index=mixup_index,
            )
            cls_loss = mixed_classification_loss(criteria["classification"], cls_logits, cls_labels, mixup_lam, mixup_index)
            binary_loss = mixed_binary_loss(binary_logits, binary_targets, mixup_lam, mixup_index)
            # Supervised contrastive labels are single-label; skip it on mixed pooled features.
            con_loss = pooled.new_tensor(0.0) if mixup_lam is not None else criteria["contrastive"](pooled, cls_labels)
            temporal_loss = F.binary_cross_entropy_with_logits(temporal_logits, temp_targets, reduction="none")
            temporal_loss = temporal_loss.masked_fill(mask, 0.0).sum() / (~mask).sum().clamp_min(1)
            spatial_loss = mixed_spatial_loss(spatial_pred, spat_targets, mixup_lam, mixup_index)
            group_a = cls_loss + binary_loss + con_loss
            group_b = temporal_loss + spatial_loss
            loss = group_a + group_b

        apply_pcgrad_for_two_tasks(optimizer, group_a, group_b, model, scaler)
        preds = torch.argmax(cls_logits.detach(), dim=1)
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)
        total_loss += loss.detach().item() * cls_labels.size(0)

    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}


@torch.no_grad()
def validate_v6(model, loader, criteria: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for features, temp_targets, spat_targets, cls_labels, mask, _, _ in tqdm(loader, desc="Val"):
        features = features.to(device)
        temp_targets = temp_targets.to(device)
        spat_targets = spat_targets.to(device)
        cls_labels = cls_labels.to(device)
        mask = mask.to(device)
        binary_targets = binary_targets_from_class(cls_labels).to(device)

        temporal_logits, spatial_pred, cls_logits, binary_logits, pooled = model(features, src_key_padding_mask=mask)
        cls_loss = criteria["classification"](cls_logits, cls_labels)
        binary_loss = F.binary_cross_entropy_with_logits(binary_logits, binary_targets)
        con_loss = criteria["contrastive"](pooled, cls_labels)
        temporal_loss = F.binary_cross_entropy_with_logits(temporal_logits, temp_targets, reduction="none")
        temporal_loss = temporal_loss.masked_fill(mask, 0.0).sum() / (~mask).sum().clamp_min(1)
        spatial_loss = F.smooth_l1_loss(spatial_pred, spat_targets)
        loss = cls_loss + binary_loss + con_loss + temporal_loss + spatial_loss

        preds = torch.argmax(cls_logits, dim=1)
        correct += (preds == cls_labels).sum().item()
        total += cls_labels.size(0)
        total_loss += loss.item() * cls_labels.size(0)

    return {"loss": total_loss / max(total, 1), "accuracy": correct / max(total, 1)}
