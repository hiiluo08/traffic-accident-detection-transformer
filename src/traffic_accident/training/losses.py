"""Loss functions used by the notebook training flow."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class OHEMFocalLoss(nn.Module):
    def __init__(self, weight=None, gamma: float = 2.0, label_smoothing: float = 0.05, keep_ratio: float = 0.7):
        super().__init__()
        if not 0 < keep_ratio <= 1:
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        self.keep_ratio = keep_ratio

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        num_keep = max(1, int(focal_loss.size(0) * self.keep_ratio))
        sorted_loss, _ = torch.sort(focal_loss, descending=True)
        return sorted_loss[:num_keep].mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features, dim=1)
        logits = torch.div(torch.matmul(features, features.T), self.temperature)
        logits = logits - torch.max(logits, dim=1, keepdim=True)[0].detach()
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=features.device)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + 1e-8)
        return -mean_log_prob_pos.mean()


class HierarchicalSupConLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(5))

    def weighted_sum(
        self,
        cls_loss: torch.Tensor,
        binary_loss: torch.Tensor,
        con_loss: torch.Tensor,
        temporal_loss: torch.Tensor,
        spatial_loss: torch.Tensor,
    ) -> torch.Tensor:
        losses = [cls_loss, binary_loss, con_loss, temporal_loss, spatial_loss]
        total = torch.tensor(0.0, device=cls_loss.device)
        for index, loss in enumerate(losses):
            precision = torch.exp(-self.log_vars[index])
            total = total + precision * loss + self.log_vars[index]
        return total
