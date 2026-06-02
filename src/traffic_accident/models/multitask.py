"""Notebook-equivalent multitask accident Transformer."""

from __future__ import annotations

import torch
import torch.nn as nn

from traffic_accident.models.components import GaussianNoise, PositionalEncoding, TemporalAttentionPooling
from traffic_accident.models.fusion import CrossAttentionFusion


class MultiTaskAccidentTransformer(nn.Module):
    def __init__(
        self,
        input_dim: int = 1538,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 3,
        dim_ff: int = 2048,
        dropout: float = 0.25,
        num_classes: int = 5,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.noise = GaussianNoise(std=0.05)
        self.fusion = CrossAttentionFusion(feature_dim=768, d_model=d_model, nhead=nhead, dropout=dropout)
        self.bi_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_ff,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.temporal_head = nn.Linear(d_model, 1)
        self.attn_pool = TemporalAttentionPooling(d_model)
        self.spatial_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
            nn.Sigmoid(),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )
        self.binary_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
        mixup_lam=None,
        mixup_index=None,
    ):
        if x.size(-1) != self.input_dim:
            raise ValueError(f"Expected input feature dim {self.input_dim}, got {x.size(-1)}")

        x = self.noise(x)
        if self.training:
            frame_mask = (torch.rand(x.size(0), x.size(1), 1, device=x.device) < 0.80).float()
            if src_key_padding_mask is not None:
                frame_mask = frame_mask.masked_fill(src_key_padding_mask.unsqueeze(-1), 0.0)
            x = x * frame_mask

        x = self.fusion(x, mask=src_key_padding_mask)
        x, _ = self.bi_gru(x)
        x = self.pos_enc(x)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=src_key_padding_mask)

        temporal_out = self.temporal_head(x).squeeze(-1)
        if src_key_padding_mask is not None:
            temporal_out = temporal_out.masked_fill(src_key_padding_mask, -1e4)

        pooled = self.attn_pool(x, mask=src_key_padding_mask)
        if mixup_lam is not None and mixup_index is not None and self.training:
            pooled = mixup_lam * pooled + (1 - mixup_lam) * pooled[mixup_index]

        spatial = self.spatial_head(pooled)
        cls = self.cls_head(pooled)
        binary = self.binary_head(pooled)
        return temporal_out, spatial, cls, binary, pooled
