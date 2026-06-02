"""Cross-attention fusion for RGB, local flow, OSD, and ARD features."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, feature_dim: int = 768, d_model: int = 512, nhead: int = 8, dropout: float = 0.25):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(feature_dim)
        self.norm_k = nn.LayerNorm(feature_dim)
        self.proj = nn.Sequential(
            nn.Linear(feature_dim * 3 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        rgb = x[:, :, :768]
        flow = x[:, :, 768:1536]
        osd = x[:, :, 1536:1537]
        ard = x[:, :, 1537:1538]

        q = self.norm_q(flow)
        k = self.norm_k(rgb)
        attn_out, _ = self.cross_attn(query=q, key=k, value=rgb, key_padding_mask=mask)

        fused = torch.cat([rgb, flow, attn_out, osd, ard], dim=-1)
        return self.proj(fused)
