"""
src/model.py
Kiến trúc mô hình AccidentDetector theo paper:
  "Surveillance Video-Based Traffic Accident Detection
   Using Transformer Architecture" (Method 4)

Pipeline:
  Input [B, T, 4096]
  → Linear Projection [B, T, d_model]
  → Positional Encoding
  → Transformer Encoder (num_layers layers)
  → Masked Mean Pooling [B, d_model]
  → Linear Classifier [B, num_classes]
"""

import math
import torch
import torch.nn as nn

from config import (
    INPUT_DIM, D_MODEL, NHEAD,
    NUM_LAYERS, DIM_FEEDFORWARD,
    DROPOUT, NUM_CLASSES,
)


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding (Vaswani et al., 2017).
    Shape: (1, max_len, d_model) — broadcast theo batch.
    """

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model)"""
        return x + self.pe[:, : x.size(1)]


class AccidentDetector(nn.Module):
    """
    Transformer-based Traffic Accident Detector.

    Args:
        input_dim       : Chiều feature đầu vào (mặc định 4096 = RGB+Flow)
        d_model         : Chiều ẩn của Transformer
        nhead           : Số head trong Multi-Head Attention
        num_layers      : Số lớp TransformerEncoder
        dim_feedforward : Chiều FFN bên trong encoder
        dropout         : Dropout rate
        num_classes     : Số lớp đầu ra (mặc định 2: normal/accident)
    """

    def __init__(
        self,
        input_dim:       int = INPUT_DIM,
        d_model:         int = D_MODEL,
        nhead:           int = NHEAD,
        num_layers:      int = NUM_LAYERS,
        dim_feedforward: int = DIM_FEEDFORWARD,
        dropout:        float = DROPOUT,
        num_classes:     int = NUM_CLASSES,
    ):
        super().__init__()

        # 1. Linear projection: 4096 → d_model
        self.input_proj = nn.Linear(input_dim, d_model)

        # 2. Positional Encoding
        self.pos_encoding = PositionalEncoding(d_model)

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,   # Input: (B, T, d_model)
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 4. Linear Classifier
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x                    : (B, T, input_dim)
            src_key_padding_mask : (B, T) BoolTensor — True = padding position
        Returns:
            logits               : (B, num_classes)
        """
        x = self.input_proj(x)                          # (B, T, d_model)
        x = self.pos_encoding(x)                        # (B, T, d_model)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Masked mean pooling — chỉ tính trung bình trên các frame thật
        if src_key_padding_mask is not None:
            mask_float = (~src_key_padding_mask).float().unsqueeze(-1)  # (B, T, 1)
            x = (x * mask_float).sum(dim=1) / mask_float.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)                           # (B, d_model)

        return self.classifier(x)                       # (B, num_classes)
