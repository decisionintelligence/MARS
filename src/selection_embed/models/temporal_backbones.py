"""Alternative temporal backbones with a shared embedding interface."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTSTEncoder(nn.Module):
    """PatchTST-style encoder for univariate time series."""

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 128,
        d_ff: int = 256,
        num_layers: int = 4,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
        patch_size: int = 16,
        patch_stride: int = 8,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        if patch_size <= 0 or patch_stride <= 0:
            raise ValueError("patch_size and patch_stride must be positive")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.patch_size = patch_size
        self.patch_embedding = nn.Conv1d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_stride,
        )
        max_patches = max(1, (max(max_seq_len, patch_size) - patch_size) // patch_stride + 1)
        self.position_embedding = nn.Parameter(torch.zeros(1, max_patches, d_model))
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) < self.patch_size:
            x = F.pad(x, (0, self.patch_size - x.size(-1)))
        x = self.patch_embedding(x).transpose(1, 2)
        num_patches = x.size(1)
        position_embedding = self.position_embedding
        if num_patches != position_embedding.size(1):
            position_embedding = F.interpolate(
                position_embedding.transpose(1, 2),
                size=num_patches,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
        x = self.encoder(x + position_embedding)
        x = self.projection(self.norm(x).mean(dim=1))
        return F.normalize(x, p=2, dim=1)


class TCNResidualBlock(nn.Module):
    """Residual dilated-convolution block preserving sequence length."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("TCN kernel_size must be a positive odd integer")
        padding = dilation * (kernel_size - 1) // 2
        self.network = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.network(x))


class TCNEncoder(nn.Module):
    """Dilated temporal convolutional encoder."""

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 128,
        num_layers: int = 4,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(in_channels, d_model, kernel_size=1)
        self.blocks = nn.ModuleList([
            TCNResidualBlock(d_model, kernel_size, dilation=2 ** index, dropout=dropout)
            for index in range(num_layers)
        ])
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        for block in self.blocks:
            x = block(x)
        x = self.projection(x.mean(dim=-1))
        return F.normalize(x, p=2, dim=1)
