"""Learned scalar-gate fusion of perceptual and cognitive channels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..config import EncoderConfig
from .temporal import TemporalEncoder
from .text import TextEncoder


@dataclass
class DualGateOutput:
    """Fused embedding and channel representations used during training."""

    embedding: torch.Tensor
    temporal_embedding: torch.Tensor
    text_embedding: torch.Tensor
    gate_weights: torch.Tensor


class DualGateEncoder(nn.Module):
    """Production Dual-Gate case encoder."""

    def __init__(
        self,
        config: EncoderConfig | None = None,
        *,
        temporal_encoder: nn.Module | None = None,
        text_encoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EncoderConfig()
        cfg = self.config
        self.temporal_encoder = temporal_encoder or TemporalEncoder(
            d_model=cfg.temporal_d_model,
            d_ff=cfg.temporal_d_ff,
            num_layers=cfg.temporal_num_layers,
            top_k=cfg.temporal_top_k,
            embedding_dim=cfg.temporal_dim,
            dropout=cfg.temporal_dropout,
            max_seq_len=cfg.max_ts_length,
        )
        self.text_encoder = text_encoder or TextEncoder(
            cfg.text_model,
            embedding_dim=cfg.text_dim,
            max_length=cfg.max_text_length,
            pooling=cfg.text_pooling,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
        )
        gate_input_dim = cfg.temporal_dim + cfg.text_dim + cfg.meta_feature_dim
        self.gate_network = nn.Sequential(
            nn.Linear(gate_input_dim, gate_input_dim // 2),
            nn.GELU(),
            nn.Linear(gate_input_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.final_projection = nn.Linear(cfg.temporal_dim, cfg.projection_dim)
        self._last_gate_weights: torch.Tensor | None = None

    def forward(
        self,
        time_series: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        meta_features: torch.Tensor | None = None,
        *,
        channel_mask: torch.Tensor | None = None,
        time_mask: torch.Tensor | None = None,
        channel_ids: tuple[tuple[str, ...], ...] | None = None,
        return_channels: bool = False,
    ) -> torch.Tensor | DualGateOutput:
        if channel_mask is None and time_mask is None and channel_ids is None:
            temporal = self.temporal_encoder(time_series)
        else:
            temporal = self.temporal_encoder(
                time_series,
                channel_mask=channel_mask,
                time_mask=time_mask,
                channel_ids=channel_ids,
            )
        text = self.text_encoder(input_ids, attention_mask)
        if meta_features is None:
            meta_features = torch.zeros(
                temporal.size(0),
                self.config.meta_feature_dim,
                device=temporal.device,
                dtype=temporal.dtype,
            )
        gate_input = torch.cat([temporal, text, meta_features.to(temporal.dtype)], dim=-1)
        text_weight = self.gate_network(gate_input)
        weights = torch.cat([1.0 - text_weight, text_weight], dim=-1)
        fused = weights[:, :1] * temporal + weights[:, 1:] * text
        embedding = F.normalize(self.final_projection(fused), p=2, dim=-1)
        self._last_gate_weights = weights.detach()
        if return_channels:
            return DualGateOutput(embedding, temporal, text, weights)
        return embedding

    def get_gate_weights(self) -> torch.Tensor | None:
        """Return temporal/text gate weights from the latest forward pass."""

        return self._last_gate_weights
