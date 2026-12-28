"""TimesNet-inspired temporal channel for univariate and multivariate cases."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


class TimesBlock(nn.Module):
    """Process period-folded time series with two-dimensional convolutions."""

    def __init__(self, d_model: int, d_ff: int, top_k: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.top_k = top_k
        self.convolutions = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(d_model, d_ff, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(d_ff, d_model, kernel_size=3, padding=1),
                nn.Dropout(dropout),
            )
            for _ in range(top_k)
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor, periods: list[int]) -> torch.Tensor:
        _, sequence_length, _ = inputs.shape
        output = torch.zeros_like(inputs)
        active = periods[: self.top_k]
        for index, raw_period in enumerate(active):
            period = max(2, raw_period)
            segments = math.ceil(sequence_length / period)
            padding = segments * period - sequence_length
            padded = F.pad(inputs, (0, 0, 0, padding)) if padding else inputs
            folded = rearrange(padded, "b (p s) d -> b d p s", p=period, s=segments)
            unfolded = rearrange(self.convolutions[index](folded), "b d p s -> b (p s) d")
            output = output + unfolded[:, :sequence_length] / len(active)
        return self.norm(inputs + self.dropout(output))


def detect_top_k_periods(inputs: torch.Tensor, top_k: int = 3) -> list[int]:
    """Detect representative periods from a batch using FFT power."""

    if inputs.ndim == 3:
        inputs = inputs.squeeze(1)
    periods: list[int] = []
    for series in inputs.detach().cpu().float()[:4]:
        power = torch.abs(torch.fft.rfft(series - series.mean())) ** 2
        if power.numel() <= 1:
            continue
        power[0] = 0
        count = min(top_k * 2, power.numel() - 1)
        for frequency in torch.topk(power, count).indices:
            if frequency.item() > 0:
                periods.append(max(2, int(series.numel() / frequency.item())))
    selected = [period for period, _ in Counter(periods).most_common(top_k)]
    defaults = [64, 32, 16]
    return (selected + defaults[len(selected) : top_k])[:top_k]


def _stable_identity_vector(
    channel_id: str,
    embedding_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a deterministic, non-trainable identity vector from a channel ID."""

    digest = hashlib.sha256(channel_id.encode("utf-8")).digest()
    repeats = math.ceil(embedding_dim / len(digest))
    raw = torch.tensor(list(digest) * repeats, device=device, dtype=torch.float32)[:embedding_dim]
    vector = raw.div(127.5).sub(1.0)
    return F.normalize(vector, p=2, dim=0).to(dtype=dtype)


class MaskedChannelAggregator(nn.Module):
    """Aggregate encoded variables without discarding identity or inactive slots.

    The aggregation is invariant when values, masks, and IDs are permuted together,
    but it changes when values are reassigned to different IDs. This gives channel
    order an explicit identity semantics instead of treating variables as an
    anonymous mean. A sample with one active channel bypasses the aggregation path
    exactly, preserving the legacy univariate representation.
    """

    def __init__(self, embedding_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.identity_scale = nn.Parameter(torch.tensor(0.1))
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.GELU(),
            nn.Linear(embedding_dim // 2, 1),
        )
        self.output = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def _identity_tensor(
        self,
        channel_ids: tuple[tuple[str, ...], ...],
        channel_count: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        rows = []
        for sample_ids in channel_ids:
            if len(sample_ids) > channel_count:
                raise ValueError("channel_ids contains more IDs than tensor channel slots")
            padded_ids = (*sample_ids, *(f"__batch_padding_{index}" for index in range(len(sample_ids), channel_count)))
            rows.append(
                torch.stack(
                    [
                        _stable_identity_vector(
                            channel_id,
                            self.embedding_dim,
                            device=reference.device,
                            dtype=reference.dtype,
                        )
                        for channel_id in padded_ids
                    ]
                )
            )
        return torch.stack(rows)

    def forward(
        self,
        channel_embeddings: torch.Tensor,
        channel_mask: torch.Tensor,
        channel_ids: tuple[tuple[str, ...], ...],
    ) -> torch.Tensor:
        if channel_embeddings.ndim != 3:
            raise ValueError("channel_embeddings must have shape [B, D, E]")
        batch_size, channel_count, embedding_dim = channel_embeddings.shape
        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"channel embedding dimension {embedding_dim} does not match {self.embedding_dim}"
            )
        if channel_mask.shape != (batch_size, channel_count):
            raise ValueError("channel_mask must have shape [B, D]")
        if len(channel_ids) != batch_size:
            raise ValueError("channel_ids must contain one ID tuple per batch row")
        mask = channel_mask.to(device=channel_embeddings.device, dtype=torch.bool)
        for row_index, sample_ids in enumerate(channel_ids):
            if any(not channel_id for channel_id in sample_ids):
                raise ValueError("channel IDs must be non-empty")
            if len(set(sample_ids)) != len(sample_ids):
                raise ValueError("channel IDs must be unique within each sample")
            if torch.any(mask[row_index, len(sample_ids) :]):
                raise ValueError("every active channel slot must have a channel ID")
        active_counts = mask.sum(dim=1)
        if torch.any(active_counts == 0):
            raise ValueError("every sample must contain at least one active channel")

        identities = self._identity_tensor(channel_ids, channel_count, channel_embeddings)
        associated = channel_embeddings + self.identity_scale.to(channel_embeddings.dtype) * (
            channel_embeddings * identities
        )
        logits = self.attention(associated).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        pooled = torch.sum(weights.unsqueeze(-1) * associated, dim=1)
        aggregated = F.normalize(self.output(pooled), p=2, dim=-1)

        # Exact backward-compatible identity for every one-active-channel row.
        sole = torch.sum(channel_embeddings * mask.unsqueeze(-1), dim=1)
        return torch.where((active_counts == 1).unsqueeze(-1), sole, aggregated)


class TemporalEncoder(nn.Module):
    """Encode each active variable with shared TimesNet weights, then aggregate."""

    def __init__(
        self,
        *,
        in_channels: int = 1,
        d_model: int = 128,
        d_ff: int = 256,
        num_layers: int = 4,
        top_k: int = 3,
        embedding_dim: int = 128,
        dropout: float = 0.1,
        max_seq_len: int = 1024,
        patch_size: int = 8,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("shared per-variable temporal encoding requires in_channels=1")
        self.embedding_dim = embedding_dim
        self.max_seq_len = max_seq_len
        self.top_k = top_k
        self.patch_embed = nn.Sequential(
            nn.Conv1d(
                in_channels,
                d_model // 2,
                kernel_size=patch_size * 2,
                stride=patch_size,
                padding=patch_size // 2,
            ),
            nn.GELU(),
            nn.Conv1d(d_model // 2, d_model, kernel_size=3, padding=1),
        )
        self.blocks = nn.ModuleList(
            TimesBlock(d_model, d_ff, top_k=top_k, dropout=dropout) for _ in range(num_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, embedding_dim),
        )
        self.channel_aggregator = MaskedChannelAggregator(embedding_dim, dropout=dropout)

    def _encode_univariate(self, time_series: torch.Tensor) -> torch.Tensor:
        """Run the original shared TimesNet path on ``[N, 1, T]``."""

        features = self.patch_embed(time_series).transpose(1, 2)
        periods = detect_top_k_periods(features[:, :, 0].unsqueeze(1), self.top_k)
        for block in self.blocks:
            features = block(features, periods)
        pooled = self.norm(features).mean(dim=1)
        return F.normalize(self.projection(pooled), p=2, dim=-1)

    @staticmethod
    def _default_channel_ids(batch_size: int, channel_count: int) -> tuple[tuple[str, ...], ...]:
        width = max(3, len(str(channel_count - 1)))
        identifiers = tuple(f"channel_{index:0{width}d}" for index in range(channel_count))
        return tuple(identifiers for _ in range(batch_size))

    @staticmethod
    def _validate_prefix_time_mask(time_mask: torch.Tensor, channel_mask: torch.Tensor) -> torch.Tensor:
        lengths = time_mask.sum(dim=-1)
        expected = torch.arange(time_mask.size(-1), device=time_mask.device).view(1, 1, -1)
        prefix = expected < lengths.unsqueeze(-1)
        if not torch.equal(time_mask, prefix & channel_mask.unsqueeze(-1)):
            raise ValueError("time_mask must be a contiguous prefix for each active channel")
        if torch.any(channel_mask & (lengths == 0)):
            raise ValueError("active channels must contain at least one valid time step")
        return lengths

    def encode_channels(
        self,
        time_series: torch.Tensor,
        *,
        channel_mask: torch.Tensor,
        time_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``[B,D,E]`` embeddings while encoding active variables only."""

        if time_series.ndim != 3:
            raise ValueError("time_series must have shape [B, D, T]")
        batch_size, channel_count, sequence_length = time_series.shape
        if channel_mask.shape != (batch_size, channel_count):
            raise ValueError("channel_mask must have shape [B, D]")
        if time_mask.shape != (batch_size, channel_count, sequence_length):
            raise ValueError("time_mask must have shape [B, D, T]")
        mask = channel_mask.to(device=time_series.device, dtype=torch.bool)
        temporal_mask = time_mask.to(device=time_series.device, dtype=torch.bool)
        lengths = self._validate_prefix_time_mask(temporal_mask, mask)
        if torch.any(mask.sum(dim=1) == 0):
            raise ValueError("every sample must contain at least one active channel")

        output = time_series.new_zeros((batch_size, channel_count, self.embedding_dim))
        active_positions = mask.nonzero(as_tuple=False)
        active_lengths = lengths[mask]
        for raw_length in torch.unique(active_lengths, sorted=True):
            length = int(raw_length.item())
            selected_positions = active_positions[active_lengths == raw_length]
            rows, channels = selected_positions[:, 0], selected_positions[:, 1]
            variables = time_series[rows, channels, :length].unsqueeze(1)
            encoded = self._encode_univariate(variables)
            output[rows, channels] = encoded
        return output

    def forward(
        self,
        time_series: torch.Tensor,
        *,
        channel_mask: torch.Tensor | None = None,
        time_mask: torch.Tensor | None = None,
        channel_ids: Sequence[Sequence[str]] | None = None,
    ) -> torch.Tensor:
        if time_series.ndim != 3:
            raise ValueError("time_series must have shape [B, D, T]")
        batch_size, channel_count, sequence_length = time_series.shape

        # Preserve the exact original univariate implementation and parameter path.
        if channel_mask is None and time_mask is None and channel_count == 1:
            return self._encode_univariate(time_series)

        if channel_mask is None:
            channel_mask = torch.ones(
                (batch_size, channel_count), device=time_series.device, dtype=torch.bool
            )
        if time_mask is None:
            time_mask = channel_mask.to(torch.bool).unsqueeze(-1).expand(
                batch_size, channel_count, sequence_length
            )
        canonical_ids = (
            self._default_channel_ids(batch_size, channel_count)
            if channel_ids is None
            else tuple(tuple(str(channel_id) for channel_id in sample) for sample in channel_ids)
        )
        per_channel = self.encode_channels(
            time_series,
            channel_mask=channel_mask,
            time_mask=time_mask,
        )
        return self.channel_aggregator(per_channel, channel_mask, canonical_ids)
