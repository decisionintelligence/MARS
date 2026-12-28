"""Objectives for final selection-aware encoder training."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class MultiTaskLossBreakdown:
    """Authorized multivariate loss: contrastive and listwise terms only."""

    total: torch.Tensor
    contrastive: torch.Tensor
    listwise_regret: torch.Tensor


@dataclass
class LossBreakdown:
    """Differentiable total loss and detached reporting components."""

    total: torch.Tensor
    contrastive: torch.Tensor
    consistency: torch.Tensor


def contrastive_triplet_loss(
    query: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    temperature: float = 0.07,
) -> torch.Tensor:
    """InfoNCE loss where each query selects its paired positive."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    candidates = torch.cat([positive, negative], dim=0)
    logits = query @ candidates.transpose(0, 1) / temperature
    labels = torch.arange(query.size(0), device=query.device)
    return F.cross_entropy(logits, labels)


def listwise_regret_loss(
    query: torch.Tensor,
    candidates: torch.Tensor,
    regrets: torch.Tensor,
    *,
    temperature: float = 0.07,
    true_temperature: float = 0.05,
) -> torch.Tensor:
    """Cross-entropy from predicted cosine similarity to low-regret targets."""

    if temperature <= 0 or true_temperature <= 0:
        raise ValueError("listwise temperatures must be positive")
    if query.ndim != 2 or candidates.ndim != 3 or regrets.ndim != 2:
        raise ValueError("expected query [B,D], candidates [B,L,D], regrets [B,L]")
    if candidates.shape[:2] != regrets.shape:
        raise ValueError("candidate and regret batch/list dimensions must match")
    if query.shape[0] != candidates.shape[0] or query.shape[1] != candidates.shape[2]:
        raise ValueError("query and candidate embedding dimensions must match")
    similarities = torch.einsum("bd,bld->bl", query, candidates) / temperature
    target = F.softmax(-regrets / true_temperature, dim=1)
    return -(target * F.log_softmax(similarities, dim=1)).sum(dim=1).mean()


def multivariate_selection_objective(
    query: torch.Tensor,
    candidates: torch.Tensor,
    regrets: torch.Tensor,
    *,
    contrastive_temperature: float = 0.07,
    listwise_temperature: float = 0.07,
    listwise_true_temperature: float = 0.05,
    listwise_weight: float = 0.0,
) -> MultiTaskLossBreakdown:
    """Compute ``(1 - listwise_weight)*contrastive + listwise_weight*listwise_regret`` (default pure InfoNCE, 0.0).

    No temporal/text consistency term is accepted by this interface, preventing
    accidental reuse of the legacy univariate objective in M training.
    """

    if not 0.0 <= listwise_weight <= 1.0:
        raise ValueError("listwise_weight must be in [0, 1]")
    if candidates.shape[1] < 2:
        raise ValueError("mixed objective requires at least two ranked candidates")
    contrastive = contrastive_triplet_loss(
        query,
        candidates[:, 0, :],
        candidates[:, -1, :],
        temperature=contrastive_temperature,
    )
    listwise = listwise_regret_loss(
        query,
        candidates,
        regrets,
        temperature=listwise_temperature,
        true_temperature=listwise_true_temperature,
    )
    total = (1.0 - listwise_weight) * contrastive + listwise_weight * listwise
    return MultiTaskLossBreakdown(
        total=total,
        contrastive=contrastive,
        listwise_regret=listwise,
    )


def consistency_loss(temporal: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    """Align the perceptual and cognitive representations of each case."""

    if temporal.shape != text.shape:
        raise ValueError("Consistency requires matching channel shapes")
    temporal = F.normalize(temporal, p=2, dim=-1)
    text = F.normalize(text, p=2, dim=-1)
    return (1.0 - (temporal * text).sum(dim=-1)).mean()


def selection_objective(
    query: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    *,
    channel_pairs: tuple[tuple[torch.Tensor, torch.Tensor], ...],
    temperature: float = 0.07,
    consistency_weight: float = 0.1,
) -> LossBreakdown:
    """Combine selection contrast with independently weighted channel consistency."""

    if consistency_weight < 0:
        raise ValueError("consistency_weight must be non-negative")
    if not channel_pairs:
        raise ValueError("At least one temporal/text channel pair is required")
    contrastive = contrastive_triplet_loss(
        query, positive, negative, temperature=temperature
    )
    consistency = torch.stack(
        [consistency_loss(temporal, text) for temporal, text in channel_pairs]
    ).mean()
    total = contrastive + consistency_weight * consistency
    return LossBreakdown(total=total, contrastive=contrastive, consistency=consistency)
