"""Optimizer, scheduler, and checkpoint helpers."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


_CHECKPOINT_KEY_ALIASES = ((".conv_layers.", ".convolutions."),)


@dataclass(frozen=True)
class WarmStartSkip:
    """One checkpoint tensor deliberately omitted from a warm start."""

    source_name: str
    reason: str
    target_name: str | None = None
    source_shape: tuple[int, ...] | None = None
    target_shape: tuple[int, ...] | None = None


@dataclass(frozen=True)
class WarmStartReport:
    """Auditable result of shape-compatible initialization.

    A warm start is never a direct multivariate compatibility assertion. New
    channel aggregation parameters remain independently initialized unless the
    source contains exact matching tensors.
    """

    source: str
    mode: str
    directly_multivariate_compatible: bool
    matched_tensors: int
    matched_parameters: int
    source_tensor_count: int
    target_trainable_tensor_count: int
    matched_names: tuple[str, ...]
    missing_target_names: tuple[str, ...]
    skipped: tuple[WarmStartSkip, ...]
    component_coverage: dict[str, dict[str, int]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_warm_start_name(name: str, current: Mapping[str, Any]) -> str | None:
    if name in current:
        return name
    for original, consolidated in _CHECKPOINT_KEY_ALIASES:
        aliased = name.replace(original, consolidated)
        if aliased in current:
            return aliased
    return None


def _warm_start_component(name: str) -> str:
    if name.startswith("temporal_encoder.channel_aggregator."):
        return "temporal_encoder.channel_aggregator"
    if name.startswith("temporal_encoder."):
        return "temporal_encoder.shared_timesnet"
    if name.startswith("text_encoder.model."):
        return "text_encoder.lora"
    if name.startswith("text_encoder.projection."):
        return "text_encoder.projection"
    return name.split(".", 1)[0]


def load_shape_compatible_warm_start(
    model: torch.nn.Module,
    checkpoint_state: Mapping[str, Any],
    *,
    source: str = "<mapping>",
) -> WarmStartReport:
    """Load only exact-shape shared tensors and report every omission.

    This intentionally differs from strict inference checkpoint loading: partial
    coverage is expected because legacy univariate checkpoints do not contain the
    multivariate channel aggregator. Zero compatible tensors is rejected so a
    misspelled or unrelated checkpoint cannot silently initialize training.
    """

    if not isinstance(checkpoint_state, Mapping):
        raise TypeError("warm-start checkpoint state must be a mapping")
    current = model.state_dict()
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    compatible: dict[str, torch.Tensor] = {}
    skipped: list[WarmStartSkip] = []
    source_tensor_count = 0
    for source_name, value in checkpoint_state.items():
        if not torch.is_tensor(value):
            skipped.append(WarmStartSkip(str(source_name), "non_tensor"))
            continue
        source_tensor_count += 1
        target_name = _resolve_warm_start_name(str(source_name), current)
        if target_name is None:
            skipped.append(
                WarmStartSkip(
                    str(source_name),
                    "unknown_target",
                    source_shape=tuple(value.shape),
                )
            )
            continue
        if target_name not in trainable:
            skipped.append(
                WarmStartSkip(
                    str(source_name),
                    "target_not_trainable",
                    target_name=target_name,
                    source_shape=tuple(value.shape),
                    target_shape=tuple(current[target_name].shape),
                )
            )
            continue
        if value.shape != current[target_name].shape:
            skipped.append(
                WarmStartSkip(
                    str(source_name),
                    "shape_mismatch",
                    target_name=target_name,
                    source_shape=tuple(value.shape),
                    target_shape=tuple(current[target_name].shape),
                )
            )
            continue
        compatible[target_name] = value

    if not compatible:
        raise RuntimeError(
            "warm-start checkpoint has zero compatible trainable tensors; "
            "refusing to continue with an unrelated initialization"
        )

    current.update(compatible)
    model.load_state_dict(current, strict=True)
    matched_names = tuple(sorted(compatible))
    missing_target_names = tuple(sorted(set(trainable) - set(compatible)))
    component_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"matched_tensors": 0, "target_tensors": 0, "matched_parameters": 0, "target_parameters": 0}
    )
    for name, parameter in trainable.items():
        counts = component_counts[_warm_start_component(name)]
        counts["target_tensors"] += 1
        counts["target_parameters"] += parameter.numel()
        if name in compatible:
            counts["matched_tensors"] += 1
            counts["matched_parameters"] += parameter.numel()

    return WarmStartReport(
        source=source,
        mode="shape_compatible_warm_start",
        directly_multivariate_compatible=False,
        matched_tensors=len(compatible),
        matched_parameters=sum(trainable[name].numel() for name in compatible),
        source_tensor_count=source_tensor_count,
        target_trainable_tensor_count=len(trainable),
        matched_names=matched_names,
        missing_target_names=missing_target_names,
        skipped=tuple(skipped),
        component_coverage=dict(sorted(component_counts.items())),
    )


def load_warm_start_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
) -> WarmStartReport:
    """Read a legacy checkpoint on CPU and apply warm-start-only semantics."""

    source = Path(checkpoint_path)
    if not source.is_file():
        raise FileNotFoundError(f"warm-start checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("warm-start checkpoint must contain a mapping")
    state = checkpoint.get(
        "trainable_state_dict",
        checkpoint.get("model_state_dict", checkpoint),
    )
    return load_shape_compatible_warm_start(model, state, source=str(source))


def grouped_parameters(
    model,
    *,
    llm_lr: float,
    encoder_lr: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    groups: dict[str, list] = {"llm": [], "encoder": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            key = "llm" if "text_encoder.model" in name else "encoder"
            groups[key].append(parameter)
    output = []
    for name, parameters in groups.items():
        if parameters:
            output.append(
                {
                    "params": parameters,
                    "lr": llm_lr if name == "llm" else encoder_lr,
                    "weight_decay": weight_decay,
                    "name": name,
                }
            )
    return output


def cosine_schedule(optimizer, *, warmup_steps: int, training_steps: int):
    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, training_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    path: str | Path,
    metadata: dict[str, Any],
    *,
    scaler: Any | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    trainable = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    payload = {
        **metadata,
        "encoder_capabilities": {
            "channel_major_multivariate": True,
            "shared_per_variable_timesnet": True,
            "mask_aware_channel_aggregation": True,
            "legacy_univariate_path": True,
        },
        "trainable_state_dict": trainable,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
    }
    temporary = destination.with_name(f".{destination.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_resume_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    checkpoint_path: str | Path,
    *,
    scaler: Any | None = None,
) -> dict[str, Any]:
    """Restore an exact multivariate training state and return its metadata."""

    source = Path(checkpoint_path)
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("resume checkpoint must contain a mapping")
    capabilities = checkpoint.get("encoder_capabilities") or {}
    required = {
        "channel_major_multivariate": True,
        "shared_per_variable_timesnet": True,
        "mask_aware_channel_aggregation": True,
    }
    if any(capabilities.get(key) != value for key, value in required.items()):
        raise ValueError("resume checkpoint is not a multivariate Dual-Gate checkpoint")
    state = checkpoint.get("trainable_state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("resume checkpoint has no trainable_state_dict")
    current = model.state_dict()
    expected = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if set(state) != expected:
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        raise ValueError(
            f"resume trainable state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
        )
    for name, value in state.items():
        if not torch.is_tensor(value) or value.shape != current[name].shape:
            raise ValueError(f"resume tensor shape mismatch for {name}")
        current[name] = value
    model.load_state_dict(current, strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    saved_scaler = checkpoint.get("scaler_state_dict")
    if scaler is not None:
        if saved_scaler is None:
            raise ValueError("resume checkpoint is missing scaler state")
        scaler.load_state_dict(saved_scaler)
    elif saved_scaler is not None:
        raise ValueError("resume checkpoint has scaler state but current run does not")
    excluded = {
        "trainable_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
    }
    return {key: value for key, value in checkpoint.items() if key not in excluded}
