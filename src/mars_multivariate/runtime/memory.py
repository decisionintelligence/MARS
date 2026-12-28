"""Standalone Dual-Gate nearest-neighbour case memory."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from ..config import EncoderConfig
from ..data_contract import canonicalize_time_series
from ..encoder import DualGateEncoder
from ..training.data import (
    BenchmarkCase,
    prepare_channel_major_batch,
    prepare_meta_batch,
    prepare_temporal_batch,
    prepare_text_batch,
)
from .data import BenchmarkDataset
from .memory_types import BaseRates, RetrievedCase, compute_base_rates
from .reranker import SkillReranker


_MIN_TRAINABLE_COVERAGE = 0.90
_CHECKPOINT_KEY_ALIASES = ((".conv_layers.", ".convolutions."),)


@dataclass(frozen=True)
class CheckpointCoverage:
    """Coverage of the trainable encoder state expected at inference time."""

    matched_tensors: int
    expected_tensors: int
    matched_parameters: int
    expected_parameters: int

    @property
    def tensor_fraction(self) -> float:
        return self.matched_tensors / self.expected_tensors

    @property
    def parameter_fraction(self) -> float:
        return self.matched_parameters / self.expected_parameters


def _load_compatible_trainable_state(
    model: torch.nn.Module,
    checkpoint_state: Mapping[str, Any],
    *,
    minimum_coverage: float = _MIN_TRAINABLE_COVERAGE,
) -> CheckpointCoverage:
    """Load a checkpoint only when it meaningfully covers trainable encoder state.

    Training checkpoints intentionally omit frozen base-model weights, so coverage is
    measured against ``requires_grad`` parameters rather than the full model state.
    Original ``DualChannelEncoder`` TimesNet checkpoints used ``conv_layers`` where
    the consolidated encoder uses ``convolutions``; both spellings are accepted.
    """

    if not 0.0 < minimum_coverage <= 1.0:
        raise ValueError("minimum_coverage must be in (0, 1]")
    if not isinstance(checkpoint_state, Mapping):
        raise TypeError("Encoder checkpoint state must be a mapping of parameter names to tensors")

    current = model.state_dict()
    expected = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not expected:
        raise RuntimeError("Encoder has no trainable parameters to validate against the checkpoint")

    compatible: dict[str, torch.Tensor] = {}
    shape_mismatches: list[str] = []
    for source_name, value in checkpoint_state.items():
        target_name = _resolve_checkpoint_key(source_name, current)
        if target_name is None or not torch.is_tensor(value):
            continue
        if value.shape != current[target_name].shape:
            shape_mismatches.append(
                f"{source_name}: checkpoint {tuple(value.shape)} != model {tuple(current[target_name].shape)}"
            )
            continue
        compatible[target_name] = value

    matched_expected = expected.keys() & compatible.keys()
    matched_parameters = sum(expected[name].numel() for name in matched_expected)
    expected_parameters = sum(parameter.numel() for parameter in expected.values())
    coverage = CheckpointCoverage(
        matched_tensors=len(matched_expected),
        expected_tensors=len(expected),
        matched_parameters=matched_parameters,
        expected_parameters=expected_parameters,
    )
    if coverage.matched_tensors == 0:
        raise RuntimeError(
            "Encoder checkpoint has zero compatible trainable parameters; refusing to use a randomly initialized encoder"
        )
    if (
        coverage.tensor_fraction < minimum_coverage
        or coverage.parameter_fraction < minimum_coverage
    ):
        mismatch_detail = f" Shape mismatches: {'; '.join(shape_mismatches[:3])}." if shape_mismatches else ""
        raise RuntimeError(
            "Encoder checkpoint trainable-parameter coverage is unexpectedly low: "
            f"{coverage.matched_tensors}/{coverage.expected_tensors} tensors "
            f"({coverage.tensor_fraction:.1%}), "
            f"{coverage.matched_parameters}/{coverage.expected_parameters} parameters "
            f"({coverage.parameter_fraction:.1%}); required at least {minimum_coverage:.0%}."
            f"{mismatch_detail}"
        )

    current.update(compatible)
    model.load_state_dict(current, strict=True)
    return coverage


def _resolve_checkpoint_key(name: str, current: Mapping[str, Any]) -> str | None:
    if name in current:
        return name
    for original, consolidated in _CHECKPOINT_KEY_ALIASES:
        aliased = name.replace(original, consolidated)
        if aliased in current:
            return aliased
    return None


class DualEncoderCaseMemory:
    """Cosine case memory backed only by the in-package production encoder."""

    def __init__(
        self,
        datasets: list[BenchmarkDataset],
        *,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        device: str = "cuda",
        batch_size: int = 8,
        dtype: str = "bfloat16",
        skill_reranker: SkillReranker | None = None,
        model: DualGateEncoder | None = None,
        modality_ablation: Literal["none", "temporal", "text"] = "none",
    ) -> None:
        self.datasets = list(datasets)
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path) if config_path else self._default_config_path()
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.dtype = dtype
        self.skill_reranker = skill_reranker
        if modality_ablation not in {"none", "temporal", "text"}:
            raise ValueError(
                "modality_ablation must be one of: none, temporal, text"
            )
        self.modality_ablation = modality_ablation
        self.base_rates: BaseRates = compute_base_rates(self.datasets)
        self.model = model if model is not None else self._load_encoder()
        self.model.eval()
        self.embeddings = self._encode_datasets(self.datasets)

    def search(
        self,
        query: BenchmarkDataset,
        *,
        top_m: int = 20,
        exclude_dataset_id: str | None = None,
    ) -> list[RetrievedCase]:
        if not self.datasets:
            return []
        query_embedding = self._encode_datasets([query])[0]
        similarities = self.embeddings @ query_embedding
        cases: list[RetrievedCase] = []
        for index in np.argsort(-similarities):
            dataset = self.datasets[int(index)]
            if exclude_dataset_id is not None and dataset.dataset_id == exclude_dataset_id:
                continue
            ranked = dataset.ranked_candidates()
            cases.append(
                RetrievedCase(
                    dataset_id=dataset.dataset_id,
                    file_name=dataset.file_name,
                    retrieval_score=float(similarities[int(index)]),
                    top_candidates=[item.candidate_id for item in ranked[:5]],
                    ranked_candidates=ranked,
                    meta_features=dataset.meta_features,
                )
            )
            if len(cases) >= top_m:
                break
        if self.skill_reranker is not None:
            cases = self.skill_reranker.rerank(cases, query.meta_features, query.file_name)
        return cases

    def aggregate_model_prior(
        self,
        cases: list[RetrievedCase],
        *,
        candidate_ids: set[str] | None = None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        weights: dict[str, float] = {}
        for case in cases:
            weight = max(float(case.retrieval_score), 0.0)
            total = max(len(case.ranked_candidates), 1)
            for candidate in case.ranked_candidates:
                if candidate_ids is not None and candidate.candidate_id not in candidate_ids:
                    continue
                rank_utility = max(0.0, (total - candidate.local_rank + 1.0) / total)
                metric_utility = float(candidate.metrics.get("vus_pr", 0.0))
                utility = 0.65 * rank_utility + 0.35 * metric_utility
                scores[candidate.candidate_id] = scores.get(candidate.candidate_id, 0.0) + weight * utility
                weights[candidate.candidate_id] = weights.get(candidate.candidate_id, 0.0) + weight
        return {candidate_id: scores[candidate_id] / max(weights[candidate_id], 1e-8) for candidate_id in scores}

    def _default_config_path(self) -> Path:
        parent = self.checkpoint_path if self.checkpoint_path.is_dir() else self.checkpoint_path.parent
        return parent / "config.json"

    def _load_encoder(self) -> DualGateEncoder:
        checkpoint_file = self.checkpoint_path
        if checkpoint_file.is_dir():
            checkpoint_file = checkpoint_file / "checkpoint_best.pt"
        if not checkpoint_file.is_file():
            raise FileNotFoundError(f"Encoder checkpoint not found: {checkpoint_file}")
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Encoder config not found: {self.config_path}")
        raw_config = json.loads(self.config_path.read_text(encoding="utf-8"))
        encoder_values = raw_config.get("encoder", raw_config)
        allowed = {item.name for item in fields(EncoderConfig)}
        config = EncoderConfig(**{key: value for key, value in encoder_values.items() if key in allowed})
        model = DualGateEncoder(config)
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
        trainable_state = checkpoint.get("trainable_state_dict", checkpoint.get("model_state_dict", checkpoint))
        _load_compatible_trainable_state(model, trainable_state)
        return model.to(device=self.device, dtype=self._torch_dtype())

    def _torch_dtype(self) -> torch.dtype:
        try:
            return {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "float32": torch.float32,
            }[self.dtype]
        except KeyError as exc:
            raise ValueError(f"Unsupported encoder dtype: {self.dtype}") from exc

    def _encode_datasets(self, datasets: list[BenchmarkDataset]) -> np.ndarray:
        projection_dim = int(self.model.config.projection_dim)
        if not datasets:
            return np.zeros((0, projection_dim), dtype=np.float32)
        output = []
        model_dtype = next(self.model.parameters()).dtype
        with torch.no_grad():
            for start in range(0, len(datasets), self.batch_size):
                batch = [
                    BenchmarkCase(item.dataset_id, item.time_series, item.meta_features)
                    for item in datasets[start : start + self.batch_size]
                ]
                contracts = tuple(canonicalize_time_series(case.time_series) for case in batch)
                temporal_arguments: dict[str, Any] = {}
                if any(contract.declared_channel_count > 1 for contract in contracts):
                    channel_batch = prepare_channel_major_batch(
                        batch, self.model.config.max_ts_length, self.device
                    )
                    temporal = channel_batch.values.to(model_dtype)
                    temporal_arguments = {
                        "channel_mask": channel_batch.channel_mask,
                        "time_mask": channel_batch.time_mask,
                        "channel_ids": channel_batch.channel_ids,
                    }
                else:
                    temporal = prepare_temporal_batch(
                        batch, self.model.config.max_ts_length, self.device
                    ).to(model_dtype)
                text = prepare_text_batch(
                    batch,
                    self.model.text_encoder.tokenizer,
                    self.model.config.max_text_length,
                    self.device,
                )
                meta = prepare_meta_batch(batch, self.device).to(model_dtype)
                encoded = self.model(
                    temporal,
                    text["input_ids"],
                    text.get("attention_mask"),
                    meta,
                    **temporal_arguments,
                    return_channels=self.modality_ablation != "none",
                )
                if self.modality_ablation != "none":
                    channel = (
                        encoded.text_embedding
                        if self.modality_ablation == "temporal"
                        else encoded.temporal_embedding
                    )
                    encoded = torch.nn.functional.normalize(
                        self.model.final_projection(channel), p=2, dim=-1
                    )
                output.append(encoded.detach().cpu().float().numpy())
        return np.concatenate(output, axis=0)
