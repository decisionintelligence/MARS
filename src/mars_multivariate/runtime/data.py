"""Benchmark records used by retrieval and actor-critic evaluation."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..data_contract import TimeSeriesContract, canonicalize_time_series, contract_from_record


@dataclass(frozen=True)
class CandidatePerformance:
    candidate_id: str
    model_name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    local_rank: float


@dataclass
class BenchmarkDataset:
    dataset_id: str
    file_name: str
    time_series: Any
    meta_features: dict[str, Any]
    candidates: dict[str, CandidatePerformance] = field(default_factory=dict)
    candidate_order: list[str] = field(default_factory=list)
    _ranked_cache: list[CandidatePerformance] | None = field(default=None, init=False, repr=False)

    def candidate_ids(self) -> list[str]:
        return list(self.candidate_order or self.candidates)

    def ranked_candidates(self) -> list[CandidatePerformance]:
        if self._ranked_cache is None:
            self._ranked_cache = sorted(
                self.candidates.values(),
                key=lambda item: (item.local_rank, -float(item.metrics.get("vus_pr", 0.0))),
            )
        return self._ranked_cache


def time_series_contract(dataset: BenchmarkDataset) -> TimeSeriesContract:
    """Validate the dataset's current raw series against its compact schema.

    The helper intentionally revalidates ``time_series`` instead of caching raw
    arrays so callers cannot accidentally use stale payloads after a dataset is
    modified. Inferred or supplied channel identities stored by the loader are
    retained, including inactive trailing slots.
    """

    if dataset.time_series is None:
        raise ValueError(f"Dataset {dataset.dataset_id!r} has no raw time series")
    schema = dataset.meta_features.get("time_series_schema")
    if not isinstance(schema, dict):
        return canonicalize_time_series(dataset.time_series)
    contract = canonicalize_time_series(
        dataset.time_series,
        declared_channels=_optional_int(schema.get("declared_channel_count")),
        declared_length=_optional_int(schema.get("sequence_length")),
        channel_names=schema.get("channel_ids"),
    )
    return replace(
        contract,
        channel_ids_inferred=bool(schema.get("channel_ids_inferred", contract.channel_ids_inferred)),
    )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_candidate_id(candidate_id: str) -> tuple[str, dict[str, Any]]:
    split_at = candidate_id.rfind("_{")
    if split_at < 0:
        return candidate_id, {}
    try:
        config = json.loads(candidate_id[split_at + 1 :])
    except json.JSONDecodeError:
        config = {}
    return candidate_id[:split_at], config


def load_benchmark(path: str | Path, *, max_records: int | None = None) -> list[BenchmarkDataset]:
    datasets: list[BenchmarkDataset] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            datasets.append(record_to_dataset(json.loads(line)))
            if max_records is not None and len(datasets) >= max_records:
                break
    return datasets


def record_to_dataset(item: dict[str, Any]) -> BenchmarkDataset:
    file_name = str(item["file_name"])
    time_series = item.get("time_series", item.get("input", {}).get("time_series"))
    meta_features = dict(item.get("meta_features") or {})
    if time_series is not None:
        contract = contract_from_record({**item, "time_series": time_series})
        # Keep legacy univariate prompt bytes unchanged. Multivariate records get
        # only the compact, value-free schema required by text-only and ChatTS
        # runtime paths; raw values remain exclusively in ``time_series``.
        if not contract.input_was_univariate:
            meta_features["time_series_schema"] = contract.summary()
    dataset = BenchmarkDataset(
        dataset_id=_safe_id(str(item.get("sample_id") or item.get("dataset_id") or file_name)),
        file_name=file_name,
        time_series=time_series,
        meta_features=meta_features,
        candidate_order=list(item.get("candidates") or item.get("candidates_sorted_by_rank") or []),
    )
    metrics_by_candidate = _candidate_metrics(item)
    for candidate_id, metrics in metrics_by_candidate.items():
        model_name, config = parse_candidate_id(candidate_id)
        numeric = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and math.isfinite(float(value))
        }
        dataset.candidates[candidate_id] = CandidatePerformance(
            candidate_id=candidate_id,
            model_name=model_name,
            config=config,
            metrics=numeric,
            local_rank=float(metrics.get("local_rank", math.inf)),
        )
    if not dataset.candidate_order:
        dataset.candidate_order = list(dataset.candidates)
    return dataset


def _candidate_metrics(item: dict[str, Any]) -> dict[str, dict[str, float]]:
    if "candidate_metrics" in item:
        return item["candidate_metrics"]
    ranks = item.get("candidate_ranks", {})
    values = item.get("candidate_vus_pr", {})
    candidate_ids = item.get("candidates") or item.get("candidates_sorted_by_rank") or list(ranks)
    return {
        candidate_id: {
            "local_rank": float(ranks.get(candidate_id, math.inf)),
            "vus_pr": float(values.get(candidate_id, 0.0)),
        }
        for candidate_id in candidate_ids
    }


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value)
