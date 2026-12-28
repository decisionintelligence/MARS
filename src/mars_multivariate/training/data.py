"""JSONL triplet input and model batch preparation."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from ..channel_selection import select_channel_indices
from ..data_contract import TimeSeriesContract, canonicalize_time_series, contract_from_record
from .features import extract_statistical_features, features_to_array, format_text_description


@dataclass(frozen=True)
class BenchmarkCase:
    dataset_id: str
    time_series: Any
    meta_features: dict[str, Any]
    time_series_contract: TimeSeriesContract | None = None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@lru_cache(maxsize=8)
def _source_file_sha256_cached(path: Path, size: int, modified_ns: int) -> str:
    del size, modified_ns
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_file_sha256(path: Path) -> str:
    stat = path.stat()
    return _source_file_sha256_cached(path, stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=4)
def _source_records_cached(
    path: Path, size: int, modified_ns: int
) -> dict[int, tuple[str, dict[str, Any]]]:
    del size, modified_ns
    records: dict[int, tuple[str, dict[str, Any]]] = {}
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            value = json.loads(raw_line)
            if not isinstance(value, dict):
                raise ValueError(f"source record is not an object at {path}:{line_number}")
            records[line_number] = (
                hashlib.sha256(raw_line.rstrip(b"\r\n")).hexdigest(),
                value,
            )
    return records


def _source_records(path: Path) -> dict[int, tuple[str, dict[str, Any]]]:
    stat = path.stat()
    return _source_records_cached(path, stat.st_size, stat.st_mtime_ns)


def _resolve_source_reference(reference: dict[str, Any]) -> dict[str, Any]:
    source = Path(str(reference["path"]))
    expected_file_hash = reference.get("file_sha256")
    if expected_file_hash and _source_file_sha256(source) != expected_file_hash:
        raise ValueError(f"source file hash changed after artifact construction: {source}")
    line_number = reference.get("line")
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number <= 0:
        raise ValueError("source reference line must be a positive integer")
    try:
        record_hash, value = _source_records(source)[line_number]
    except KeyError as exc:
        raise ValueError(
            f"source reference line does not exist: {source}:{line_number}"
        ) from exc
    if record_hash != reference.get("record_sha256"):
        raise ValueError(f"source record hash changed at {source}:{line_number}")
    return value


def load_cases(path: str | Path) -> dict[str, BenchmarkCase]:
    cases: dict[str, BenchmarkCase] = {}
    for artifact_record in read_jsonl(path):
        reference = artifact_record.get("source_reference")
        record = (
            _resolve_source_reference(reference)
            if isinstance(reference, dict) and "time_series" not in artifact_record
            else artifact_record
        )
        dataset_id = str(
            artifact_record.get("dataset_id")
            or record.get("dataset_id")
            or record.get("sample_id")
        )
        case = BenchmarkCase(
            dataset_id=dataset_id,
            time_series=record.get("time_series", []),
            meta_features=record.get("meta_features", {}),
            time_series_contract=contract_from_record(record),
        )
        if case.dataset_id in cases:
            raise ValueError(f"duplicate dataset_id in {path}: {case.dataset_id!r}")
        cases[case.dataset_id] = case
    return cases


class SelectionTripletDataset(Dataset):
    """Precomputed selection-similarity triplets."""

    def __init__(
        self,
        datasets_path: str | Path,
        triplets_path: str | Path,
        *,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.cases = load_cases(datasets_path)
        triplets = read_jsonl(triplets_path)
        random.Random(seed).shuffle(triplets)
        self.triplets = triplets[:max_samples] if max_samples is not None else triplets
        for item in self.triplets:
            for key in ("query_id", "positive_id", "negative_id"):
                if item[key] not in self.cases:
                    raise KeyError(f"Unknown dataset id in triplet: {item[key]}")

    def __len__(self) -> int:
        return len(self.triplets)

    def __getitem__(self, index: int) -> dict[str, BenchmarkCase]:
        item = self.triplets[index]
        return {
            "query": self.cases[item["query_id"]],
            "positive": self.cases[item["positive_id"]],
            "negative": self.cases[item["negative_id"]],
        }


def collate_triplets(batch: list[dict[str, BenchmarkCase]]) -> dict[str, list[BenchmarkCase]]:
    return {name: [item[name] for item in batch] for name in ("query", "positive", "negative")}


LISTWISE_COST_STRATEGY = "shape_active_channels_x_length_query_plus_8_candidates_v1"


def _case_shape_workload(case: BenchmarkCase) -> int:
    """Observable input-shape cost only; never consult labels or performance."""

    contract = case.time_series_contract or canonicalize_time_series(case.time_series)
    return int(contract.active_channel_count * contract.sequence_length)


class SelectionListwiseDataset(Dataset):
    """Query and ranked source-reference candidates for mixed-objective training."""

    def __init__(
        self,
        datasets_path: str | Path,
        listwise_path: str | Path,
        *,
        expected_list_size: int = 8,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        self.cases = load_cases(datasets_path)
        entries = read_jsonl(listwise_path)
        random.Random(seed).shuffle(entries)
        self.entries = entries[:max_samples] if max_samples is not None else entries
        for entry in self.entries:
            candidate_ids = entry.get("candidate_ids") or []
            regrets = entry.get("regrets") or []
            if len(candidate_ids) != expected_list_size or len(regrets) != expected_list_size:
                raise ValueError(
                    f"listwise entry for {entry.get('query_id')!r} must contain "
                    f"exactly {expected_list_size} candidates and regrets"
                )
            if len(set(candidate_ids)) != len(candidate_ids):
                raise ValueError("listwise candidate ids must be unique")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(float(value))
                for value in regrets
            ):
                raise ValueError("listwise regrets must be finite numbers")
            if list(regrets) != sorted(float(value) for value in regrets):
                raise ValueError("listwise candidates must be ordered by ascending regret")
            for dataset_id in [entry.get("query_id"), *candidate_ids]:
                if dataset_id not in self.cases:
                    raise KeyError(f"unknown dataset id in listwise supervision: {dataset_id}")
        self.cost_strategy = LISTWISE_COST_STRATEGY
        self.sample_costs = tuple(
            _case_shape_workload(self.cases[entry["query_id"]])
            + sum(
                _case_shape_workload(self.cases[dataset_id])
                for dataset_id in entry["candidate_ids"]
            )
            for entry in self.entries
        )
        cost_payload = {
            "strategy": self.cost_strategy,
            "costs_by_dataset_index": list(self.sample_costs),
        }
        self.sample_cost_hash = hashlib.sha256(
            json.dumps(
                cost_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        return {
            "query": self.cases[entry["query_id"]],
            "candidates": [self.cases[dataset_id] for dataset_id in entry["candidate_ids"]],
            "regrets": [float(value) for value in entry["regrets"]],
            "query_id": entry["query_id"],
        }


def collate_listwise(batch: list[dict[str, Any]]) -> dict[str, Any]:
    list_size = len(batch[0]["candidates"]) if batch else 0
    if any(len(item["candidates"]) != list_size for item in batch):
        raise ValueError("all listwise examples in a batch must have equal list size")
    return {
        "query": [item["query"] for item in batch],
        "candidates": [item["candidates"] for item in batch],
        "regrets": [item["regrets"] for item in batch],
        "query_ids": [item["query_id"] for item in batch],
    }


@dataclass(frozen=True)
class ChannelMajorBatch:
    """Padded multivariate batch that preserves every declared channel slot."""

    values: torch.Tensor
    channel_mask: torch.Tensor
    time_mask: torch.Tensor
    channel_ids: tuple[tuple[str, ...], ...]
    sequence_lengths: tuple[int, ...]
    contracts: tuple[TimeSeriesContract, ...]


def prepare_channel_major_batch(
    cases: list[BenchmarkCase],
    max_length: int,
    device: torch.device,
) -> ChannelMajorBatch:
    """Create ``[B, D, T]`` tensors without flattening or collapsing variables.

    Each active variable is normalized independently.  Temporal downsampling,
    when needed, is also independent per variable and therefore cannot cross a
    channel boundary. Empty declared slots and batch padding are all-zero only
    in ``values`` and are distinguished by masks.
    """

    if not cases:
        raise ValueError("cannot prepare an empty case batch")
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    contracts = tuple(
        case.time_series_contract or canonicalize_time_series(case.time_series)
        for case in cases
    )
    selected_indices = tuple(
        select_channel_indices(contract, case.dataset_id)
        for case, contract in zip(cases, contracts, strict=True)
    )
    batch_length = min(max(contract.sequence_length for contract in contracts), max_length)
    max_channels = max(len(indices) for indices in selected_indices)
    values = np.zeros((len(cases), max_channels, batch_length), dtype=np.float32)
    channel_mask = np.zeros((len(cases), max_channels), dtype=np.bool_)
    time_mask = np.zeros((len(cases), max_channels, batch_length), dtype=np.bool_)

    for row, (contract, indices) in enumerate(
        zip(contracts, selected_indices, strict=True)
    ):
        output_length = min(contract.sequence_length, max_length)
        for output_channel, channel_index in enumerate(indices):
            channel = contract.channels[channel_index]
            selected = channel
            if selected.size > max_length:
                indices = np.linspace(0, selected.size - 1, max_length).astype(np.int64)
                selected = selected[indices]
            std = float(selected.std())
            mean = float(selected.mean())
            selected = (selected - mean) / std if std > 1e-8 else selected - mean
            values[row, output_channel, :output_length] = selected
            channel_mask[row, output_channel] = True
            time_mask[row, output_channel, :output_length] = True

    return ChannelMajorBatch(
        values=torch.from_numpy(values).to(device),
        channel_mask=torch.from_numpy(channel_mask).to(device),
        time_mask=torch.from_numpy(time_mask).to(device),
        channel_ids=tuple(
            tuple(contract.channel_ids[index] for index in indices)
            for contract, indices in zip(contracts, selected_indices, strict=True)
        ),
        sequence_lengths=tuple(contract.sequence_length for contract in contracts),
        contracts=contracts,
    )


def prepare_temporal_batch(
    cases: list[BenchmarkCase], max_length: int, device: torch.device
) -> torch.Tensor:
    rows = []
    for case in cases:
        raw_series = case.time_series
        if (
            isinstance(raw_series, (list, tuple))
            and raw_series
            and isinstance(raw_series[0], (list, tuple, np.ndarray))
        ):
            if len(raw_series) != 1:
                raise ValueError(
                    "prepare_temporal_batch supports only the legacy univariate encoder; "
                    "use prepare_channel_major_batch for channel-major data"
                )
            raw_series = raw_series[0]
        values = np.asarray(raw_series, dtype=np.float32).reshape(-1)
        values = values[np.isfinite(values)]
        if values.size == 0:
            values = np.zeros(1, dtype=np.float32)
        if values.size > max_length:
            indices = np.linspace(0, values.size - 1, max_length).astype(np.int64)
            values = values[indices]
        std = float(values.std())
        values = (values - float(values.mean())) / std if std > 1e-8 else values - float(values.mean())
        values = np.pad(values, (0, max_length - values.size))
        rows.append(values[None, :])
    return torch.from_numpy(np.stack(rows)).to(device)


def _text_metadata(case: BenchmarkCase) -> dict[str, Any]:
    metadata = dict(case.meta_features)
    contract = case.time_series_contract or canonicalize_time_series(case.time_series)
    if contract.declared_channel_count > 1:
        metadata.update(
            {
                "length": contract.sequence_length,
                "dimension": contract.declared_channel_count,
                "declared_channels": contract.declared_channel_count,
                "active_channels": contract.active_channel_count,
                "missing_channels": (
                    contract.declared_channel_count - contract.active_channel_count
                ),
                "channel_ids_inferred": contract.channel_ids_inferred,
                "if_univariate": False,
            }
        )
    return metadata


def prepare_text_batch(cases: list[BenchmarkCase], tokenizer, max_length: int, device: torch.device) -> dict[str, torch.Tensor]:
    encoded = tokenizer(
        [format_text_description(_text_metadata(case)) for case in cases],
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return {key: value.to(device) for key, value in encoded.items()}


def prepare_meta_batch(cases: list[BenchmarkCase], device: torch.device) -> torch.Tensor:
    features = [extract_statistical_features(case.time_series) for case in cases]
    return torch.from_numpy(features_to_array(features)).to(device)
