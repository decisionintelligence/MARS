"""Canonical, leakage-neutral time-series schema and streaming dataset audit.

The canonical orientation is channel-major: ``[declared_channels, time]``.  A
plain one-dimensional list remains the supported univariate shorthand.  Empty
trailing channel slots are represented explicitly by ``active_mask=False``;
they are never removed, filled, or mistaken for constant channels.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA_VERSION = "agentic-selection-timeseries-v1"


class DataContractError(ValueError):
    """Raised when a record cannot be represented without losing information."""


@dataclass(frozen=True)
class TimeSeriesContract:
    """Validated channel-major representation of one univariate or MTS sample."""

    channels: tuple[np.ndarray, ...]
    channel_ids: tuple[str, ...]
    active_mask: tuple[bool, ...]
    sequence_length: int
    channel_ids_inferred: bool
    input_was_univariate: bool
    timestamps: tuple[float, ...] | None = None

    @property
    def declared_channel_count(self) -> int:
        return len(self.channels)

    @property
    def active_channel_count(self) -> int:
        return sum(self.active_mask)

    @property
    def empty_channel_indices(self) -> tuple[int, ...]:
        return tuple(index for index, active in enumerate(self.active_mask) if not active)

    @property
    def sampling_is_regular(self) -> bool | None:
        if self.timestamps is None or len(self.timestamps) < 3:
            return None
        differences = np.diff(np.asarray(self.timestamps, dtype=np.float64))
        return bool(np.allclose(differences, differences[0], rtol=1e-6, atol=1e-12))

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-safe schema summary without raw values."""

        return {
            "schema_version": SCHEMA_VERSION,
            "orientation": "channel_major",
            "declared_channel_count": self.declared_channel_count,
            "active_channel_count": self.active_channel_count,
            "sequence_length": self.sequence_length,
            "channel_ids": list(self.channel_ids),
            "channel_ids_inferred": self.channel_ids_inferred,
            "active_mask": list(self.active_mask),
            "empty_channel_indices": list(self.empty_channel_indices),
            "input_was_univariate": self.input_was_univariate,
            "timestamps_present": self.timestamps is not None,
            "sampling_is_regular": self.sampling_is_regular,
        }


def infer_channel_ids(count: int) -> tuple[str, ...]:
    """Return stable ordinal channel identifiers for data without names."""

    if count <= 0:
        raise DataContractError("declared channel count must be positive")
    width = max(3, len(str(count - 1)))
    return tuple(f"channel_{index:0{width}d}" for index in range(count))


def canonicalize_time_series(
    time_series: Any,
    *,
    declared_channels: int | None = None,
    declared_length: int | None = None,
    channel_names: Iterable[str] | None = None,
    timestamps: Iterable[float] | None = None,
) -> TimeSeriesContract:
    """Validate a series without flattening, transposing, or imputing channels.

    Active channels must be non-empty, numeric, finite, and equal length. Empty
    channels are accepted only as a trailing run of declared slots. Constant
    active channels are valid.  ``declared_length`` applies only to active
    channels because empty slots intentionally carry no observations.
    """

    if isinstance(time_series, np.ndarray):
        if time_series.ndim not in (1, 2):
            raise DataContractError("time_series must be one- or two-dimensional")
        time_series = time_series.tolist()
    if not isinstance(time_series, (list, tuple)) or not time_series:
        raise DataContractError("time_series must be a non-empty list")

    input_was_univariate = not isinstance(time_series[0], (list, tuple, np.ndarray))
    raw_channels = [time_series] if input_was_univariate else list(time_series)
    if any(not isinstance(channel, (list, tuple, np.ndarray)) for channel in raw_channels):
        raise DataContractError("time_series must be uniformly one- or two-dimensional")

    count = len(raw_channels)
    if declared_channels is not None:
        if isinstance(declared_channels, bool) or not isinstance(declared_channels, int):
            raise DataContractError("declared channel count must be an integer")
        if declared_channels != count:
            raise DataContractError(
                f"declared channel count {declared_channels} does not match {count} slots"
            )

    arrays: list[np.ndarray] = []
    active_mask: list[bool] = []
    seen_empty = False
    active_length: int | None = None
    for index, raw_channel in enumerate(raw_channels):
        values = list(raw_channel)
        if not values:
            seen_empty = True
            arrays.append(np.empty(0, dtype=np.float64))
            active_mask.append(False)
            continue
        if seen_empty:
            raise DataContractError(
                f"active channel {index} follows an empty slot; empty channels must be trailing"
            )
        numeric: list[float] = []
        for position, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise DataContractError(
                    f"channel {index} value {position} is not numeric: {value!r}"
                )
            number = float(value)
            if not math.isfinite(number):
                raise DataContractError(
                    f"channel {index} value {position} is not finite: {value!r}"
                )
            numeric.append(number)
        array = np.asarray(numeric, dtype=np.float64)
        if active_length is None:
            active_length = int(array.size)
        elif array.size != active_length:
            raise DataContractError(
                f"active channel {index} has length {array.size}; expected {active_length}"
            )
        arrays.append(array)
        active_mask.append(True)

    if active_length is None:
        raise DataContractError("time_series has no active channels")
    if declared_length is not None:
        if isinstance(declared_length, bool) or not isinstance(declared_length, int):
            raise DataContractError("declared sequence length must be an integer")
        if declared_length != active_length:
            raise DataContractError(
                f"declared sequence length {declared_length} does not match active length {active_length}"
            )

    if channel_names is None:
        identifiers = infer_channel_ids(count)
        inferred = True
    else:
        identifiers = tuple(str(name) for name in channel_names)
        if len(identifiers) != count:
            raise DataContractError(
                f"received {len(identifiers)} channel names for {count} declared slots"
            )
        if any(not name for name in identifiers) or len(set(identifiers)) != count:
            raise DataContractError("channel names must be non-empty and unique")
        inferred = False

    canonical_timestamps: tuple[float, ...] | None = None
    if timestamps is not None:
        timestamp_values = tuple(timestamps)
        if len(timestamp_values) != active_length:
            raise DataContractError(
                f"received {len(timestamp_values)} timestamps for active length {active_length}"
            )
        converted: list[float] = []
        for index, value in enumerate(timestamp_values):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise DataContractError(f"timestamp {index} is not numeric: {value!r}")
            number = float(value)
            if not math.isfinite(number):
                raise DataContractError(f"timestamp {index} is not finite: {value!r}")
            converted.append(number)
        if any(right <= left for left, right in zip(converted, converted[1:])):
            raise DataContractError("timestamps must be strictly increasing")
        canonical_timestamps = tuple(converted)

    return TimeSeriesContract(
        channels=tuple(arrays),
        channel_ids=identifiers,
        active_mask=tuple(active_mask),
        sequence_length=active_length,
        channel_ids_inferred=inferred,
        input_was_univariate=input_was_univariate,
        timestamps=canonical_timestamps,
    )


def contract_from_record(record: dict[str, Any]) -> TimeSeriesContract:
    """Build the canonical contract from supported benchmark fields."""

    metadata = record.get("meta_features") or {}
    names = record.get("channel_names") or metadata.get("channel_names")
    timestamps = record.get("timestamps")
    if timestamps is None:
        timestamps = metadata.get("timestamps")
    declared_channels = record.get("num_channels")
    declared_length = record.get("segment_length")
    if declared_length is None:
        declared_length = (record.get("segment_info") or {}).get("segment_length")
    return canonicalize_time_series(
        record.get("time_series"),
        declared_channels=declared_channels,
        declared_length=declared_length,
        channel_names=names,
        timestamps=timestamps,
    )


@dataclass(frozen=True)
class DatasetAudit:
    """JSON-safe audit plus identity sets used for cross-file leakage checks."""

    report: dict[str, Any]
    sample_ids: frozenset[str]
    file_names: frozenset[str]
    dataset_groups: frozenset[str]
    series_hashes: frozenset[str]
    candidate_catalog: frozenset[str]


def _counter_dict(counter: Counter[Any]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items(), key=lambda item: str(item[0]))}


def _dataset_group(record: dict[str, Any]) -> str:
    metadata = record.get("meta_features") or {}
    value = record.get("dataset_name") or metadata.get("dataset_name")
    return str(value) if value not in (None, "") else "<missing>"


def audit_jsonl(path: str | Path) -> DatasetAudit:
    """Stream one JSONL benchmark and report schema, shape, and quality facts."""

    source = Path(path)
    file_hash = hashlib.sha256()
    row_count = 0
    keysets: Counter[str] = Counter()
    field_presence: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    file_counts: Counter[str] = Counter()
    declared_channel_counts: Counter[int] = Counter()
    active_channel_counts: Counter[int] = Counter()
    sequence_lengths: Counter[int] = Counter()
    candidate_counts: Counter[int] = Counter()
    unique_candidate_counts: Counter[int] = Counter()
    meta_nonfinite: Counter[str] = Counter()
    invalid_contracts: list[dict[str, Any]] = []
    duplicate_sample_ids = 0
    duplicate_series = 0
    rows_with_empty_channels = 0
    empty_channel_count = 0
    ragged_rows = 0
    constant_channel_count = 0
    active_channel_count = 0
    candidate_key_mismatch_rows = 0
    duplicate_candidate_rows = 0
    nonfinite_candidate_values = 0
    sample_ids: set[str] = set()
    file_names: set[str] = set()
    dataset_groups: set[str] = set()
    series_hashes: set[str] = set()
    candidate_catalog: set[str] = set()

    with source.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            file_hash.update(raw_line)
            if not raw_line.strip():
                continue
            row_count += 1
            try:
                record = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                invalid_contracts.append({"line": line_number, "error": f"invalid JSON: {exc}"})
                continue
            if not isinstance(record, dict):
                invalid_contracts.append({"line": line_number, "error": "row is not a JSON object"})
                continue

            keysets[",".join(sorted(record))] += 1
            field_presence.update(record.keys())
            sample_id = str(record.get("sample_id") or record.get("dataset_id") or "")
            if sample_id in sample_ids:
                duplicate_sample_ids += 1
            sample_ids.add(sample_id)
            file_name = str(record.get("file_name") or "")
            file_names.add(file_name)
            file_counts[file_name] += 1
            group = _dataset_group(record)
            dataset_groups.add(group)
            dataset_counts[group] += 1

            try:
                contract = contract_from_record(record)
            except DataContractError as exc:
                invalid_contracts.append({"line": line_number, "sample_id": sample_id, "error": str(exc)})
                continue
            declared_channel_counts[contract.declared_channel_count] += 1
            active_channel_counts[contract.active_channel_count] += 1
            sequence_lengths[contract.sequence_length] += 1
            active_channel_count += contract.active_channel_count
            if contract.empty_channel_indices:
                rows_with_empty_channels += 1
                empty_channel_count += len(contract.empty_channel_indices)
                ragged_rows += 1
            constant_channel_count += sum(
                bool(channel.size and np.max(channel) == np.min(channel))
                for channel, active in zip(contract.channels, contract.active_mask, strict=True)
                if active
            )

            series_hash = hashlib.sha256(
                json.dumps(record.get("time_series"), separators=(",", ":"), allow_nan=True).encode("utf-8")
            ).hexdigest()
            if series_hash in series_hashes:
                duplicate_series += 1
            series_hashes.add(series_hash)

            metadata = record.get("meta_features") or {}
            if isinstance(metadata, dict):
                for key, value in metadata.items():
                    if isinstance(value, float) and not math.isfinite(value):
                        meta_nonfinite[str(key)] += 1

            candidates = list(record.get("candidates") or [])
            ranks = record.get("candidate_ranks") or {}
            values = record.get("candidate_vus_pr") or {}
            candidate_counts[len(candidates)] += 1
            unique_candidate_counts[len(set(candidates))] += 1
            candidate_catalog.update(str(item) for item in candidates)
            if len(candidates) != len(set(candidates)):
                duplicate_candidate_rows += 1
            if set(candidates) != set(ranks) or set(candidates) != set(values):
                candidate_key_mismatch_rows += 1
            for value in [*ranks.values(), *values.values()]:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    nonfinite_candidate_values += 1

    report = {
        "schema_version": SCHEMA_VERSION,
        "source": str(source.resolve()),
        "source_sha256": file_hash.hexdigest(),
        "row_count": row_count,
        "keysets": _counter_dict(keysets),
        "field_presence": _counter_dict(field_presence),
        "dataset_group_counts": _counter_dict(dataset_counts),
        "file_count": len(file_names),
        "file_row_counts": _counter_dict(file_counts),
        "declared_channel_count_distribution": _counter_dict(declared_channel_counts),
        "active_channel_count_distribution": _counter_dict(active_channel_counts),
        "sequence_length_distribution": _counter_dict(sequence_lengths),
        "rows_with_empty_channels": rows_with_empty_channels,
        "empty_channel_count": empty_channel_count,
        "ragged_rows": ragged_rows,
        "active_channel_count": active_channel_count,
        "constant_channel_count": constant_channel_count,
        "metadata_nonfinite_counts": _counter_dict(meta_nonfinite),
        "candidate_count_distribution": _counter_dict(candidate_counts),
        "unique_candidate_count_distribution": _counter_dict(unique_candidate_counts),
        "global_candidate_count": len(candidate_catalog),
        "duplicate_candidate_rows": duplicate_candidate_rows,
        "candidate_key_mismatch_rows": candidate_key_mismatch_rows,
        "nonfinite_candidate_values": nonfinite_candidate_values,
        "duplicate_sample_ids": duplicate_sample_ids,
        "duplicate_series_hashes": duplicate_series,
        "invalid_contract_count": len(invalid_contracts),
        "invalid_contracts": invalid_contracts[:100],
    }
    return DatasetAudit(
        report=report,
        sample_ids=frozenset(sample_ids),
        file_names=frozenset(file_names),
        dataset_groups=frozenset(dataset_groups),
        series_hashes=frozenset(series_hashes),
        candidate_catalog=frozenset(candidate_catalog),
    )


def audit_train_evaluation(train_path: str | Path, evaluation_path: str | Path) -> dict[str, Any]:
    """Audit both files and report exact train/evaluation leakage intersections."""

    train = audit_jsonl(train_path)
    evaluation = audit_jsonl(evaluation_path)
    return {
        "schema_version": SCHEMA_VERSION,
        "train": train.report,
        "evaluation": evaluation.report,
        "overlap": {
            "sample_ids": sorted(train.sample_ids & evaluation.sample_ids),
            "file_names": sorted(train.file_names & evaluation.file_names),
            "dataset_groups": sorted(train.dataset_groups & evaluation.dataset_groups),
            "series_hash_count": len(train.series_hashes & evaluation.series_hashes),
            "candidate_catalog_overlap_count": len(
                train.candidate_catalog & evaluation.candidate_catalog
            ),
            "train_only_candidate_count": len(
                train.candidate_catalog - evaluation.candidate_catalog
            ),
            "evaluation_only_candidate_count": len(
                evaluation.candidate_catalog - train.candidate_catalog
            ),
        },
    }
