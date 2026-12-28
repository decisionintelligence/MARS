"""Leakage-safe grouped split and compact artifact-index foundations.

This module deliberately accepts only one training benchmark path. Evaluation
files are not part of its API and cannot be consulted during split planning.
The emitted indices contain source references and schema summaries, never raw
series or one copy per detector candidate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data_contract import SCHEMA_VERSION, DataContractError, contract_from_record


SPLIT_SEED = 42
VALIDATION_GROUPS = frozenset({"CalIt2", "Exathlon", "PSM", "TODS"})
EXPECTED_CANDIDATE_COUNT = 39
ARTIFACT_VERSION = "multivariate-grouped-supervision-v1"
SUPERVISION_TOP_K = 5
LIST_SIZE = 8
LISTS_PER_QUERY = 3
HARD_NEGATIVE_RATIO = 0.6
TRANSFER_METRIC = "vus_pr"


class SplitLeakageError(ValueError):
    """Raised when a grouped split would permit source leakage."""


@dataclass(frozen=True)
class GroupedSplitPlan:
    """Compact in-memory plan; index records do not contain raw time series."""

    manifest: dict[str, Any]
    train_index: tuple[dict[str, Any], ...]
    validation_index: tuple[dict[str, Any], ...]


def _dataset_group(record: dict[str, Any]) -> str:
    metadata = record.get("meta_features") or {}
    value = record.get("dataset_name") or metadata.get("dataset_name")
    if value in (None, ""):
        raise DataContractError("record has no dataset_name for grouped splitting")
    return str(value)


def _json_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=True).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _segment_interval(record: dict[str, Any]) -> tuple[int, int] | None:
    segment = record.get("segment_info") or {}
    start = segment.get("start_idx")
    length = segment.get("segment_length", record.get("segment_length"))
    if isinstance(start, bool) or isinstance(length, bool):
        return None
    if not isinstance(start, int) or not isinstance(length, int) or length <= 0:
        return None
    return start, start + length


def _count_overlapping_pairs(intervals: list[tuple[int, int]]) -> int:
    ordered = sorted(intervals)
    count = 0
    for index, (start, end) in enumerate(ordered):
        for other_start, other_end in ordered[:index]:
            if max(start, other_start) < min(end, other_end):
                count += 1
    return count


def _cross_split_overlaps(
    intervals: dict[str, dict[str, list[tuple[int, int]]]],
) -> list[dict[str, Any]]:
    overlaps: list[dict[str, Any]] = []
    for file_name in sorted(set(intervals["train"]) & set(intervals["validation"])):
        for train_interval in intervals["train"][file_name]:
            for validation_interval in intervals["validation"][file_name]:
                if max(train_interval[0], validation_interval[0]) < min(
                    train_interval[1], validation_interval[1]
                ):
                    overlaps.append(
                        {
                            "file_name": file_name,
                            "train_interval": list(train_interval),
                            "validation_interval": list(validation_interval),
                        }
                    )
    return overlaps


def plan_grouped_artifacts(training_data: str | Path) -> GroupedSplitPlan:
    """Stream and validate the fixed grouped split without writing artifacts."""

    source = Path(training_data)
    source_hash = hashlib.sha256()
    train_index: list[dict[str, Any]] = []
    validation_index: list[dict[str, Any]] = []
    groups: dict[str, set[str]] = {"train": set(), "validation": set()}
    files: dict[str, set[str]] = {"train": set(), "validation": set()}
    sample_ids: dict[str, set[str]] = {"train": set(), "validation": set()}
    series_hashes: dict[str, set[str]] = {"train": set(), "validation": set()}
    intervals: dict[str, dict[str, list[tuple[int, int]]]] = {
        "train": defaultdict(list),
        "validation": defaultdict(list),
    }
    group_counts: dict[str, Counter[str]] = {
        "train": Counter(),
        "validation": Counter(),
    }
    candidate_catalog: tuple[str, ...] | None = None

    with source.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            source_hash.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise DataContractError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise DataContractError(f"{source}:{line_number}: expected a JSON object")

            sample_id = str(record.get("sample_id") or record.get("dataset_id") or "")
            if not sample_id:
                raise DataContractError(f"{source}:{line_number}: missing sample_id")
            group = _dataset_group(record)
            split = "validation" if group in VALIDATION_GROUPS else "train"
            if sample_id in sample_ids[split]:
                raise SplitLeakageError(f"duplicate sample_id {sample_id!r} in {split}")
            other_split = "validation" if split == "train" else "train"
            if sample_id in sample_ids[other_split]:
                raise SplitLeakageError(f"sample_id {sample_id!r} crosses split boundaries")

            contract = contract_from_record(record)
            candidates = tuple(sorted(str(item) for item in record.get("candidates") or []))
            if len(candidates) != EXPECTED_CANDIDATE_COUNT or len(set(candidates)) != len(
                candidates
            ):
                raise DataContractError(
                    f"{source}:{line_number}: expected {EXPECTED_CANDIDATE_COUNT} unique candidates, "
                    f"got {len(candidates)}"
                )
            ranks = record.get("candidate_ranks") or {}
            values = record.get("candidate_vus_pr") or {}
            if set(candidates) != set(ranks) or set(candidates) != set(values):
                raise DataContractError(
                    f"{source}:{line_number}: candidate/rank/VUS-PR keys do not match"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                for value in [*ranks.values(), *values.values()]
            ):
                raise DataContractError(
                    f"{source}:{line_number}: candidate ranks and VUS-PR values must be finite numbers"
                )
            if any(not float(value).is_integer() for value in ranks.values()) or sorted(
                int(value) for value in ranks.values()
            ) != list(range(1, EXPECTED_CANDIDATE_COUNT + 1)):
                raise DataContractError(
                    f"{source}:{line_number}: candidate ranks must be exactly 1..{EXPECTED_CANDIDATE_COUNT}"
                )
            if candidate_catalog is None:
                candidate_catalog = candidates
            elif candidates != candidate_catalog:
                raise DataContractError(
                    f"{source}:{line_number}: candidate catalog differs from prior rows"
                )

            file_name = str(record.get("file_name") or "")
            if not file_name:
                raise DataContractError(f"{source}:{line_number}: missing file_name")
            series_hash = _json_hash(record.get("time_series"))
            interval = _segment_interval(record)
            if interval is not None:
                intervals[split][file_name].append(interval)
            segment = record.get("segment_info") or {}
            record_hash = hashlib.sha256(raw_line.rstrip(b"\r\n")).hexdigest()
            index_record = {
                "schema_version": SCHEMA_VERSION,
                "split": split,
                "dataset_id": sample_id,
                "sample_id": sample_id,
                "dataset_name": group,
                "file_name": file_name,
                "source_reference": {
                    "path": str(source.resolve()),
                    "line": line_number,
                    "record_sha256": record_hash,
                },
                "source_line": line_number,
                "source_record_sha256": record_hash,
                "time_series_sha256": series_hash,
                "series": contract.summary(),
                "segment": {
                    "start_idx": segment.get("start_idx"),
                    "segment_length": segment.get(
                        "segment_length", record.get("segment_length")
                    ),
                    "original_length": segment.get("original_length"),
                },
                "candidate_count": len(candidates),
                "candidate_catalog_sha256": _json_hash(candidates),
            }
            (validation_index if split == "validation" else train_index).append(index_record)
            groups[split].add(group)
            files[split].add(file_name)
            sample_ids[split].add(sample_id)
            series_hashes[split].add(series_hash)
            group_counts[split][group] += 1

    missing_validation_groups = sorted(VALIDATION_GROUPS - groups["validation"])
    if missing_validation_groups:
        raise SplitLeakageError(
            f"training data is missing fixed validation groups: {missing_validation_groups}"
        )
    dataset_overlap = sorted(groups["train"] & groups["validation"])
    file_overlap = sorted(files["train"] & files["validation"])
    sample_overlap = sorted(sample_ids["train"] & sample_ids["validation"])
    series_overlap = sorted(series_hashes["train"] & series_hashes["validation"])
    segment_overlaps = _cross_split_overlaps(intervals)
    if dataset_overlap or file_overlap or sample_overlap or series_overlap or segment_overlaps:
        raise SplitLeakageError(
            "grouped split leakage detected: "
            f"datasets={dataset_overlap}, files={file_overlap}, samples={sample_overlap}, "
            f"series_hashes={len(series_overlap)}, segment_overlaps={len(segment_overlaps)}"
        )

    within_split_overlaps = {
        split: sum(_count_overlapping_pairs(items) for items in intervals[split].values())
        for split in ("train", "validation")
    }
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "seed": SPLIT_SEED,
        "split_strategy": "fixed_dataset_group_holdout",
        "validation_groups": sorted(VALIDATION_GROUPS),
        "source": {
            "path": str(source.resolve()),
            "sha256": source_hash.hexdigest(),
            "evaluation_inputs": [],
        },
        "counts": {
            "train": len(train_index),
            "validation": len(validation_index),
            "total": len(train_index) + len(validation_index),
        },
        "dataset_group_counts": {
            split: dict(sorted(group_counts[split].items()))
            for split in ("train", "validation")
        },
        "file_counts": {split: len(files[split]) for split in ("train", "validation")},
        "candidate_catalog": list(candidate_catalog or ()),
        "candidate_count": len(candidate_catalog or ()),
        "leakage_checks": {
            "dataset_group_overlap": dataset_overlap,
            "file_overlap": file_overlap,
            "sample_id_overlap": sample_overlap,
            "time_series_hash_overlap_count": len(series_overlap),
            "overlapping_segment_crossover": segment_overlaps,
            "within_split_overlapping_segment_pairs": within_split_overlaps,
            "passed": True,
        },
        "index_contract": {
            "contains_raw_time_series": False,
            "contains_per_candidate_copies": False,
            "source_reference_fields": ["source_line", "source_record_sha256"],
            "files": {
                "train": "train_index.jsonl",
                "validation": "validation_index.jsonl",
            },
        },
        "supervision": {
            "top_k": SUPERVISION_TOP_K,
            "list_size": LIST_SIZE,
            "lists_per_query": LISTS_PER_QUERY,
            "hard_negative_ratio": HARD_NEGATIVE_RATIO,
            "transfer_metric": TRANSFER_METRIC,
            "partition_local_mining": True,
            "same_file_excluded": True,
            "overlapping_segments_excluded": True,
            "contains_raw_time_series": False,
        },
    }
    return GroupedSplitPlan(
        manifest=manifest,
        train_index=tuple(train_index),
        validation_index=tuple(validation_index),
    )


@dataclass(frozen=True)
class _MiningCase:
    dataset_id: str
    file_name: str
    dataset_name: str
    interval: tuple[int, int] | None
    candidates: tuple[str, ...]
    ranks: dict[str, float]
    vus_pr: dict[str, float]
    profile: tuple[float, ...]

    def top_candidates(self, top_k: int) -> tuple[str, ...]:
        return tuple(
            sorted(
                self.candidates,
                key=lambda candidate: (
                    self.ranks[candidate],
                    -self.vus_pr[candidate],
                    candidate,
                ),
            )[:top_k]
        )


def _finite_number(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    numeric = float(value)
    return numeric if math.isfinite(numeric) else default


def _profile(record: dict[str, Any]) -> tuple[float, ...]:
    contract = contract_from_record(record)
    metadata = record.get("meta_features") or {}
    anomaly_val = _finite_number(metadata.get("anomaly_rate", metadata.get("anomaly_ratio_proxy")))
    return (
        math.log1p(contract.sequence_length),
        math.log1p(contract.declared_channel_count),
        math.log1p(contract.active_channel_count),
        anomaly_val,
        math.log1p(max(0.0, _finite_number(metadata.get("time_steps")))),
        math.log1p(max(0.0, _finite_number(metadata.get("train_lens")))),
        math.log1p(max(0.0, _finite_number(metadata.get("test_lens")))),
    )


def _load_mining_cases(source: Path) -> dict[str, _MiningCase]:
    cases: dict[str, _MiningCase] = {}
    with source.open("rb") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            dataset_id = str(record.get("sample_id") or record.get("dataset_id"))
            candidates = tuple(str(item) for item in record["candidates"])
            cases[dataset_id] = _MiningCase(
                dataset_id=dataset_id,
                file_name=str(record["file_name"]),
                dataset_name=_dataset_group(record),
                interval=_segment_interval(record),
                candidates=candidates,
                ranks={key: float(value) for key, value in record["candidate_ranks"].items()},
                vus_pr={key: float(value) for key, value in record["candidate_vus_pr"].items()},
                profile=_profile(record),
            )
    return cases


def _selection_similarity(first: _MiningCase, second: _MiningCase, top_k: int) -> float:
    first_top = set(first.top_candidates(top_k))
    second_top = set(second.top_candidates(top_k))
    union = first_top | second_top
    top_overlap = len(first_top & second_top) / len(union) if union else 0.0
    common = sorted(set(first.candidates) & set(second.candidates))
    if len(common) < 2:
        rank_similarity = 0.0
    else:
        first_ranks = [first.ranks[candidate] for candidate in common]
        second_ranks = [second.ranks[candidate] for candidate in common]
        first_mean = sum(first_ranks) / len(first_ranks)
        second_mean = sum(second_ranks) / len(second_ranks)
        numerator = sum(
            (left - first_mean) * (right - second_mean)
            for left, right in zip(first_ranks, second_ranks, strict=True)
        )
        first_scale = math.sqrt(sum((value - first_mean) ** 2 for value in first_ranks))
        second_scale = math.sqrt(sum((value - second_mean) ** 2 for value in second_ranks))
        correlation = numerator / (first_scale * second_scale) if first_scale and second_scale else 0.0
        rank_similarity = (correlation + 1.0) / 2.0
    first_families = {candidate.split("_{", 1)[0] for candidate in first_top}
    second_families = {candidate.split("_{", 1)[0] for candidate in second_top}
    family_union = first_families | second_families
    family_overlap = (
        len(first_families & second_families) / len(family_union) if family_union else 0.0
    )
    return 0.55 * top_overlap + 0.30 * rank_similarity + 0.15 * family_overlap


def _transfer_regret(source: _MiningCase, target: _MiningCase, top_k: int) -> float:
    oracle = max(target.vus_pr.values(), default=0.0)
    transferred = max(
        (target.vus_pr.get(candidate, 0.0) for candidate in source.top_candidates(top_k)),
        default=0.0,
    )
    regret = max(0.0, oracle - transferred)
    if oracle <= 1e-12:
        return 0.0 if regret <= 1e-12 else 1.0
    return min(regret / oracle, 1.0)


def _profile_similarity(first: _MiningCase, second: _MiningCase) -> float:
    distance = 0.0
    for left, right in zip(first.profile, second.profile, strict=True):
        scale = max(abs(left), abs(right), 1.0)
        distance += ((left - right) / scale) ** 2
    return 1.0 / (1.0 + math.sqrt(distance))


def _overlapping_source(first: _MiningCase, second: _MiningCase) -> bool:
    if first.file_name != second.file_name:
        return False
    if first.interval is None or second.interval is None:
        return True
    return max(first.interval[0], second.interval[0]) < min(
        first.interval[1], second.interval[1]
    )


def _build_partition_supervision(
    cases: list[_MiningCase],
    *,
    split: str,
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    if len(cases) < LIST_SIZE + 1:
        raise ValueError(
            f"{split} partition has {len(cases)} cases; at least {LIST_SIZE + 1} are required"
        )
    listwise: list[dict[str, Any]] = []
    triplets: list[dict[str, Any]] = []
    ordered = sorted(cases, key=lambda case: case.dataset_id)
    for query_index, query in enumerate(ordered):
        eligible = [
            candidate
            for candidate in ordered
            if candidate.dataset_id != query.dataset_id
            and candidate.file_name != query.file_name
            and not _overlapping_source(query, candidate)
        ]
        if len(eligible) < LIST_SIZE:
            raise ValueError(
                f"query {query.dataset_id!r} has only {len(eligible)} leakage-safe candidates"
            )
        scored = [
            {
                "dataset_id": candidate.dataset_id,
                "regret": _transfer_regret(query, candidate, SUPERVISION_TOP_K),
                "selection_similarity": _selection_similarity(
                    query, candidate, SUPERVISION_TOP_K
                ),
                "profile_similarity": _profile_similarity(query, candidate),
            }
            for candidate in eligible
        ]
        low_regret = sorted(
            scored,
            key=lambda item: (item["regret"], -item["selection_similarity"], item["dataset_id"]),
        )
        for list_index in range(LISTS_PER_QUERY):
            rng = random.Random(SPLIT_SEED * 1_000_003 + query_index * 97 + list_index)
            low_count = max(1, LIST_SIZE // 3)
            low_pool = low_regret[: max(LIST_SIZE, low_count * 3)]
            low_sample = rng.sample(low_pool, low_count)
            used = {item["dataset_id"] for item in low_sample}
            hard_count = min(
                max(1, int(LIST_SIZE * HARD_NEGATIVE_RATIO)),
                LIST_SIZE - low_count,
            )
            hard_pool = sorted(
                (item for item in scored if item["dataset_id"] not in used),
                key=lambda item: (
                    -item["profile_similarity"],
                    -item["regret"],
                    item["dataset_id"],
                ),
            )[: max(LIST_SIZE, hard_count * 3)]
            hard_sample = rng.sample(hard_pool, hard_count)
            used.update(item["dataset_id"] for item in hard_sample)
            remaining = LIST_SIZE - len(low_sample) - len(hard_sample)
            random_pool = [item for item in scored if item["dataset_id"] not in used]
            random_sample = rng.sample(random_pool, remaining) if remaining else []
            selected = sorted(
                low_sample + hard_sample + random_sample,
                key=lambda item: (
                    item["regret"],
                    -item["selection_similarity"],
                    item["dataset_id"],
                ),
            )
            entry = {
                "schema_version": SCHEMA_VERSION,
                "split": split,
                "query_id": query.dataset_id,
                "list_index": list_index,
                "candidate_ids": [item["dataset_id"] for item in selected],
                "regrets": [item["regret"] for item in selected],
                "selection_similarities": [
                    item["selection_similarity"] for item in selected
                ],
                "source_reference_only": True,
            }
            listwise.append(entry)
            triplets.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "split": split,
                    "query_id": query.dataset_id,
                    "positive_id": selected[0]["dataset_id"],
                    "negative_id": selected[-1]["dataset_id"],
                    "positive_regret": selected[0]["regret"],
                    "negative_regret": selected[-1]["regret"],
                    "list_index": list_index,
                    "source_reference_only": True,
                }
            )
    return tuple(listwise), tuple(triplets)


def _canonical_dataset_rows(
    rows: tuple[dict[str, Any], ...], source_sha256: str
) -> tuple[dict[str, Any], ...]:
    output = []
    for row in rows:
        reference = dict(row["source_reference"])
        reference["file_sha256"] = source_sha256
        output.append(
            {
                "schema_version": row["schema_version"],
                "dataset_id": row["dataset_id"],
                "sample_id": row["sample_id"],
                "dataset_name": row["dataset_name"],
                "file_name": row["file_name"],
                "source_reference": reference,
                "series": row["series"],
                "segment": row["segment"],
            }
        )
    return tuple(output)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, rows: tuple[dict[str, Any], ...]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def build_grouped_artifacts(
    training_data: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Atomically write canonical references and partition-local supervision.

    Raw time-series values remain in the immutable source JSONL and occur in no
    emitted artifact. Dataset rows resolve by verified source line and hashes at
    training time. The evaluation JSONL is not accepted by this API.
    """

    plan = plan_grouped_artifacts(training_data)
    source = Path(training_data)
    cases = _load_mining_cases(source)
    train_cases = [cases[row["dataset_id"]] for row in plan.train_index]
    validation_cases = [cases[row["dataset_id"]] for row in plan.validation_index]
    train_listwise, train_triplets = _build_partition_supervision(
        train_cases, split="train"
    )
    validation_listwise, validation_triplets = _build_partition_supervision(
        validation_cases, split="validation"
    )
    source_sha256 = str(plan.manifest["source"]["sha256"])
    train_datasets = _canonical_dataset_rows(plan.train_index, source_sha256)
    validation_datasets = _canonical_dataset_rows(
        plan.validation_index, source_sha256
    )

    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")
    staging = destination.with_name(f".{destination.name}.staging")
    if staging.exists():
        raise FileExistsError(f"staging directory already exists: {staging}")
    staging.parent.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    try:
        emitted = {
            "train_index.jsonl": plan.train_index,
            "validation_index.jsonl": plan.validation_index,
            "train_datasets.jsonl": train_datasets,
            "validation_datasets.jsonl": validation_datasets,
            "train_triplets.jsonl": train_triplets,
            "validation_triplets.jsonl": validation_triplets,
            "train_listwise.jsonl": train_listwise,
            "validation_listwise.jsonl": validation_listwise,
        }
        for name, rows in emitted.items():
            _write_jsonl(staging / name, rows)
        manifest = json.loads(json.dumps(plan.manifest))
        manifest["counts"].update(
            {
                "train_listwise": len(train_listwise),
                "validation_listwise": len(validation_listwise),
                "train_triplets": len(train_triplets),
                "validation_triplets": len(validation_triplets),
            }
        )
        manifest["artifact_files"] = {
            name: {
                "sha256": _file_sha256(staging / name),
                "rows": len(rows),
            }
            for name, rows in sorted(emitted.items())
        }
        (staging / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        staging.replace(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
