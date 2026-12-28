"""Build selection-aware contrastive data from TSAD benchmark JSONL files.

The encoder only sees dataset information. Detector/configuration fields are
kept in case memory records and used to derive supervision labels.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset


FORECASTING_MODELS = {"TimesNet", "PatchTST", "DLinear", "iTransformer", "ArimaDetector"}
RECONSTRUCTION_MODELS = {"AutoEncoder", "AnomalyTransformer", "TranAD", "USAD"}
ISOLATION_MODELS = {"IsolationForest", "LOF", "lofski", "KMeans", "ocsvmski", "loda", "lodaski"}
DENSITY_MODELS = {"KDE", "HBOS", "COPOD"}
WAVELET_MODELS = {"DWT_MLEAD"}
TRANSFORMER_MODELS = {"TimesNet", "PatchTST", "iTransformer", "AnomalyTransformer", "TranAD", "DCdetector"}


@dataclass
class CandidatePerformance:
    """Performance of one detector/config on one benchmark dataset."""

    candidate_id: str
    model_name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    local_rank: float


@dataclass
class BenchmarkDataset:
    """Aggregated benchmark information for one dataset."""

    dataset_id: str
    file_name: str
    time_series: Any
    meta_features: dict[str, Any]
    candidates: dict[str, CandidatePerformance] = field(default_factory=dict)
    _ranked_cache: list[CandidatePerformance] | None = field(default=None, init=False, repr=False)

    def ranked_candidates(self) -> list[CandidatePerformance]:
        if self._ranked_cache is not None:
            return self._ranked_cache

        self._ranked_cache = sorted(
            self.candidates.values(),
            key=lambda item: (item.local_rank, -float(item.metrics.get("vus_pr", 0.0))),
        )
        return self._ranked_cache

    def top_candidates(self, top_k: int) -> list[str]:
        return [item.candidate_id for item in self.ranked_candidates()[:top_k]]


def parse_candidate_id(candidate_id: str) -> tuple[str, dict[str, Any]]:
    """Split `ModelName_{json config}` into model name and configuration."""

    split_at = candidate_id.rfind("_{")
    if split_at < 0:
        return candidate_id, {}

    model_name = candidate_id[:split_at]
    raw_config = candidate_id[split_at + 1 :]
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError:
        config = {}
    return model_name, config


def detector_family(model_name: str) -> str:
    """Coarse detector family used as a mechanism proxy."""

    if model_name in FORECASTING_MODELS:
        return "forecasting"
    if model_name in RECONSTRUCTION_MODELS:
        return "reconstruction"
    if model_name in ISOLATION_MODELS:
        return "isolation"
    if model_name in DENSITY_MODELS:
        return "density"
    if model_name in WAVELET_MODELS:
        return "wavelet"
    if model_name in TRANSFORMER_MODELS:
        return "transformer"
    return "other"


def detector_mechanism_tags(model_name: str, config: dict[str, Any]) -> list[str]:
    """Heuristic mechanism tags for case-memory values."""

    tags: set[str] = {detector_family(model_name)}
    if model_name in TRANSFORMER_MODELS:
        tags.add("attention_or_transformer")
    if any(key in config for key in ("win_size", "window_size", "seq_len", "patch_size")):
        tags.add("window_dependent")
    if model_name in {"TimesNet", "PatchTST", "DLinear", "iTransformer"}:
        tags.add("periodicity_or_forecasting")
    if model_name in {"IsolationForest", "LOF", "lofski", "KMeans", "ocsvmski", "loda", "lodaski"}:
        tags.add("classical_or_isolation")
    return sorted(tags)


def _as_2d_array(time_series: Any) -> np.ndarray:
    arr = np.asarray(time_series, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def extract_meta_features(time_series: Any) -> dict[str, Any]:
    """Extract lightweight dataset information used in the text prompt."""

    arr = _as_2d_array(time_series)
    values = arr[np.isfinite(arr)]
    if values.size == 0:
        values = np.array([0.0])

    length = int(arr.shape[0])
    dims = int(arr.shape[1])
    x = np.arange(length, dtype=np.float64)
    y = np.nanmean(arr, axis=1) if length else np.array([0.0])
    y = np.nan_to_num(y, nan=float(np.nanmean(values)))
    slope = float(np.polyfit(x, y, 1)[0]) if length > 1 else 0.0
    diff = np.diff(y) if length > 1 else np.array([0.0])
    centered = y - float(np.mean(y))
    denom = float(np.dot(centered, centered))

    periodicity = 0.0
    if length >= 8 and denom > 1e-12:
        max_lag = min(length // 2, 256)
        autocorr = [
            float(np.dot(centered[:-lag], centered[lag:]) / denom)
            for lag in range(2, max_lag)
        ]
        periodicity = max(autocorr, default=0.0)

    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    robust_z = np.abs(values - median) / (1.4826 * mad + 1e-8)

    return {
        "length": length,
        "dimension": dims,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "trend_slope": slope,
        "noise_proxy": float(np.std(diff)),
        "periodicity_proxy": periodicity,
        "anomaly_ratio_proxy": float(np.mean(robust_z > 3.5)),
    }


def _safe_id(value: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value)


def _merge_meta_features(time_series: Any, provided_meta: dict[str, Any] | None) -> dict[str, Any]:
    meta_features = extract_meta_features(time_series)
    if not provided_meta:
        return meta_features

    for key, value in provided_meta.items():
        if key == "dataset_name":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            meta_features[key] = value
    return meta_features


def _candidate_metrics_from_record(item: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Normalize supported benchmark schemas into `{candidate_id: metrics}`."""

    if "candidate_metrics" in item:
        return item["candidate_metrics"]

    candidate_ranks = item.get("candidate_ranks", {})
    candidate_vus_pr = item.get("candidate_vus_pr", {})
    candidate_ids = item.get("candidates_sorted_by_rank") or item.get("candidates") or list(candidate_ranks)
    metrics = {}
    for candidate_id in candidate_ids:
        metrics[candidate_id] = {
            "local_rank": float(candidate_ranks.get(candidate_id, math.inf)),
            "vus_pr": float(candidate_vus_pr.get(candidate_id, 0.0)),
        }
    return metrics


def _time_series_from_record(item: dict[str, Any]) -> Any:
    if "time_series" in item:
        return item["time_series"]
    return item["input"]["time_series"]


def load_benchmark(path: str | Path) -> list[BenchmarkDataset]:
    """Load benchmark JSONL.

    New `lm_training_data.jsonl` records already represent sampled windows, so
    `sample_id` is used as the dataset key. Older RL records are grouped by
    `file_name` because each line contains only a candidate subset.
    """

    grouped: dict[str, BenchmarkDataset] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            file_name = item["file_name"]
            group_key = item.get("sample_id") or file_name
            dataset_id = _safe_id(group_key)
            if group_key not in grouped:
                time_series = _time_series_from_record(item)
                grouped[group_key] = BenchmarkDataset(
                    dataset_id=dataset_id,
                    file_name=file_name,
                    time_series=time_series,
                    meta_features=_merge_meta_features(time_series, item.get("meta_features")),
                )

            dataset = grouped[group_key]
            for candidate_id, metrics in _candidate_metrics_from_record(item).items():
                model_name, config = parse_candidate_id(candidate_id)
                local_rank = float(metrics.get("local_rank", math.inf))
                previous = dataset.candidates.get(candidate_id)
                if previous is None or local_rank < previous.local_rank:
                    dataset._ranked_cache = None
                    numeric_metrics = {
                        key: float(value)
                        for key, value in metrics.items()
                        if isinstance(value, (int, float))
                    }
                    dataset.candidates[candidate_id] = CandidatePerformance(
                        candidate_id=candidate_id,
                        model_name=model_name,
                        config=config,
                        metrics=numeric_metrics,
                        local_rank=local_rank,
                    )

    return sorted(grouped.values(), key=lambda dataset: dataset.dataset_id)


def _spearman_from_ranks(ranks_a: list[float], ranks_b: list[float]) -> float:
    if len(ranks_a) < 2:
        return 0.0
    a = np.asarray(ranks_a, dtype=np.float64)
    b = np.asarray(ranks_b, dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def selection_similarity(a: BenchmarkDataset, b: BenchmarkDataset, top_k: int = 3) -> float:
    """Similarity that reflects model-selection behavior, not raw profile only."""

    top_a = set(a.top_candidates(top_k))
    top_b = set(b.top_candidates(top_k))
    union = top_a | top_b
    top_overlap = len(top_a & top_b) / len(union) if union else 0.0

    common = sorted(set(a.candidates) & set(b.candidates))
    rank_similarity = 0.0
    if common:
        ranks_a = [a.candidates[candidate].local_rank for candidate in common]
        ranks_b = [b.candidates[candidate].local_rank for candidate in common]
        rank_similarity = (_spearman_from_ranks(ranks_a, ranks_b) + 1.0) / 2.0

    family_a = {detector_family(item.model_name) for item in a.ranked_candidates()[:top_k]}
    family_b = {detector_family(item.model_name) for item in b.ranked_candidates()[:top_k]}
    family_union = family_a | family_b
    family_overlap = len(family_a & family_b) / len(family_union) if family_union else 0.0

    return 0.55 * top_overlap + 0.30 * rank_similarity + 0.15 * family_overlap


def _candidate_score(dataset: BenchmarkDataset, candidate_id: str, metric: str) -> float:
    candidate = dataset.candidates.get(candidate_id)
    if candidate is None:
        return 0.0
    return float(candidate.metrics.get(metric, 0.0) or 0.0)


def transfer_regret(source: BenchmarkDataset, target: BenchmarkDataset, *, top_k: int = 5, metric: str = "vus_pr") -> float:
    """Normalized regret of transferring source top-k choices to target.

    A low value means the top-performing detectors on ``source`` remain
    competitive on ``target``. Missing candidate ids are treated as zero
    performance, which deliberately penalizes non-transferable selections.
    """

    target_scores = [float(item.metrics.get(metric, 0.0) or 0.0) for item in target.candidates.values()]
    oracle_score = max(target_scores, default=0.0)
    source_top = source.top_candidates(top_k)
    transfer_score = max((_candidate_score(target, candidate_id, metric) for candidate_id in source_top), default=0.0)
    raw_regret = max(0.0, oracle_score - transfer_score)
    if oracle_score <= 1e-12:
        return 0.0 if raw_regret <= 1e-12 else 1.0
    return min(raw_regret / max(oracle_score, 1e-12), 1.0)


def transfer_regret_similarity(
    a: BenchmarkDataset,
    b: BenchmarkDataset,
    *,
    top_k: int = 5,
    metric: str = "vus_pr",
) -> float:
    """Symmetric low-transfer-regret similarity in [0, 1].

    Datasets are close when the top-performing models on one dataset remain
    competitive on the other. This targets model-selection transferability
    rather than surface time-series resemblance.
    """

    regret_ab = transfer_regret(a, b, top_k=top_k, metric=metric)
    regret_ba = transfer_regret(b, a, top_k=top_k, metric=metric)
    return max(0.0, 1.0 - 0.5 * (regret_ab + regret_ba))


def profile_similarity(a: BenchmarkDataset, b: BenchmarkDataset) -> float:
    """A simple raw-profile similarity used only for mining hard negatives."""

    keys = ["length", "dimension", "std", "trend_slope", "noise_proxy", "periodicity_proxy", "anomaly_ratio_proxy"]
    va = np.asarray([float(a.meta_features.get(key, 0.0)) for key in keys], dtype=np.float64)
    vb = np.asarray([float(b.meta_features.get(key, 0.0)) for key in keys], dtype=np.float64)
    scale = np.maximum(np.maximum(np.abs(va), np.abs(vb)), 1.0)
    distance = float(np.linalg.norm((va - vb) / scale))
    return 1.0 / (1.0 + distance)


def build_triplets(
    datasets: list[BenchmarkDataset],
    *,
    top_k: int = 3,
    positives_per_query: int = 2,
    negatives_per_positive: int = 1,
    positive_threshold: float = 0.35,
    negative_threshold: float = 0.15,
    hard_negative_profile_threshold: float = 0.45,
    candidate_pool_size: int = 512,
    seed: int = 13,
    similarity_mode: str = "selection",
    transfer_metric: str = "vus_pr",
) -> list[dict[str, Any]]:
    """Create query/positive/negative triplets for contrastive training."""

    rng = random.Random(seed)
    triplets: list[dict[str, Any]] = []
    if len(datasets) < 3:
        return triplets

    all_indices = list(range(len(datasets)))
    file_index: dict[str, list[int]] = defaultdict(list)
    top_candidate_index: dict[str, list[int]] = defaultdict(list)
    top_family_index: dict[str, list[int]] = defaultdict(list)
    for index, dataset in enumerate(datasets):
        file_index[dataset.file_name].append(index)
        for candidate in dataset.ranked_candidates()[:top_k]:
            top_candidate_index[candidate.candidate_id].append(index)
            top_family_index[detector_family(candidate.model_name)].append(index)

    if similarity_mode not in {"selection", "transfer_regret"}:
        raise ValueError(f"Unknown similarity_mode: {similarity_mode}")

    def score_selection_similarity(query: BenchmarkDataset, case: BenchmarkDataset) -> float:
        if similarity_mode == "transfer_regret":
            return transfer_regret_similarity(query, case, top_k=top_k, metric=transfer_metric)
        return selection_similarity(query, case, top_k=top_k)

    for query_index, query in enumerate(datasets):
        # Same-source windows are near duplicates and make the contrastive task
        # collapse into file identity matching. Exclude them from mining.
        excluded_indices = set(file_index[query.file_name])
        candidate_indices: set[int] = set()
        for candidate in query.ranked_candidates()[:top_k]:
            candidate_indices.update(top_candidate_index[candidate.candidate_id])
            candidate_indices.update(top_family_index[detector_family(candidate.model_name)])

        candidate_indices.difference_update(excluded_indices)
        if len(candidate_indices) > candidate_pool_size:
            candidate_indices = set(rng.sample(list(candidate_indices), candidate_pool_size))

        if len(candidate_indices) < candidate_pool_size:
            fill_count = min(candidate_pool_size - len(candidate_indices), len(datasets) - 1)
            random_fill = rng.sample(all_indices, fill_count)
            candidate_indices.update(index for index in random_fill if index not in excluded_indices)

        scored = []
        for case_index in candidate_indices:
            case = datasets[case_index]
            scored.append(
                {
                    "dataset": case,
                    "selection_similarity": score_selection_similarity(query, case),
                    "profile_similarity": profile_similarity(query, case),
                }
            )

        positives = [item for item in scored if item["selection_similarity"] >= positive_threshold]
        if not positives:
            positives = sorted(scored, key=lambda item: item["selection_similarity"], reverse=True)[:positives_per_query]
        else:
            positives = sorted(positives, key=lambda item: item["selection_similarity"], reverse=True)

        easy_negatives = [item for item in scored if item["selection_similarity"] <= negative_threshold]
        hard_negatives = [
            item
            for item in easy_negatives
            if item["profile_similarity"] >= hard_negative_profile_threshold
        ]
        hard_negatives = sorted(
            hard_negatives,
            key=lambda item: (item["profile_similarity"], -item["selection_similarity"]),
            reverse=True,
        )
        easy_negatives = sorted(easy_negatives, key=lambda item: item["selection_similarity"])
        if not easy_negatives:
            easy_negatives = sorted(scored, key=lambda item: item["selection_similarity"])

        for positive in positives[:positives_per_query]:
            for _ in range(negatives_per_positive):
                if hard_negatives and rng.random() < 0.7:
                    negative = rng.choice(hard_negatives[: min(16, len(hard_negatives))])
                    negative_kind = "hard_profile_similar"
                else:
                    negative = rng.choice(easy_negatives[: min(32, len(easy_negatives))])
                    negative_kind = "easy_selection_dissimilar"

                triplets.append(
                    {
                        "query_id": query.dataset_id,
                        "positive_id": positive["dataset"].dataset_id,
                        "negative_id": negative["dataset"].dataset_id,
                        "positive_selection_similarity": positive["selection_similarity"],
                        "negative_selection_similarity": negative["selection_similarity"],
                        "negative_profile_similarity": negative["profile_similarity"],
                        "negative_kind": negative_kind,
                    }
                )

    rng.shuffle(triplets)
    return triplets


def build_listwise_data(
    datasets: list[BenchmarkDataset],
    *,
    list_size: int = 8,
    top_k: int = 5,
    metric: str = "vus_pr",
    seed: int = 13,
    hard_negative_ratio: float = 0.6,
) -> list[dict[str, Any]]:
    """Build listwise ranking data with transfer regret supervision.

    For each query dataset, constructs a ranked list of ``list_size`` candidate
    datasets mixing low-regret (similar selection), hard-negative (similar
    profile but high regret), and random candidates.  The list is sorted by
    ascending transfer regret so the first entry is the best transfer target.

    Parameters
    ----------
    datasets:
        All benchmark datasets.
    list_size:
        Number of candidates per query list.
    top_k:
        Top-k detectors used to compute transfer regret.
    metric:
        Performance metric name for regret computation.
    seed:
        Random seed for reproducibility.
    hard_negative_ratio:
        Fraction of negatives mined as profile-similar / high-regret hard
        negatives.  The remainder are filled with random negatives.
    """

    rng = random.Random(seed)
    lists: list[dict[str, Any]] = []
    if len(datasets) < list_size + 1:
        return lists

    all_indices = list(range(len(datasets)))

    for query_index, query in enumerate(datasets):
        # Exclude the query itself and same-source near-duplicates.
        excluded = {query_index}
        for idx, ds in enumerate(datasets):
            if ds.file_name == query.file_name:
                excluded.add(idx)

        candidate_indices = [i for i in all_indices if i not in excluded]
        if len(candidate_indices) < list_size:
            continue

        # Score every candidate with regret, selection similarity, and profile
        # similarity so we can rank and bucket them.
        scored = []
        for case_index in candidate_indices:
            case = datasets[case_index]
            regret = transfer_regret(query, case, top_k=top_k, metric=metric)
            sel_sim = selection_similarity(query, case, top_k=top_k)
            prof_sim = profile_similarity(query, case)
            scored.append(
                {
                    "dataset_id": case.dataset_id,
                    "regret": regret,
                    "selection_similarity": sel_sim,
                    "profile_similarity": prof_sim,
                }
            )

        # Low-regret bucket: the best transfer candidates (smallest regret).
        low_regret = sorted(scored, key=lambda item: item["regret"])
        low_regret_count = max(1, list_size // 3)
        low_regret_picks = low_regret[: max(low_regret_count * 2, list_size)]
        low_regret_sample = rng.sample(
            low_regret_picks, min(low_regret_count, len(low_regret_picks))
        )

        # Hard negatives: profile-similar but high-regret datasets.
        remaining = [item for item in scored if item not in low_regret_sample]
        hard_count = max(1, int(list_size * hard_negative_ratio))
        # Sort by profile similarity descending, then regret descending to pick
        # cases that look alike but perform very differently.
        hard_candidates = sorted(
            remaining,
            key=lambda item: (item["profile_similarity"], item["regret"]),
            reverse=True,
        )
        hard_count = min(hard_count, len(hard_candidates))
        hard_picks = hard_candidates[: max(hard_count * 2, list_size)]
        hard_sample = rng.sample(hard_picks, min(hard_count, len(hard_picks)))

        # Random negatives fill the rest.
        used_ids = {item["dataset_id"] for item in low_regret_sample} | {
            item["dataset_id"] for item in hard_sample
        }
        random_pool = [item for item in scored if item["dataset_id"] not in used_ids]
        remaining_slots = list_size - len(low_regret_sample) - len(hard_sample)
        if remaining_slots > 0 and random_pool:
            random_sample = rng.sample(
                random_pool, min(remaining_slots, len(random_pool))
            )
        else:
            random_sample = []

        # Combine all buckets and sort by ascending regret for ground truth.
        final_list = low_regret_sample + hard_sample + random_sample
        final_list = sorted(final_list, key=lambda item: item["regret"])

        # Pad with lowest-regret candidates if we somehow ended up short.
        if len(final_list) < list_size:
            for item in low_regret:
                if len(final_list) >= list_size:
                    break
                if item["dataset_id"] not in {x["dataset_id"] for x in final_list}:
                    final_list.append(item)
            final_list = sorted(final_list, key=lambda item: item["regret"])

        lists.append(
            {
                "query_id": query.dataset_id,
                "candidate_ids": [item["dataset_id"] for item in final_list],
                "regrets": [item["regret"] for item in final_list],
                "selection_similarities": [item["selection_similarity"] for item in final_list],
            }
        )

    rng.shuffle(lists)
    return lists


class SelectionListwiseDataset(Dataset):
    """Dataset that yields query + ranked candidate lists for listwise training."""

    def __init__(
        self,
        datasets_path: str | Path,
        listwise_path: str | Path,
        *,
        max_samples: int | None = None,
        seed: int = 13,
    ) -> None:
        datasets = read_jsonl(datasets_path)
        self.datasets = {record["dataset_id"]: record for record in datasets}
        listwise = read_jsonl(listwise_path)
        random.Random(seed).shuffle(listwise)
        if max_samples is not None:
            listwise = listwise[:max_samples]
        self.listwise = listwise

    def __len__(self) -> int:
        return len(self.listwise)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.listwise[index]
        return {
            "query": self.datasets[entry["query_id"]],
            "candidates": [self.datasets[cid] for cid in entry["candidate_ids"]],
            "regrets": entry["regrets"],
            "selection_similarities": entry["selection_similarities"],
        }


def collate_listwise(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate listwise samples into a batch."""
    return {
        "query": [item["query"] for item in items],
        "candidates": [item["candidates"] for item in items],
        "regrets": [item["regrets"] for item in items],
        "selection_similarities": [item["selection_similarities"] for item in items],
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def dataset_to_record(dataset: BenchmarkDataset, top_k: int) -> dict[str, Any]:
    ranked = dataset.ranked_candidates()
    return {
        "dataset_id": dataset.dataset_id,
        "file_name": dataset.file_name,
        "time_series": dataset.time_series,
        "meta_features": dataset.meta_features,
        "top_candidates": [item.candidate_id for item in ranked[:top_k]],
        "ranked_candidates": [
            {
                "candidate_id": item.candidate_id,
                "model_name": item.model_name,
                "family": detector_family(item.model_name),
                "mechanism_tags": detector_mechanism_tags(item.model_name, item.config),
                "config": item.config,
                "metrics": item.metrics,
                "local_rank": item.local_rank,
            }
            for item in ranked
        ],
    }


def case_memory_records(datasets: list[BenchmarkDataset]) -> list[dict[str, Any]]:
    records = []
    for dataset in datasets:
        for candidate in dataset.ranked_candidates():
            records.append(
                {
                    "case_id": f"{dataset.dataset_id}::{candidate.candidate_id}",
                    "dataset_id": dataset.dataset_id,
                    "dataset_information": {
                        "file_name": dataset.file_name,
                        "time_series": dataset.time_series,
                        "meta_features": dataset.meta_features,
                    },
                    "detector_information": {
                        "model_name": candidate.model_name,
                        "family": detector_family(candidate.model_name),
                        "mechanism_tags": detector_mechanism_tags(candidate.model_name, candidate.config),
                    },
                    "configuration": candidate.config,
                    "performance": {
                        **candidate.metrics,
                        "local_rank": candidate.local_rank,
                    },
                }
            )
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_selection_files(args: argparse.Namespace) -> None:
    datasets = load_benchmark(args.benchmark)

    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / "datasets.jsonl", [dataset_to_record(dataset, args.top_k) for dataset in datasets])
    write_jsonl(output_dir / "case_memory.jsonl", case_memory_records(datasets))

    stats: dict[str, Any] = {
        "num_datasets": len(datasets),
        "num_case_memory_records": sum(len(dataset.candidates) for dataset in datasets),
        "top_k": args.top_k,
        "mode": args.mode,
    }

    if args.mode == "triplet":
        triplets = build_triplets(
            datasets,
            top_k=args.top_k,
            positives_per_query=args.positives_per_query,
            negatives_per_positive=args.negatives_per_positive,
            positive_threshold=args.positive_threshold,
            negative_threshold=args.negative_threshold,
            hard_negative_profile_threshold=args.hard_negative_profile_threshold,
            candidate_pool_size=args.candidate_pool_size,
            seed=args.seed,
            similarity_mode=args.similarity_mode,
            transfer_metric=args.transfer_metric,
        )
        write_jsonl(output_dir / "triplets.jsonl", triplets)
        stats["num_triplets"] = len(triplets)
        stats["candidate_pool_size"] = args.candidate_pool_size
        stats["similarity_mode"] = args.similarity_mode
        stats["transfer_metric"] = args.transfer_metric
    elif args.mode == "listwise":
        listwise = build_listwise_data(
            datasets,
            list_size=args.list_size,
            top_k=args.top_k,
            metric=args.transfer_metric,
            seed=args.seed,
            hard_negative_ratio=args.hard_negative_ratio,
        )
        write_jsonl(output_dir / "listwise.jsonl", listwise)
        stats["num_listwise"] = len(listwise)
        stats["list_size"] = args.list_size
        stats["hard_negative_ratio"] = args.hard_negative_ratio
        stats["transfer_metric"] = args.transfer_metric
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, help="Path to benchmark JSONL, e.g. cc/code/lm_training_data.jsonl.")
    parser.add_argument("--output_dir", required=True, help="Directory for datasets/triplets/case_memory JSONL files.")
    parser.add_argument(
        "--mode",
        choices=["triplet", "listwise"],
        default="triplet",
        help="Data building mode. triplet builds contrastive triplets; listwise builds ranked lists.",
    )
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--positives_per_query", type=int, default=8)
    parser.add_argument("--negatives_per_positive", type=int, default=2)
    parser.add_argument("--positive_threshold", type=float, default=0.25)
    parser.add_argument("--negative_threshold", type=float, default=0.20)
    parser.add_argument("--hard_negative_profile_threshold", type=float, default=0.45)
    parser.add_argument(
        "--candidate_pool_size",
        type=int,
        default=512,
        help="Approximate mining pool per query. Keeps large sample-level benchmarks fast.",
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--similarity_mode",
        choices=["selection", "transfer_regret"],
        default="selection",
        help="Triplet mining similarity. transfer_regret treats datasets as close when top models transfer with low regret.",
    )
    parser.add_argument("--transfer_metric", default="vus_pr", help="Metric used to compute transfer regret.")
    # --- listwise-specific args ---
    parser.add_argument("--list_size", type=int, default=8, help="Number of candidates per listwise query.")
    parser.add_argument(
        "--hard_negative_ratio",
        type=float,
        default=0.6,
        help="Fraction of list slots filled with profile-similar / high-regret hard negatives.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    build_selection_files(parse_args())

