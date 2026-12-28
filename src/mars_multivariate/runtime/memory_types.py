"""Shared immutable retrieval records and base-rate utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .data import BenchmarkDataset, CandidatePerformance


@dataclass(frozen=True)
class RetrievedCase:
    dataset_id: str
    file_name: str
    retrieval_score: float
    top_candidates: list[str]
    ranked_candidates: list[CandidatePerformance]
    meta_features: dict[str, Any]


def candidate_family(candidate_id: str) -> str:
    return candidate_id.split("_{", 1)[0].split("{", 1)[0].rstrip("_")


@dataclass(frozen=True)
class BaseRates:
    candidate: dict[str, float]
    family: dict[str, float]
    global_mean: float

    def base_rate_for(self, candidate_id: str) -> float:
        return self.candidate.get(
            candidate_id,
            self.family.get(candidate_family(candidate_id), self.global_mean),
        )


def compute_base_rates(datasets: list[BenchmarkDataset], *, top_k: int = 5) -> BaseRates:
    candidate_top: dict[str, int] = {}
    candidate_seen: dict[str, int] = {}
    family_top: dict[str, int] = {}
    family_seen: dict[str, int] = {}
    for dataset in datasets:
        ranked = dataset.ranked_candidates()
        top_ids = {item.candidate_id for item in ranked[:top_k]}
        for item in ranked:
            family = candidate_family(item.candidate_id)
            candidate_seen[item.candidate_id] = candidate_seen.get(item.candidate_id, 0) + 1
            family_seen[family] = family_seen.get(family, 0) + 1
            if item.candidate_id in top_ids:
                candidate_top[item.candidate_id] = candidate_top.get(item.candidate_id, 0) + 1
                family_top[family] = family_top.get(family, 0) + 1
    candidate = {key: candidate_top.get(key, 0) / count for key, count in candidate_seen.items()}
    family = {key: family_top.get(key, 0) / count for key, count in family_seen.items()}
    mean = sum(candidate.values()) / len(candidate) if candidate else 1.0
    return BaseRates(candidate, family, mean)
