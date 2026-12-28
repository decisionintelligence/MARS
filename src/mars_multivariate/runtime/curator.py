"""Multivariate zero-leakage Curator (Equations 4-6) builder and runtime wrapper."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_model_selection.curator import (
    ARTIFACT_KIND,
    Curator,
    CuratorRule,
    CuratorRuleBank,
    build_curator_rule_bank,
    curator_signature,
    is_curator_artifact,
)

from ..data_contract import DataContractError, contract_from_record
from ..training.artifacts import VALIDATION_GROUPS
from .skillhub_builder import (
    EXPECTED_CANDIDATE_COUNT,
    M_EVALUATION_GROUPS,
    _validate_candidates,
)

__all__ = [
    "ARTIFACT_KIND",
    "Curator",
    "CuratorRule",
    "CuratorRuleBank",
    "build_multivariate_curator_rules",
    "curator_signature",
    "is_curator_artifact",
    "write_multivariate_curator_rules",
]


def build_multivariate_curator_rules(
    training_data: str | Path,
    *,
    min_support: int = 5,
    regret_threshold: float = 0.30,
    top_k_selection: int = 5,
    min_selection_rate: float = 0.20,
    min_failure_rate: float = 0.20,
) -> CuratorRuleBank:
    """Build a strictly train-only Equation (4)-(6) CuratorRuleBank for multivariate M."""
    source = Path(training_data)
    source_hash = hashlib.sha256()
    source_rows = 0
    excluded_validation_rows = 0
    source_group_counts: Counter[str] = Counter()
    included_group_counts: Counter[str] = Counter()
    candidate_catalog: tuple[str, ...] | None = None
    included_records: list[dict[str, Any]] = []

    with source.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            source_hash.update(raw_line)
            if not raw_line.strip():
                continue
            source_rows += 1
            try:
                record = json.loads(raw_line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise DataContractError(f"{source}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise DataContractError(f"{source}:{line_number}: expected a JSON object")

            metadata = record.get("meta_features") or {}
            group = str(record.get("dataset_name") or metadata.get("dataset_name") or "")
            if not group:
                raise DataContractError(f"{source}:{line_number}: missing dataset_name")
            if group in M_EVALUATION_GROUPS:
                raise ValueError(
                    f"evaluation group {group!r} appears in Curator training source; refusing leakage"
                )
            source_group_counts[group] += 1
            if group in VALIDATION_GROUPS:
                excluded_validation_rows += 1
                continue

            contract = contract_from_record(record)
            if contract.input_was_univariate or contract.declared_channel_count <= 1:
                raise DataContractError(
                    f"{source}:{line_number}: M Curator requires multivariate channel-major input"
                )
            candidates = tuple(sorted(str(item) for item in record.get("candidates") or []))
            ranks = record.get("candidate_ranks") or {}
            values = record.get("candidate_vus_pr") or {}
            _validate_candidates(source, line_number, candidates, ranks, values)
            if candidate_catalog is None:
                candidate_catalog = candidates
            elif candidates != candidate_catalog:
                raise DataContractError(
                    f"{source}:{line_number}: candidate catalog differs from previous rows"
                )

            included_records.append(record)
            included_group_counts[group] += 1

    if not included_records:
        raise ValueError("no train-partition rows remain for multivariate Curator rule mining")
    assert candidate_catalog is not None

    provenance = {
        "source_role": "training_only",
        "calibration_partition": "train",
        "source": str(source.resolve()),
        "source_sha256": source_hash.hexdigest(),
        "source_rows": source_rows,
        "included_rows": len(included_records),
        "excluded_validation_rows": excluded_validation_rows,
        "excluded_validation_groups": sorted(VALIDATION_GROUPS),
        "evaluation_groups_rejected": sorted(M_EVALUATION_GROUPS),
        "source_group_counts": dict(sorted(source_group_counts.items())),
        "included_group_counts": dict(sorted(included_group_counts.items())),
    }
    compatibility = {
        "production_ready": True,
        "benchmark_variant": "M",
        "modality": "multivariate",
        "candidate_count": len(candidate_catalog),
        "candidate_catalog": list(candidate_catalog),
        "signature_schema": [
            "length_bucket",
            "periodicity_bucket",
            "noise_bucket",
            "dimension_bucket",
            "dataset_group",
        ],
    }

    return build_curator_rule_bank(
        included_records,
        min_support=min_support,
        regret_threshold=regret_threshold,
        top_k_selection=top_k_selection,
        min_selection_rate=min_selection_rate,
        min_failure_rate=min_failure_rate,
        provenance=provenance,
        compatibility=compatibility,
    )


def write_multivariate_curator_rules(
    training_data: str | Path,
    output: str | Path,
    *,
    min_support: int = 5,
    regret_threshold: float = 0.30,
    top_k_selection: int = 5,
    min_selection_rate: float = 0.20,
    min_failure_rate: float = 0.20,
    overwrite: bool = False,
) -> CuratorRuleBank:
    """Build and atomically write a multivariate CuratorRuleBank JSON artifact."""
    destination = Path(output)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {destination}")
    bank = build_multivariate_curator_rules(
        training_data,
        min_support=min_support,
        regret_threshold=regret_threshold,
        top_k_selection=top_k_selection,
        min_selection_rate=min_selection_rate,
        min_failure_rate=min_failure_rate,
    )
    bank.save(destination)
    return bank
