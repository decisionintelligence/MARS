"""Build a calibrated, training-only SkillHub for the multivariate M benchmark."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..data_contract import DataContractError, contract_from_record
from ..training.artifacts import VALIDATION_GROUPS
from .memory_types import candidate_family
from .skills import dataset_signature


ARTIFACT_VERSION = "multivariate-m-skillhub-v1"
EXPECTED_CANDIDATE_COUNT = 39
M_EVALUATION_GROUPS = frozenset(
    {"CICIDS", "Creditcard", "GECCO", "MSL", "SMAP", "M_SMD", "SWAN"}
)


def build_multivariate_skillhub(
    training_data: str | Path,
    *,
    min_support: int = 5,
    preferred_depth: int = 5,
    avoided_depth: int = 5,
) -> dict[str, Any]:
    """Construct a JSON-safe M SkillHub artifact from the train partition only.

    The API intentionally accepts one training benchmark and no evaluation
    input. Fixed validation groups are excluded from calibration, and the known
    M evaluation groups are rejected if they appear in the supplied source.
    """

    if min_support <= 0:
        raise ValueError("min_support must be positive")
    if preferred_depth <= 0 or avoided_depth <= 0:
        raise ValueError("preferred_depth and avoided_depth must be positive")

    source = Path(training_data)
    source_hash = hashlib.sha256()
    source_rows = 0
    included_rows = 0
    excluded_validation_rows = 0
    source_group_counts: Counter[str] = Counter()
    included_group_counts: Counter[str] = Counter()
    declared_channels: Counter[int] = Counter()
    active_channels: Counter[int] = Counter()
    candidate_catalog: tuple[str, ...] | None = None
    signature_rows: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = defaultdict(list)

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
                    f"evaluation group {group!r} appears in SkillHub training source; refusing leakage"
                )
            source_group_counts[group] += 1
            if group in VALIDATION_GROUPS:
                excluded_validation_rows += 1
                continue

            contract = contract_from_record(record)
            if contract.input_was_univariate or contract.declared_channel_count <= 1:
                raise DataContractError(
                    f"{source}:{line_number}: M SkillHub requires multivariate channel-major input"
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

            signature = dataset_signature(dict(metadata), str(record.get("file_name") or ""))
            if signature.get("dimension_bucket") != "multivariate":
                raise DataContractError(
                    f"{source}:{line_number}: signature is not marked multivariate"
                )
            signature_key = tuple(sorted(signature.items()))
            signature_rows[signature_key].append(
                {
                    "ranks": {str(key): float(value) for key, value in ranks.items()},
                    "values": {str(key): float(value) for key, value in values.items()},
                }
            )
            included_rows += 1
            included_group_counts[group] += 1
            declared_channels[contract.declared_channel_count] += 1
            active_channels[contract.active_channel_count] += 1

    if included_rows == 0:
        raise ValueError("no train-partition rows remain for SkillHub calibration")
    assert candidate_catalog is not None

    skills: list[dict[str, Any]] = []
    for signature_key in sorted(signature_rows):
        rows = signature_rows[signature_key]
        if len(rows) < min_support:
            continue
        signature = dict(signature_key)
        selection, failure = _calibrate_signature(
            signature,
            rows,
            candidate_catalog,
            preferred_depth=preferred_depth,
            avoided_depth=avoided_depth,
            min_support=min_support,
        )
        skills.extend((selection, failure))
    if not skills:
        raise ValueError(
            f"no signatures meet min_support={min_support}; included rows={included_rows}"
        )

    families: dict[str, list[str]] = defaultdict(list)
    for candidate_id in candidate_catalog:
        families[candidate_family(candidate_id)].append(candidate_id)
    catalog_hash = _json_hash(candidate_catalog)
    return {
        "artifact_version": ARTIFACT_VERSION,
        "artifact_kind": "offline_skillhub",
        "provenance": {
            "source_role": "training_only",
            "calibration_partition": "train",
            "source": str(source.resolve()),
            "source_sha256": source_hash.hexdigest(),
            "source_rows": source_rows,
            "included_rows": included_rows,
            "excluded_validation_rows": excluded_validation_rows,
            "excluded_validation_groups": sorted(VALIDATION_GROUPS),
            "evaluation_inputs": [],
            "evaluation_groups_rejected": sorted(M_EVALUATION_GROUPS),
            "source_group_counts": dict(sorted(source_group_counts.items())),
            "included_group_counts": dict(sorted(included_group_counts.items())),
        },
        "compatibility": {
            "production_ready": True,
            "benchmark_variant": "M",
            "modality": "multivariate",
            "candidate_count": len(candidate_catalog),
            "candidate_catalog": list(candidate_catalog),
            "candidate_catalog_sha256": catalog_hash,
            "candidate_families": sorted(families),
            "candidate_family_count": len(families),
            "signature_schema": [
                "length_bucket",
                "periodicity_bucket",
                "anomaly_density_bucket",
                "noise_bucket",
                "dimension_bucket",
                "dataset_group",
            ],
            "required_signature_values": {"dimension_bucket": "multivariate"},
            "declared_channel_count_distribution": _counter_dict(declared_channels),
            "active_channel_count_distribution": _counter_dict(active_channels),
        },
        "calibration": {
            "method": "signature_top_bottom_frequency_v1",
            "min_support": min_support,
            "preferred_depth": preferred_depth,
            "avoided_depth": avoided_depth,
            "top_k": 5,
            "uses_candidate_ranks": True,
            "uses_candidate_vus_pr": True,
        },
        "family_coverage": {
            family: {"candidate_count": len(items), "candidate_ids": items}
            for family, items in sorted(families.items())
        },
        "skills": skills,
    }


def write_multivariate_skillhub(
    training_data: str | Path,
    output: str | Path,
    *,
    min_support: int = 5,
    preferred_depth: int = 5,
    avoided_depth: int = 5,
) -> dict[str, Any]:
    """Build and atomically write a new M SkillHub artifact."""

    destination = Path(output)
    if destination.exists():
        raise FileExistsError(f"output already exists: {destination}")
    artifact = build_multivariate_skillhub(
        training_data,
        min_support=min_support,
        preferred_depth=preferred_depth,
        avoided_depth=avoided_depth,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    try:
        temporary.write_text(
            json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return artifact


def _validate_candidates(
    source: Path,
    line_number: int,
    candidates: tuple[str, ...],
    ranks: dict[str, Any],
    values: dict[str, Any],
) -> None:
    if len(candidates) != EXPECTED_CANDIDATE_COUNT or len(set(candidates)) != len(candidates):
        raise DataContractError(
            f"{source}:{line_number}: expected {EXPECTED_CANDIDATE_COUNT} unique candidates"
        )
    if set(candidates) != set(ranks) or set(candidates) != set(values):
        raise DataContractError(
            f"{source}:{line_number}: candidate/rank/VUS-PR keys do not match"
        )
    numbers = [*ranks.values(), *values.values()]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in numbers
    ):
        raise DataContractError(
            f"{source}:{line_number}: candidate ranks and VUS-PR values must be finite"
        )
    if sorted(int(value) for value in ranks.values()) != list(
        range(1, EXPECTED_CANDIDATE_COUNT + 1)
    ) or any(not float(value).is_integer() for value in ranks.values()):
        raise DataContractError(
            f"{source}:{line_number}: candidate ranks must be exactly 1..{EXPECTED_CANDIDATE_COUNT}"
        )


def _calibrate_signature(
    signature: dict[str, str],
    rows: list[dict[str, Any]],
    candidate_catalog: tuple[str, ...],
    *,
    preferred_depth: int,
    avoided_depth: int,
    min_support: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    support = len(rows)
    candidate_stats: list[dict[str, Any]] = []
    for candidate_id in candidate_catalog:
        ranks = [row["ranks"][candidate_id] for row in rows]
        values = [row["values"][candidate_id] for row in rows]
        candidate_stats.append(
            {
                "model": candidate_id,
                "family": candidate_family(candidate_id),
                "support_rate": sum(rank <= 5 for rank in ranks) / support,
                "failure_rate": sum(rank > EXPECTED_CANDIDATE_COUNT - 5 for rank in ranks)
                / support,
                "mean_rank": sum(ranks) / support,
                "mean_vus_pr": sum(values) / support,
            }
        )

    preferred = sorted(
        candidate_stats,
        key=lambda item: (
            -item["support_rate"],
            item["mean_rank"],
            -item["mean_vus_pr"],
            item["model"],
        ),
    )[:preferred_depth]
    avoided = sorted(
        candidate_stats,
        key=lambda item: (
            -item["failure_rate"],
            -item["mean_rank"],
            item["mean_vus_pr"],
            item["model"],
        ),
    )[:avoided_depth]
    confidence = min(0.95, 0.5 + 0.45 * min(1.0, support / max(50, min_support)))
    strength = sum(float(item["support_rate"]) for item in preferred) / len(preferred)
    signature_hash = hashlib.sha1(
        json.dumps(signature, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    common = {
        "signature": signature,
        "support_count": support,
        "confidence": confidence,
        "domains": [signature["dataset_group"]],
    }
    selection = {
        **common,
        "skill_id": f"m-selection-{signature_hash}",
        "skill_type": "selection_pattern",
        "description": "M train-only detector preferences for this multivariate signature.",
        "metrics": {
            "calibrated_strength": strength,
            "candidate_count": len(candidate_catalog),
        },
        "preferred_models": preferred,
        "avoided_models": [],
    }
    failure = {
        **common,
        "skill_id": f"m-failure-{signature_hash}",
        "skill_type": "failure_pattern",
        "description": "M train-only detector failure frequencies for this multivariate signature.",
        "metrics": {
            "calibrated_strength": sum(float(item["failure_rate"]) for item in avoided)
            / len(avoided),
            "candidate_count": len(candidate_catalog),
        },
        "preferred_models": [],
        "avoided_models": avoided,
    }
    return selection, failure


def _json_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _counter_dict(counter: Counter[int]) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(counter.items())}
