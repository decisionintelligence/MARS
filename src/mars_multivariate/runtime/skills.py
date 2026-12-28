"""Read-only offline SkillHub representation used during evaluation."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SelectionSkill:
    skill_id: str
    skill_type: str
    signature: dict[str, str]
    description: str = ""
    confidence: float = 0.0
    support_count: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    preferred_models: list[dict[str, Any]] = field(default_factory=list)
    avoided_models: list[dict[str, Any]] = field(default_factory=list)
    feature_name: str = ""
    feature_importance: float = 0.0
    domains: list[str] = field(default_factory=list)
    rule: str = ""


@dataclass(frozen=True)
class OfflineSkillHub:
    """Frozen skill collection with optional provenance and compatibility data."""

    skills: tuple[SelectionSkill, ...]
    provenance: dict[str, Any] = field(default_factory=dict)
    compatibility: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expected_modality: str | None = None,
        candidate_ids: list[str] | tuple[str, ...] | set[str] | None = None,
        require_production: bool = False,
    ) -> "OfflineSkillHub":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("SkillHub artifact must be a JSON object")
        hub = cls(
            tuple(_skill_from_dict(item) for item in data.get("skills", [])),
            provenance=dict(data.get("provenance") or {}),
            compatibility=dict(data.get("compatibility") or {}),
        )
        if expected_modality is not None or candidate_ids is not None or require_production:
            hub.assert_compatible(
                expected_modality=expected_modality,
                candidate_ids=candidate_ids,
                require_production=require_production,
            )
        return hub

    def assert_compatible(
        self,
        *,
        expected_modality: str | None = None,
        candidate_ids: list[str] | tuple[str, ...] | set[str] | None = None,
        require_production: bool = False,
    ) -> None:
        """Reject legacy or mismatched artifacts when production use is requested."""

        modality = self.compatibility.get("modality")
        if expected_modality is not None:
            if modality is None:
                raise ValueError(
                    "SkillHub has no modality compatibility marker; legacy artifacts "
                    "cannot be treated as production-compatible"
                )
            if modality != expected_modality:
                raise ValueError(
                    f"SkillHub modality {modality!r} is incompatible with {expected_modality!r}"
                )
        if require_production and self.compatibility.get("production_ready") is not True:
            raise ValueError("SkillHub is not marked production-ready")
        if candidate_ids is not None:
            actual = set(str(item) for item in self.compatibility.get("candidate_catalog", []))
            expected = set(str(item) for item in candidate_ids)
            if not actual:
                raise ValueError("SkillHub has no candidate-catalog compatibility marker")
            if actual != expected:
                raise ValueError(
                    "SkillHub candidate catalog is incompatible: "
                    f"artifact={len(actual)}, benchmark={len(expected)}"
                )


def dataset_signature(meta: dict[str, Any], file_name: str = "") -> dict[str, str]:
    """Compute the signature schema used by the offline SkillHub builder."""

    length = _number(meta.get("time_steps", meta.get("length")), 0.0)
    seasonal = _optional_bool(meta.get("seasonal"))
    if seasonal is not None:
        periodicity = "high" if seasonal else "low"
    else:
        periodicity = _bucket(_number(meta.get("periodicity_proxy"), 0.0), 0.15, 0.45, ("low", "medium", "high"))
    if meta.get("anomaly_rate") is not None:
        anomaly_ratio = _number(meta.get("anomaly_rate"), 0.0)
    else:
        anomaly_ratio = _number(meta.get("anomaly_ratio_proxy"), 0.0)
    stationary = _optional_bool(meta.get("stationary"))
    if stationary is not None:
        noise = "low" if stationary else "medium"
    else:
        noise = _bucket(_number(meta.get("noise_proxy"), 0.0), 0.05, 0.5, ("low", "medium", "high"))
    if meta.get("if_univariate") is not None:
        dimension = "univariate" if bool(meta["if_univariate"]) else "multivariate"
    else:
        dimension = "multivariate" if _number(meta.get("dimension"), 1.0) > 1 else "univariate"
    return {
        "length_bucket": _length_bucket(length),
        "periodicity_bucket": periodicity,
        "anomaly_density_bucket": _bucket(anomaly_ratio, 0.01, 0.05, ("sparse", "moderate", "dense")),
        "noise_bucket": noise,
        "dimension_bucket": dimension,
        "dataset_group": _dataset_group(file_name, meta),
    }


def _length_bucket(length: float) -> str:
    if length < 1000:
        return "short"
    if length < 5000:
        return "medium"
    if length < 20000:
        return "long"
    return "very_long"


def _bucket(value: float, low: float, high: float, names: tuple[str, str, str]) -> str:
    return names[0] if value < low else names[1] if value < high else names[2]


def _dataset_group(file_name: str, meta: dict[str, Any]) -> str:
    if meta.get("dataset_name"):
        return str(meta["dataset_name"])
    if "UCR_Anomaly" in file_name:
        return "KDD21"
    if file_name.startswith(("machine-", "machine_")):
        return "SMD"
    msl = {
        "C-1", "C-2", "D-14", "D-15", "D-16", "F-4", "F-5", "F-7", "F-8",
        "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-7", "P-10", "P-11",
        "P-14", "P-15", "S-2", "T-4", "T-5", "T-8", "T-9", "T-12", "T-13",
    }
    channel = file_name.split("_", 1)[0].replace(".csv", "")
    return "N-MSL" if channel in msl else "N-SMP"


def _skill_from_dict(item: dict[str, Any]) -> SelectionSkill:
    allowed = SelectionSkill.__dataclass_fields__
    values = {key: value for key, value in item.items() if key in allowed}
    signature_json = json.dumps(item.get("signature", {}), sort_keys=True).encode()
    values.setdefault("skill_id", f"offline-{hashlib.sha1(signature_json).hexdigest()[:12]}")
    values.setdefault("skill_type", "selection_pattern")
    values.setdefault("signature", {})
    values.setdefault("confidence", min(0.8, int(item.get("support_count", 0)) / 20.0))
    return SelectionSkill(**values)


def _number(value: Any, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        return bool(numeric) if math.isfinite(numeric) else None
    return None
