"""Leakage-safe prompts for LLM model-selection baseline adaptations."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from ..runtime.data import BenchmarkDataset, parse_candidate_id

# Only metadata known without detector outcomes or anomaly labels is exposed. In
# particular, anomaly_rate and type_value are intentionally excluded.
SAFE_META_KEYS = (
    "trend",
    "seasonal",
    "stationary",
    "pattern",
    "shifting",
    "train_lens",
    "test_lens",
    "time_steps",
    "if_univariate",
    "size",
    "dimension",
    "length",
    "missing_rate",
    "sampling_interval",
)
FORBIDDEN_PROMPT_TERMS = (
    "candidate_ranks",
    "candidate_vus_pr",
    "candidate_top_",
    "local_rank",
    "vus_pr",
    "win_rate",
    "support_rate",
    "anomaly_rate",
    "type_value",
)

# Neutral mechanism descriptions. They describe operations, never benchmark
# quality. Unknown models receive a name/config-only fallback.
MODEL_MECHANISMS = {
    "ArimaDetector": "autoregressive integrated moving-average residual detector",
    "AutoEncoder": "reconstruction-error detector based on an autoencoder",
    "DCdetector": "dual-attention contrast discrepancy detector",
    "DLinear": "linear trend/seasonality decomposition forecaster used via residuals",
    "DWT_MLEAD": "discrete-wavelet multi-level anomaly detector",
    "DeepPointAnomalyDetector": "neural point-wise anomaly scoring detector",
    "IsolationForest": "random partition isolation detector",
    "KMeans": "distance-to-cluster-center detector",
    "NLinear": "normalized linear forecasting model used via residuals",
    "PatchTST": "patch-based transformer forecaster used via residuals",
    "SarimaDetector": "seasonal ARIMA residual detector",
    "SpectralResidual": "spectral-residual saliency detector",
    "StatThreshold": "statistical threshold detector",
    "TimesNet": "multi-period temporal representation model used for anomaly scoring",
    "Torsk": "reservoir-style temporal prediction detector",
    "ZMS": "moving z-score statistical detector",
    "hbosski": "histogram-based outlier score detector",
    "iTransformer": "inverted-token transformer forecaster used via residuals",
    "knnski": "nearest-neighbor distance detector",
    "lodaski": "lightweight online detector based on random cuts and bins",
    "lofski": "local-density deviation detector",
    "ocsvmski": "one-class support-vector boundary detector",
}

SYSTEM = (
    "You select one unsupervised time-series anomaly detector. Use only the supplied "
    "observable signal summary, safe metadata, and neutral candidate catalog. Never infer "
    "or request hidden labels, test scores, candidate rankings, or benchmark outcomes. "
    "Return exactly one JSON object and no markdown."
)


def visible_context(dataset: BenchmarkDataset) -> dict[str, Any]:
    """Build a compact context using only pre-outcome observable information."""

    metadata = {key: _json_safe(dataset.meta_features[key]) for key in SAFE_META_KEYS if key in dataset.meta_features}
    return {
        "metadata": metadata,
        "signal_summary": summarize_signal(dataset.time_series),
    }


def summarize_signal(time_series: Any) -> dict[str, Any]:
    """Compute deterministic descriptive features directly from the visible signal."""

    try:
        array = np.asarray(time_series, dtype=np.float64)
    except (TypeError, ValueError):
        return {"available": False}
    if array.size == 0:
        return {"available": False}
    if array.ndim == 1:
        temporal = array.reshape(-1, 1)
    else:
        temporal = array.reshape(array.shape[0], -1)
    finite = temporal[np.isfinite(temporal)]
    if finite.size == 0:
        return {"available": False, "time_steps": int(temporal.shape[0]), "dimensions": int(temporal.shape[1])}
    first_channel = temporal[:, 0]
    valid_channel = first_channel[np.isfinite(first_channel)]
    lag1 = 0.0
    if valid_channel.size > 2 and float(np.std(valid_channel)) > 0.0:
        lag1 = float(np.corrcoef(valid_channel[:-1], valid_channel[1:])[0, 1])
        if not math.isfinite(lag1):
            lag1 = 0.0
    slope = 0.0
    if valid_channel.size > 1:
        x = np.arange(valid_channel.size, dtype=np.float64)
        slope = float(np.polyfit(x, valid_channel, 1)[0])
    return {
        "available": True,
        "time_steps": int(temporal.shape[0]),
        "dimensions": int(temporal.shape[1]),
        "missing_fraction": round(float(1.0 - np.isfinite(temporal).mean()), 6),
        "mean": round(float(np.mean(finite)), 6),
        "std": round(float(np.std(finite)), 6),
        "min": round(float(np.min(finite)), 6),
        "max": round(float(np.max(finite)), 6),
        "first_channel_trend_slope": round(slope, 8),
        "first_channel_lag1_autocorrelation": round(lag1, 6),
    }


def candidate_catalog(
    candidate_ids: Sequence[str], descriptions: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """Return a neutral catalog; custom descriptions are strings only."""

    descriptions = descriptions or {}
    catalog = []
    for candidate_id in candidate_ids:
        model_name, config = parse_candidate_id(candidate_id)
        description = descriptions.get(candidate_id, descriptions.get(model_name, MODEL_MECHANISMS.get(model_name)))
        if description is None:
            description = "detector identified by the supplied model name and configuration"
        if not isinstance(description, str):
            raise TypeError(f"Description for {candidate_id!r} must be a string")
        _assert_safe_text(description)
        catalog.append(
            {
                "candidate_id": candidate_id,
                "model_name": model_name,
                "mechanism": description,
                "configuration": _json_safe(config),
            }
        )
    return catalog


def build_selection_messages(
    dataset: BenchmarkDataset,
    candidate_ids: Sequence[str],
    *,
    use_cot: bool,
    descriptions: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    method = "LLM-MS (Meta+CoT)" if use_cot else "LLM-MS (Meta)"
    analysis_instruction = (
        "Privately compare trend, periodicity, noise, non-stationarity, and detector assumptions before answering. "
        if use_cot
        else "Make a direct selection; do not produce a long chain of thought. "
    )
    payload = _selection_payload(dataset, candidate_ids, descriptions)
    user = (
        f"Method: {method}, a TSAD adaptation of arXiv:2504.02119. "
        f"{analysis_instruction}Return exactly this schema: "
        '{"selected_id":"<candidate id>","reason":"<brief reason>"}. '
        "selected_id must exactly match one supplied candidate ID.\n"
        f"Input: {_json(payload)}"
    )
    return _checked_messages([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])


def build_plan_messages(
    dataset: BenchmarkDataset,
    candidate_ids: Sequence[str],
    *,
    plan_id: str,
    focus: str,
    descriptions: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    payload = _selection_payload(dataset, candidate_ids, descriptions)
    payload["plan"] = {"plan_id": plan_id, "focus": focus}
    user = (
        "Method: AutoML-Agent-Adapt(P=3), a reduced inference-only TSAD adaptation of arXiv:2410.02958. "
        "Act as the Data/Model agents for this plan, without training candidates or retrieving external results. "
        "Return exactly: "
        '{"selected_id":"<candidate id>","reason":"<brief plan-specific reason>"}. '
        "selected_id must exactly match one supplied candidate ID.\n"
        f"Input: {_json(payload)}"
    )
    return _checked_messages([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])


def build_verification_messages(
    candidate_ids: Sequence[str], *, plan_id: str, proposal: Mapping[str, Any]
) -> list[dict[str, str]]:
    payload = {"plan_id": plan_id, "allowed_candidate_ids": list(candidate_ids), "proposal": dict(proposal)}
    user = (
        "You are the execution verifier in AutoML-Agent-Adapt. Check candidate validity, uniqueness, schema, "
        "and whether the brief reason refers only to supplied observable evidence. Return exactly: "
        '{"valid":true,"candidate_id":"<candidate id>","issues":[]}. '
        "candidate_id must equal the proposal selected_id. Do not add scores.\n"
        f"Input: {_json(payload)}"
    )
    return _checked_messages([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])


def build_synthesis_messages(
    dataset: BenchmarkDataset,
    *,
    verified_proposals: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    verified_plan_ids = [str(proposal["plan_id"]) for proposal in verified_proposals]
    payload = {
        "context": visible_context(dataset),
        "allowed_plan_ids": verified_plan_ids,
        "verified_plans": list(verified_proposals),
    }
    user = (
        "You are the Agent Manager in AutoML-Agent-Adapt(P=3). Synthesize only the verified plans into one "
        "choice. Return exactly: "
        '{"plan_id":"<verified plan id>","reason":"<brief synthesis>"}. '
        "plan_id must exactly match one allowed plan ID. Do not reproduce the candidate ID.\n"
        f"Input: {_json(payload)}"
    )
    return _checked_messages([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])


def prompt_hash(messages: Sequence[Mapping[str, str]]) -> str:
    return hashlib.sha256(_json(list(messages)).encode()).hexdigest()


def _selection_payload(
    dataset: BenchmarkDataset, candidate_ids: Sequence[str], descriptions: Mapping[str, str] | None
) -> dict[str, Any]:
    return {"context": visible_context(dataset), "candidate_catalog": candidate_catalog(candidate_ids, descriptions)}


def _checked_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    serialized = _json(messages).lower()
    for term in FORBIDDEN_PROMPT_TERMS:
        if term in serialized:
            raise ValueError(f"Forbidden outcome-derived term leaked into prompt: {term}")
    return messages


def _assert_safe_text(text: str) -> None:
    lowered = text.lower()
    for term in FORBIDDEN_PROMPT_TERMS:
        if term in lowered:
            raise ValueError(f"Candidate description contains forbidden term: {term}")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)
