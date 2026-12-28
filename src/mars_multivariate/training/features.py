"""Statistical gate features and textual case descriptions."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..data_contract import canonicalize_time_series


STAT_FEATURE_KEYS = (
    "length", "mean", "std", "min", "max", "median", "iqr", "skewness",
    "kurtosis", "mad", "cv", "trend_slope_norm", "noise_ratio",
    "periodicity_proxy", "dominant_period", "complexity",
    "stationarity_proxy", "anomaly_ratio_proxy",
)

# The gate remains exactly 18-dimensional. Multivariate checkpoints use this
# explicit adapter schema so declared/active/missing channel information reaches
# the gate without changing the legacy univariate feature vector or gate shape.
MULTIVARIATE_STAT_FEATURE_KEYS = (
    "length",
    "declared_channels",
    "active_channels",
    "missing_channel_fraction",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "iqr",
    "skewness",
    "kurtosis",
    "mad",
    "trend_slope_norm",
    "noise_ratio",
    "periodicity_proxy",
    "complexity",
    "anomaly_ratio_proxy",
)


def _extract_univariate_features(time_series: Any) -> dict[str, float]:
    """Original univariate implementation, retained byte-for-byte in semantics."""

    values = np.asarray(time_series, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {key: 0.0 for key in STAT_FEATURE_KEYS}
    n = values.size
    mean = float(values.mean())
    std = float(values.std())
    median = float(np.median(values))
    q25, q75 = np.percentile(values, [25, 75])
    centered = (values - mean) / max(std, 1e-12)
    differences = np.diff(values)
    slope = float(np.polyfit(np.arange(n), values, 1)[0]) if n > 1 else 0.0
    periodicity, dominant = 0.0, 0.0
    if n >= 8 and std > 1e-12:
        normalized = values - mean
        denominator = float(normalized @ normalized)
        correlations = [
            float(normalized[:-lag] @ normalized[lag:] / denominator)
            for lag in range(2, min(n // 2, 128))
        ]
        if correlations:
            periodicity = max(correlations)
            dominant = float(np.argmax(correlations) + 2)
    segment_stationarity = 0.0
    if n >= 20:
        segments = np.array_split(values, 4)
        segment_stationarity = 1.0 - min(1.0, float(np.var([part.mean() for part in segments])) / max(std**2, 1e-12))
    mad = float(np.median(np.abs(values - median)))
    anomaly_ratio = float(np.mean(np.abs(values - median) / max(1.4826 * mad, 1e-12) > 3.5))
    return {
        "length": float(n), "mean": mean, "std": std, "min": float(values.min()),
        "max": float(values.max()), "median": median, "iqr": float(q75 - q25),
        "skewness": float(np.mean(centered**3)) if std > 1e-12 else 0.0,
        "kurtosis": float(np.mean(centered**4) - 3) if std > 1e-12 else 0.0,
        "mad": mad, "cv": std / max(abs(mean), 1e-12),
        "trend_slope_norm": slope / max(std, 1e-12),
        "noise_ratio": float(differences.std()) / max(std, 1e-12) if differences.size else 0.0,
        "periodicity_proxy": periodicity, "dominant_period": dominant,
        "complexity": float(np.mean(np.diff(np.sign(differences)) != 0)) if differences.size > 1 else 0.0,
        "stationarity_proxy": segment_stationarity, "anomaly_ratio_proxy": anomaly_ratio,
    }


def extract_statistical_features(time_series: Any) -> dict[str, float]:
    """Extract 18 gate features without crossing multivariate channel boundaries.

    The one-dimensional path is the original implementation. For channel-major
    data, the same features are computed independently for each active channel
    and then aggregated feature-wise. Empty declared slots are excluded via the
    canonical mask; constant channels remain active and contribute normally.
    """

    if isinstance(time_series, np.ndarray):
        is_multivariate = time_series.ndim > 1
    else:
        is_multivariate = bool(
            isinstance(time_series, (list, tuple))
            and time_series
            and isinstance(time_series[0], (list, tuple, np.ndarray))
        )
    if not is_multivariate:
        return _extract_univariate_features(time_series)

    contract = canonicalize_time_series(time_series)
    per_channel = [
        _extract_univariate_features(channel)
        for channel, active in zip(contract.channels, contract.active_mask, strict=True)
        if active
    ]
    result = {
        key: float(np.mean([features[key] for features in per_channel]))
        for key in STAT_FEATURE_KEYS
    }
    result["length"] = float(contract.sequence_length)
    result["min"] = min(features["min"] for features in per_channel)
    result["max"] = max(features["max"] for features in per_channel)
    result["declared_channels"] = float(contract.declared_channel_count)
    result["active_channels"] = float(contract.active_channel_count)
    result["missing_channel_fraction"] = float(
        (contract.declared_channel_count - contract.active_channel_count)
        / contract.declared_channel_count
    )
    return result


def features_to_array(features: list[dict[str, float]]) -> np.ndarray:
    """Convert feature dictionaries to finite, 18-dimensional gate inputs.

    Univariate rows retain the original feature ordering exactly. Multivariate
    rows use :data:`MULTIVARIATE_STAT_FEATURE_KEYS`, which replaces three
    redundant aggregate statistics with declared, active, and missing-channel
    information. Mixing both schemas in one batch is supported row-wise and does
    not change the gate input dimension.
    """

    rows = []
    for item in features:
        keys = (
            MULTIVARIATE_STAT_FEATURE_KEYS
            if "declared_channels" in item
            else STAT_FEATURE_KEYS
        )
        rows.append([item.get(key, 0.0) for key in keys])
    array = np.asarray(rows, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.maximum(np.max(np.abs(array), axis=0, keepdims=True), 1.0)
    return array / scale


def format_text_description(meta: dict) -> str:
    """Format finite, observable metadata as the cognitive channel input."""

    def enabled(name: str) -> bool:
        value = meta.get(name)
        return bool(value) and not (
            isinstance(value, (float, np.floating)) and not np.isfinite(value)
        )

    properties = [
        name
        for name in ("trend", "seasonal", "stationary", "pattern", "shifting")
        if enabled(name)
    ]
    properties.append("univariate" if meta.get("if_univariate", True) else "multivariate")
    lines = [
        f"Dataset: {meta.get('dataset_name', 'unknown')}",
        f"Length: {meta.get('length', '?')}, Dimension: {meta.get('dimension', '?')}",
        "Properties: " + ", ".join(properties),
    ]
    if not meta.get("if_univariate", True):
        lines.append(
            "Variables: "
            f"declared={meta.get('declared_channels', meta.get('dimension', '?'))}, "
            f"active={meta.get('active_channels', '?')}, "
            f"missing={meta.get('missing_channels', '?')}, "
            f"identifiers_inferred={meta.get('channel_ids_inferred', '?')}"
        )
    return "\n".join(lines)
