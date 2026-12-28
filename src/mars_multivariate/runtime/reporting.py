"""Canonical scoring and paper reporting for model-selection predictions.

Predictions are always rescored from the benchmark's full candidate table.  Cached
metrics and any candidate subset carried by a prediction record are intentionally
ignored, so the oracle remains the same full-candidate oracle in every ablation.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Literal

from .data import BenchmarkDataset, load_benchmark

DATASET_DISPLAY_NAMES = {
    "KDD21": "KDD21",
    "NASA-MSL-new": "N-MSL",
    "NASA-SMAP-new": "N-SMP",
    "SMD": "SMD",
}
# Keep the established four-column paper order when that exact univariate
# benchmark is scored. Other benchmarks retain their source order so reports
# cover every observed group without maintaining another hard-coded catalog.
PAPER_DATASET_ORDER = tuple(DATASET_DISPLAY_NAMES.values())
InvalidSelectionPolicy = Literal["zero", "error"]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load non-empty JSON objects from a JSONL file."""

    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(value)
    return records


def score_predictions(
    benchmark: str | Path | Iterable[BenchmarkDataset],
    predictions: Iterable[dict[str, Any]],
    *,
    invalid_selection: InvalidSelectionPolicy = "zero",
    require_complete: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score predictions against each sample's full-candidate VUS-PR oracle.

    Every benchmark sample produces exactly one scored row. Missing predictions,
    missing/malformed selections, and unknown candidates receive selected VUS-PR
    zero under the default policy and are counted by ``selection_status``. Set
    ``invalid_selection='error'`` to reject these records instead. Ambiguous join
    keys, conflicting keys, duplicate predictions, and unknown prediction keys
    always raise because choosing a row in those cases would be unsafe.
    """

    if invalid_selection not in ("zero", "error"):
        raise ValueError("invalid_selection must be 'zero' or 'error'")
    queries = load_benchmark(benchmark) if isinstance(benchmark, (str, Path)) else list(benchmark)
    resolver = _BenchmarkResolver(queries)

    by_index: dict[int, dict[str, Any]] = {}
    for prediction_number, prediction in enumerate(predictions, start=1):
        if not isinstance(prediction, dict):
            raise ValueError(f"prediction {prediction_number} is not a JSON object")
        index = resolver.resolve(prediction, prediction_number=prediction_number)
        if index in by_index:
            raise ValueError(
                f"duplicate prediction for benchmark sample {queries[index].dataset_id!r}"
            )
        by_index[index] = prediction

    missing_count = len(queries) - len(by_index)
    if require_complete and missing_count:
        raise ValueError(f"missing predictions for {missing_count} benchmark samples")

    rows = [
        _score_one(query, by_index.get(index), invalid_selection=invalid_selection)
        for index, query in enumerate(queries)
    ]
    return rows, build_paper_report(rows)


def build_paper_report(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all observed dataset groups with an unweighted macro average.

    The original four univariate groups keep their established display names
    and paper-table order. A different benchmark, including the multivariate M
    benchmark, uses each non-empty ``dataset_name`` verbatim and preserves the
    first-seen source order.
    """

    rows = list(rows)
    if not rows:
        raise ValueError("cannot report an empty benchmark")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_order: list[str] = []
    for row in rows:
        group = str(row["dataset"])
        if not group:
            raise ValueError("benchmark row has an empty dataset group")
        if group not in grouped:
            observed_order.append(group)
        grouped[group].append(row)

    observed = set(observed_order)
    group_order = (
        list(PAPER_DATASET_ORDER)
        if observed == set(PAPER_DATASET_ORDER)
        else observed_order
    )
    datasets = {group: _aggregate_rows(grouped[group]) for group in group_order}

    macro = {
        key: sum(float(datasets[group][key]) for group in group_order) / len(group_order)
        for key in ("top1_vus_pr", "oracle_vus_pr", "top1_regret")
    }
    paper_table = {
        metric: {
            **{group: datasets[group][metric] for group in group_order},
            "Avg.": macro[metric],
        }
        for metric in ("top1_vus_pr", "oracle_vus_pr", "top1_regret")
    }
    statuses = Counter(str(row["selection_status"]) for row in rows)
    return {
        "num_samples": len(rows),
        "datasets": datasets,
        "macro_avg": macro,
        "paper_table": paper_table,
        "weighted_overall_diagnostic": _aggregate_rows(rows),
        "selection_status_counts": dict(sorted(statuses.items())),
        "primary_metric": "top1_vus_pr_regret_lower_is_better",
        "oracle": "per-sample full candidate set",
    }


def write_scored_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> None:
    """Write canonical per-sample rows as JSONL."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate an empty row set")
    return {
        "num_samples": len(rows),
        "top1_vus_pr": _mean(rows, "top1_vus_pr"),
        "oracle_vus_pr": _mean(rows, "oracle_vus_pr"),
        "top1_regret": _mean(rows, "top1_regret"),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return sum(float(row[key]) for row in rows) / len(rows)


def _score_one(
    query: BenchmarkDataset,
    prediction: dict[str, Any] | None,
    *,
    invalid_selection: InvalidSelectionPolicy,
) -> dict[str, Any]:
    if len(query.candidates) == 0:
        raise ValueError(f"benchmark sample {query.dataset_id!r} has no candidates")
    oracle = max(
        query.candidates.values(),
        key=lambda item: float(item.metrics.get("vus_pr", 0.0)),
    )
    oracle_vus = _finite_vus(oracle.metrics.get("vus_pr"), query.dataset_id, oracle.candidate_id)

    if prediction is None:
        selected_id, status = None, "missing_prediction"
    else:
        selected_id, status = _extract_selection(prediction)
        if selected_id is not None and selected_id not in query.candidates:
            status = "unknown_candidate"

    if status == "ok":
        selected = query.candidates[selected_id]  # type: ignore[index]
        selected_vus = _finite_vus(selected.metrics.get("vus_pr"), query.dataset_id, selected.candidate_id)
    else:
        if invalid_selection == "error":
            raise ValueError(
                f"invalid selection for benchmark sample {query.dataset_id!r}: "
                f"status={status}, selected_id={selected_id!r}"
            )
        selected_vus = 0.0

    dataset_name = str(query.meta_features.get("dataset_name") or "")
    if not dataset_name:
        raise ValueError(f"benchmark sample {query.dataset_id!r} has no dataset_name")
    display_name = DATASET_DISPLAY_NAMES.get(dataset_name, dataset_name)

    return {
        "dataset_id": query.dataset_id,
        "file_name": query.file_name,
        "dataset": display_name,
        "selected_id": selected_id,
        "selection_status": status,
        "top1_vus_pr": selected_vus,
        "oracle_id": oracle.candidate_id,
        "oracle_vus_pr": oracle_vus,
        "top1_regret": max(0.0, oracle_vus - selected_vus),
        "full_candidate_count": len(query.candidates),
    }


def _finite_vus(value: Any, dataset_id: str, candidate_id: str) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"non-numeric VUS-PR for sample {dataset_id!r}, candidate {candidate_id!r}"
        ) from exc
    if not math.isfinite(numeric):
        raise ValueError(f"non-finite VUS-PR for sample {dataset_id!r}, candidate {candidate_id!r}")
    return numeric


def _extract_selection(record: dict[str, Any]) -> tuple[str | None, str]:
    """Extract a top-1 ID without consulting cached ``metrics`` fields."""

    containers = [record]
    for key in ("selection", "prediction", "result", "output"):
        nested = record.get(key)
        if isinstance(nested, dict):
            containers.append(nested)

    found_values: list[Any] = []
    for container in containers:
        for key in ("selected_id", "selected_top_k", "predicted_top_k", "ranking"):
            if key in container:
                found_values.append(container[key])
                break
    if not found_values:
        return None, "missing_selection"

    extracted = [_first_candidate_id(value) for value in found_values]
    valid = [value for value in extracted if value is not None]
    if not valid:
        return None, "malformed_selection"
    if len(set(valid)) > 1:
        raise ValueError(f"conflicting selection fields in prediction: {valid!r}")
    return valid[0], "ok"


def _first_candidate_id(value: Any) -> str | None:
    if isinstance(value, str):
        return value if value else None
    if isinstance(value, dict):
        for key in ("candidate_id", "selected_id", "id"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate:
                return candidate
        return None
    if isinstance(value, list) and value:
        return _first_candidate_id(value[0])
    return None


class _BenchmarkResolver:
    """Resolve heterogeneous prediction keys to one unambiguous benchmark row."""

    def __init__(self, queries: list[BenchmarkDataset]) -> None:
        if not queries:
            raise ValueError("benchmark is empty")
        self.queries = queries
        self.by_id = _unique_index(
            ((query.dataset_id, index) for index, query in enumerate(queries)), "dataset_id"
        )
        file_indices: dict[str, list[int]] = defaultdict(list)
        for index, query in enumerate(queries):
            file_indices[query.file_name].append(index)
        self.by_file = dict(file_indices)

    def resolve(self, record: dict[str, Any], *, prediction_number: int) -> int:
        resolved: list[tuple[str, int]] = []
        for key in ("sample_id", "dataset_id"):
            value = record.get(key)
            if value is not None:
                text = str(value)
                lookup = text if key == "dataset_id" else _safe_join_id(text)
                if lookup not in self.by_id:
                    raise ValueError(
                        f"prediction {prediction_number} has unknown {key} {text!r}"
                    )
                resolved.append((key, self.by_id[lookup]))

        if record.get("query_index") is not None:
            raw_index = record["query_index"]
            if isinstance(raw_index, bool) or not isinstance(raw_index, int):
                raise ValueError(f"prediction {prediction_number} has non-integer query_index")
            if raw_index < 0 or raw_index >= len(self.queries):
                raise ValueError(
                    f"prediction {prediction_number} has out-of-range query_index {raw_index}"
                )
            resolved.append(("query_index", raw_index))

        if record.get("file_name") is not None:
            file_name = str(record["file_name"])
            matches = self.by_file.get(file_name, [])
            if not matches:
                raise ValueError(
                    f"prediction {prediction_number} has unknown file_name {file_name!r}"
                )
            if len(matches) > 1:
                resolved_indices = {index for _, index in resolved}
                if not resolved_indices:
                    raise ValueError(
                        f"prediction {prediction_number} has ambiguous file_name {file_name!r}; "
                        "provide sample_id, dataset_id, or query_index"
                    )
                if not resolved_indices.issubset(set(matches)):
                    raise ValueError(
                        f"prediction {prediction_number} has conflicting join keys: "
                        f"file_name {file_name!r} does not match {resolved!r}"
                    )
            else:
                resolved.append(("file_name", matches[0]))

        if not resolved:
            raise ValueError(
                f"prediction {prediction_number} has no join key; expected sample_id, "
                "dataset_id, query_index, or a unique file_name"
            )
        indices = {index for _, index in resolved}
        if len(indices) != 1:
            raise ValueError(
                f"prediction {prediction_number} has conflicting join keys: {resolved!r}"
            )
        return indices.pop()


def _safe_join_id(value: str) -> str:
    """Match the benchmark loader's stable sample-ID normalization."""

    return re.sub(r"[^0-9A-Za-z_.-]+", "_", value)


def _unique_index(pairs: Iterable[tuple[str, int]], field: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for value, index in pairs:
        if value in result:
            raise ValueError(f"benchmark has duplicate {field} {value!r}")
        result[value] = index
    return result
