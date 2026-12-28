"""Resumable inference runner for the three LLM baseline adaptations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..runtime.data import BenchmarkDataset, load_benchmark
from .backends import MockChatBackend
from .parsing import Selection, parse_selection, parse_synthesis_choice, parse_verification
from .prompts import (
    build_plan_messages,
    build_selection_messages,
    build_synthesis_messages,
    build_verification_messages,
    candidate_catalog,
    prompt_hash,
    visible_context,
)
from .types import BaselineMethod, ChatBackend, ChatRequest, ChatResponse

METHOD_LABELS = {
    "llm_ms_meta": "LLM-MS (Meta)",
    "llm_ms_meta_cot": "LLM-MS (Meta+CoT)",
    "automl_agent_adapt": "AutoML-Agent-Adapt (P=3)",
}
METHOD_SOURCES = {
    "llm_ms_meta": "TSAD adaptation of arXiv:2504.02119",
    "llm_ms_meta_cot": "TSAD adaptation of arXiv:2504.02119",
    "automl_agent_adapt": "Reduced inference-only TSAD adaptation of arXiv:2410.02958",
}
PLAN_FOCI = (
    ("plan_1", "signal morphology: trend, stationarity, scale, and local deviations"),
    ("plan_2", "temporal structure: autocorrelation, periodicity, and forecasting residual assumptions"),
    ("plan_3", "robustness: dimensionality, nonlinearity, and detector inductive biases"),
)


@dataclass(frozen=True)
class BaselineRunConfig:
    benchmark_path: str
    output_path: str
    method: BaselineMethod
    max_records: int | None = None
    descriptions_path: str | None = None


def load_descriptions(path: str | Path | None) -> dict[str, str]:
    """Load an optional plain ``candidate/model -> mechanism string`` mapping."""

    if path is None:
        return {}
    with Path(path).open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or not all(isinstance(key, str) and isinstance(value, str) for key, value in payload.items()):
        raise ValueError("Candidate descriptions must be a JSON object mapping strings to strings")
    return payload


def run_baselines(
    config: BaselineRunConfig,
    *,
    backend: ChatBackend | None = None,
    descriptions: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run or resume a baseline and append one auditable record per sample."""

    if config.method not in METHOD_LABELS:
        raise ValueError(f"Unsupported baseline method: {config.method}")
    backend = backend or MockChatBackend()
    resolved_descriptions = dict(descriptions) if descriptions is not None else load_descriptions(config.descriptions_path)
    run_hash = _run_hash(
        config.method,
        backend.name,
        backend.model,
        resolved_descriptions,
        backend_config=_backend_config(backend),
    )
    output = Path(config.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    completed = _completed_records(output, run_hash)
    datasets = load_benchmark(config.benchmark_path, max_records=config.max_records)
    written = 0
    failures = 0
    with output.open("a", encoding="utf-8") as handle:
        for query_index, dataset in enumerate(datasets):
            if dataset.dataset_id in completed:
                continue
            record = evaluate_dataset(
                dataset,
                query_index=query_index,
                method=config.method,
                backend=backend,
                descriptions=resolved_descriptions,
                run_hash=run_hash,
            )
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            written += 1
            failures += int(record["parse_error"] is not None)
    return {
        "method": config.method,
        "method_label": METHOD_LABELS[config.method],
        "backend": backend.name,
        "model": backend.model,
        "run_hash": run_hash,
        "num_available": len(datasets),
        "num_previously_completed": sum(dataset.dataset_id in completed for dataset in datasets),
        "num_written": written,
        "num_failures_written": failures,
        "output_path": str(output),
    }


def evaluate_dataset(
    dataset: BenchmarkDataset,
    *,
    query_index: int,
    method: BaselineMethod,
    backend: ChatBackend,
    descriptions: Mapping[str, str] | None = None,
    run_hash: str = "adhoc",
) -> dict[str, Any]:
    candidates = tuple(dataset.candidate_ids())
    if not candidates:
        raise ValueError(f"Dataset {dataset.dataset_id!r} has no candidates")
    audit: list[dict[str, Any]] = []
    try:
        if method == "llm_ms_meta":
            selection = _single_selection(dataset, candidates, backend, audit, False, descriptions)
        elif method == "llm_ms_meta_cot":
            selection = _single_selection(dataset, candidates, backend, audit, True, descriptions)
        elif method == "automl_agent_adapt":
            selection = _automl_selection(dataset, candidates, backend, audit, descriptions)
        else:
            raise ValueError(f"Unsupported baseline method: {method}")
        parse_error = None
    except (ValueError, RuntimeError) as exc:
        selection = None
        parse_error = str(exc)
    catalog_hash = hashlib.sha256(
        _stable_json(candidate_catalog(candidates, descriptions)).encode()
    ).hexdigest()
    input_hash = hashlib.sha256(
        _stable_json(
            {
                "visible_context": visible_context(dataset),
                "candidate_catalog_hash": catalog_hash,
            }
        ).encode()
    ).hexdigest()
    return {
        "schema_version": 2,
        "query_index": query_index,
        "dataset_id": dataset.dataset_id,
        "file_name": dataset.file_name,
        "method": method,
        "method_label": METHOD_LABELS[method],
        "adaptation_notice": METHOD_SOURCES[method],
        "backend": backend.name,
        "model": backend.model,
        "run_hash": run_hash,
        "input_hash": input_hash,
        "candidate_catalog_hash": catalog_hash,
        "selected_id": selection.selected_id if selection else None,
        "reason": selection.reason if selection else "",
        "parse_error": parse_error,
        "calls": audit,
    }


def _single_selection(
    dataset: BenchmarkDataset,
    candidates: tuple[str, ...],
    backend: ChatBackend,
    audit: list[dict[str, Any]],
    use_cot: bool,
    descriptions: Mapping[str, str] | None,
) -> Selection:
    messages = build_selection_messages(dataset, candidates, use_cot=use_cot, descriptions=descriptions)
    request = ChatRequest(
        messages=messages,
        response_kind="selection",
        candidates=candidates,
        request_id=f"{dataset.dataset_id}:{'cot' if use_cot else 'meta'}",
    )
    response = _complete(backend, request, audit)
    return _parse_and_mark(response, candidates, audit)


def _automl_selection(
    dataset: BenchmarkDataset,
    candidates: tuple[str, ...],
    backend: ChatBackend,
    audit: list[dict[str, Any]],
    descriptions: Mapping[str, str] | None,
) -> Selection:
    verified: list[dict[str, Any]] = []
    errors: list[str] = []
    for plan_index, (plan_id, focus) in enumerate(PLAN_FOCI):
        messages = build_plan_messages(
            dataset, candidates, plan_id=plan_id, focus=focus, descriptions=descriptions
        )
        request = ChatRequest(
            messages=messages,
            response_kind="plan_selection",
            candidates=candidates,
            request_id=f"{dataset.dataset_id}:{plan_id}:proposal",
            metadata={"plan_index": plan_index, "plan_id": plan_id},
        )
        try:
            proposal_response = _complete(backend, request, audit)
            proposal = _parse_and_mark(proposal_response, candidates, audit)
            verifier_messages = build_verification_messages(
                candidates,
                plan_id=plan_id,
                proposal={"selected_id": proposal.selected_id, "reason": proposal.reason},
            )
            verifier_request = ChatRequest(
                messages=verifier_messages,
                response_kind="verification",
                candidates=candidates,
                request_id=f"{dataset.dataset_id}:{plan_id}:verification",
                metadata={"expected_id": proposal.selected_id, "plan_id": plan_id},
            )
            verification_response = _complete(backend, verifier_request, audit)
            verification = parse_verification(verification_response.text, candidates, proposal.selected_id)
            audit[-1]["parse_error"] = None
            audit[-1]["parsed"] = asdict(verification)
            if verification.valid:
                verified.append(
                    {
                        "plan_id": plan_id,
                        "focus": focus,
                        "selected_id": proposal.selected_id,
                        "reason": proposal.reason,
                    }
                )
            else:
                errors.append(f"{plan_id} was rejected: {verification.issues}")
        except (ValueError, RuntimeError) as exc:
            if audit and audit[-1].get("parse_error") is None:
                audit[-1]["parse_error"] = str(exc)
            errors.append(f"{plan_id}: {exc}")
    if not verified:
        raise ValueError("No AutoML-Agent plan passed strict verification; " + "; ".join(errors))
    synthesis_messages = build_synthesis_messages(dataset, verified_proposals=verified)
    synthesis_request = ChatRequest(
        messages=synthesis_messages,
        response_kind="synthesis",
        candidates=candidates,
        request_id=f"{dataset.dataset_id}:synthesis",
        metadata={"verified_plans": verified},
    )
    synthesis_response = _complete(backend, synthesis_request, audit)
    verified_by_plan = {str(item["plan_id"]): item for item in verified}
    try:
        choice = parse_synthesis_choice(synthesis_response.text, tuple(verified_by_plan))
    except ValueError as exc:
        audit[-1]["parse_error"] = str(exc)
        raise
    audit[-1]["parse_error"] = None
    audit[-1]["parsed"] = asdict(choice)
    selected_plan = verified_by_plan[choice.plan_id]
    return Selection(
        selected_id=str(selected_plan["selected_id"]),
        reason=str(selected_plan["reason"]),
    )


def _complete(backend: ChatBackend, request: ChatRequest, audit: list[dict[str, Any]]) -> ChatResponse:
    response = backend.complete(request)
    audit.append(
        {
            "request_id": request.request_id,
            "response_kind": request.response_kind,
            "prompt_hash": prompt_hash(request.messages),
            "raw_response": response.text,
            "model": response.model,
            "usage": response.usage,
            "latency_seconds": round(float(response.latency_seconds), 6),
            "parse_error": None,
        }
    )
    return response


def _parse_and_mark(
    response: ChatResponse, candidates: Sequence[str], audit: list[dict[str, Any]]
) -> Selection:
    try:
        selection = parse_selection(response.text, candidates)
    except ValueError as exc:
        audit[-1]["parse_error"] = str(exc)
        raise
    audit[-1]["parsed"] = asdict(selection)
    return selection


def _completed_records(path: Path, expected_run_hash: str) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid resume JSONL at line {line_number}: {exc}") from exc
            if record.get("run_hash") != expected_run_hash:
                raise ValueError("Output contains records from a different baseline configuration")
            dataset_id = record.get("dataset_id")
            if not isinstance(dataset_id, str) or dataset_id in completed:
                raise ValueError(f"Invalid or duplicate dataset_id at output line {line_number}")
            completed.add(dataset_id)
    return completed


def _backend_config(backend: ChatBackend) -> dict[str, Any]:
    """Return public decoding/provider settings for resume compatibility."""

    config = getattr(backend, "config", None)
    if config is None:
        return {}
    try:
        payload = asdict(config)
    except TypeError:
        payload = dict(vars(config)) if hasattr(config, "__dict__") else {"value": str(config)}
    # Secrets are referenced by environment-variable name and are never serialized.
    return payload


def _run_hash(
    method: str,
    backend_name: str,
    model: str,
    descriptions: Mapping[str, str],
    *,
    backend_config: Mapping[str, Any] | None = None,
) -> str:
    return hashlib.sha256(
        _stable_json(
            {
                "schema_version": 2,
                "method": method,
                "backend": backend_name,
                "model": model,
                "backend_config": backend_config or {},
                "descriptions": descriptions,
                "temperature": 0.0,
                "plans": PLAN_FOCI if method == "automl_agent_adapt" else [],
            }
        ).encode()
    ).hexdigest()


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
