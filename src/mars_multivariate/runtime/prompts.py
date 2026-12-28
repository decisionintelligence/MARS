"""Compact production prompts for the fixed no-guided actor-critic loop."""

from __future__ import annotations

import json
from typing import Any

from .data import BenchmarkDataset
from .chatts import select_chatts_channels
from .memory_types import BaseRates, RetrievedCase

_FORBIDDEN_META_KEYS = frozenset({
    "time_series",
    "timestamps",
    "labels",
    "anomaly_rate",
    "candidate_vus_pr",
    "candidate_ranks",
    "candidate_metrics",
})


def _sanitize_meta_features(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    return {k: v for k, v in meta.items() if k not in _FORBIDDEN_META_KEYS}


ACTOR_SYSTEM_PROMPT = """You are the Actor in a time-series anomaly-detector selection system. Select candidates using query metadata and historical case evidence. Never use hidden test labels. Return one JSON object only and do not reveal private chain-of-thought."""

ACTOR_USER_TEMPLATE = """Select the top-{top_k} candidates using their short aliases (M01, M02, ...).
Return exactly: {{"top_k":[{{"candidate_id":"M01","rank":1,"confidence":0.0,"rationale":"short reason"}}],"uncertainty":0.0}}.
Use only aliases in `candidate_id`; do not copy full candidate definitions.
Query: {query}
Candidate catalog (alias -> full model definition): {candidates}
Case evidence: {cases}
Debiased priors keyed by alias: {priors}
Critic feedback: {feedback}
"""

CRITIC_SYSTEM_PROMPT = """You are the fixed ChatTS-8B Critic. Read the raw time series, audit the Actor's ranking from signal morphology, and return one JSON object only. Do not reveal private chain-of-thought."""

CHATTS_CRITIC_USER_TEMPLATE = """{timeseries_prefix}
Audit the proposed top-{top_k} TSAD ranking. Return one minified JSON object only.
Output fields in THIS ORDER: decision, confidence, quality_score, accepted_top_k, advice, issues.
Start exactly with {{"decision":"revise","confidence": and include accepted_top_k immediately after the scores.
Schema:
{{"decision":"stop|revise|abort","confidence":0.0,"quality_score":0.0,"accepted_top_k":["M01","M02","M03","M04","M05"],"advice":"max 12 words","issues":[]}}.
Use "stop" only when confidence >= {stop_confidence}; otherwise "revise". `accepted_top_k` is an array of exactly {top_k} aliases, not objects. Copy the Actor alias order when no change is needed.
Do NOT repeat the Actor ranking, full model definitions, raw metadata or analysis. Keep advice under 12 words and issues empty unless essential. Finish the JSON.
Query metadata: {query}
Candidate catalog (alias -> model family and parameters): {candidates}
Case evidence: {cases}
Actor proposal: {proposal}
"""


def candidate_aliases(candidates: list[str]) -> dict[str, str]:
    """Map opaque, quote-heavy model IDs to short response tokens.

    The mapping is positional and stable for one query.  Aliases are only a
    prompt/response transport encoding; persisted records keep full IDs.
    """

    # Compact two-digit labels avoid ChatTS copying punctuation from model
    # definitions.  Validation also accepts M1/M01 and missing zero padding.
    return {candidate: f"M{index:02d}" for index, candidate in enumerate(candidates, 1)}


def decode_candidate_value(value: Any, aliases: dict[str, str]) -> Any:
    """Decode a candidate alias while accepting full IDs for compatibility."""

    if isinstance(value, str):
        return aliases.get(value.strip(), value)
    if isinstance(value, dict):
        copied = dict(value)
        if "candidate_id" in copied:
            copied["candidate_id"] = decode_candidate_value(copied["candidate_id"], aliases)
        return copied
    if isinstance(value, list):
        return [decode_candidate_value(item, aliases) for item in value]
    return value


def build_actor_messages(
    query: BenchmarkDataset,
    *,
    candidates: list[str],
    cases: list[RetrievedCase],
    top_k: int,
    critic_feedback: dict[str, Any] | None,
    base_rates: BaseRates,
    matched_rules: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    priors = _prior_payload(candidates, cases, base_rates)
    aliases = candidate_aliases(candidates)
    alias_by_id = {candidate: alias for candidate, alias in aliases.items()}
    numbered_candidates = [
        {"alias": alias_by_id[candidate], "candidate_id": candidate}
        for candidate in candidates
    ]
    numbered_cases = []
    for case in _case_payloads(cases):
        copied = dict(case)
        copied["top_candidates"] = [
            alias_by_id[candidate] if candidate in alias_by_id else candidate
            for candidate in case.get("top_candidates", [])
        ]
        numbered_cases.append(copied)
    feedback = _compact_feedback(critic_feedback, alias_by_id) if critic_feedback else {}
    content = ACTOR_USER_TEMPLATE.format(
        top_k=top_k,
        query=_json({"dataset_id": query.dataset_id, "file_name": query.file_name, "meta_features": _sanitize_meta_features(query.meta_features)}),
        candidates=_json(numbered_candidates),
        cases=_json(numbered_cases),
        priors=_json({alias_by_id[candidate]: value for candidate, value in priors.items()}),
        feedback=_json(feedback),
    )
    if matched_rules and matched_rules.get("matched_skills"):
        compact_rules = [
            {
                "type": item.get("skill_type"),
                "rule": item.get("rule"),
            }
            for item in matched_rules["matched_skills"]
            if isinstance(item, dict) and item.get("rule")
        ]
        if compact_rules:
            content += f"Matched curator rules: {_json(compact_rules)}\n"
    return [
        {"role": "system", "content": ACTOR_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def build_chatts_critic_messages(
    query: BenchmarkDataset,
    *,
    candidates: list[str],
    cases: list[RetrievedCase],
    proposal: dict[str, Any],
    top_k: int,
    stop_confidence: float,
) -> list[dict[str, str]]:
    channels = select_chatts_channels(query)
    aliases = candidate_aliases(candidates)
    alias_by_id = {candidate: alias for candidate, alias in aliases.items()}
    compact_proposal = {
        "top_k": [
            {
                "candidate_id": alias_by_id.get(item.get("candidate_id"), item.get("candidate_id")),
                "rank": item.get("rank", rank),
                "confidence": item.get("confidence", 0.0),
            }
            for rank, item in enumerate(proposal.get("top_k", []), 1)
            if isinstance(item, dict)
        ],
        "uncertainty": proposal.get("uncertainty", 0.0),
    }
    numbered_candidates = [
        {"alias": alias_by_id[candidate], "candidate_id": candidate}
        for candidate in candidates
    ]
    numbered_cases = []
    for case in _case_payloads(cases[:8]):
        copied = dict(case)
        copied["top_candidates"] = [
            alias_by_id[candidate] if candidate in alias_by_id else candidate
            for candidate in case.get("top_candidates", [])
        ]
        numbered_cases.append(copied)
    return [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": CHATTS_CRITIC_USER_TEMPLATE.format(
                timeseries_prefix=channels.prompt_prefix,
                top_k=top_k,
                stop_confidence=stop_confidence,
                query=_json({"dataset_id": query.dataset_id, "file_name": query.file_name, "meta_features": _sanitize_meta_features(query.meta_features)}),
                candidates=_json(numbered_candidates),
                cases=_json(numbered_cases),
                proposal=_json(compact_proposal),
            ),
        },
    ]


def _compact_feedback(feedback: dict[str, Any], alias_by_id: dict[str, str]) -> dict[str, Any]:
    """Keep only actionable review fields; never feed raw model JSON back."""

    accepted = []
    for item in feedback.get("accepted_top_k", []) or []:
        if isinstance(item, dict):
            candidate = item.get("candidate_id")
            accepted.append({
                "candidate_id": alias_by_id.get(candidate, candidate),
                "rank": item.get("rank", len(accepted) + 1),
            })
    issues = feedback.get("issues", [])
    return {
        "advice": str(feedback.get("advice", ""))[:600],
        "issues": issues[:3] if isinstance(issues, list) else [],
        "accepted_top_k": accepted,
    }


def _case_payload(case: RetrievedCase) -> dict[str, Any]:
    return {
        "dataset_id": case.dataset_id,
        "retrieval_score": round(float(case.retrieval_score), 6),
        "top_candidates": case.top_candidates,
        "meta_features": _sanitize_meta_features(case.meta_features),
    }


def _case_payloads(cases: list[RetrievedCase]) -> list[dict[str, Any]]:
    return [_case_payload(case) for case in cases]


def _prior_payload(candidates: list[str], cases: list[RetrievedCase], base_rates: BaseRates) -> dict[str, float]:
    support = {candidate: 0.0 for candidate in candidates}
    total = sum(max(case.retrieval_score, 0.0) for case in cases) or 1.0
    for case in cases:
        weight = max(case.retrieval_score, 0.0)
        for candidate in case.top_candidates:
            if candidate in support:
                support[candidate] += weight
    return {
        candidate: round((support[candidate] / total) / max(base_rates.base_rate_for(candidate), 1e-6), 6)
        for candidate in candidates
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
