"""Strict response parsing for model-selection baseline workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..runtime.actor import parse_json_object


@dataclass(frozen=True)
class Selection:
    selected_id: str
    reason: str


@dataclass(frozen=True)
class Verification:
    valid: bool
    candidate_id: str
    issues: list[str]


@dataclass(frozen=True)
class SynthesisChoice:
    plan_id: str
    reason: str


def parse_selection(text: str, candidate_ids: Sequence[str]) -> Selection:
    """Repair harmless JSON syntax, then strictly validate top-1 semantics."""

    item = _object(text)
    _exact_keys(item, {"selected_id", "reason"})
    selected_id = item["selected_id"]
    reason = item["reason"]
    if not isinstance(selected_id, str) or not isinstance(reason, str):
        raise ValueError("selected_id and reason must be strings")
    if selected_id not in set(candidate_ids):
        raise ValueError("selected_id must exactly match a supplied candidate")
    if not reason.strip():
        raise ValueError("reason must be non-empty")
    return Selection(selected_id=selected_id, reason=reason.strip())


def parse_verification(text: str, candidate_ids: Sequence[str], expected_id: str) -> Verification:
    item = _object(text)
    _exact_keys(item, {"valid", "candidate_id", "issues"})
    valid, candidate_id, issues = item["valid"], item["candidate_id"], item["issues"]
    if not isinstance(valid, bool) or not isinstance(candidate_id, str):
        raise ValueError("valid must be boolean and candidate_id must be a string")
    if not isinstance(issues, list) or not all(isinstance(issue, str) for issue in issues):
        raise ValueError("issues must be a list of strings")
    if candidate_id not in set(candidate_ids):
        raise ValueError("verifier returned an unknown candidate")
    if candidate_id != expected_id:
        raise ValueError("verifier candidate_id differs from proposal")
    if valid and issues:
        raise ValueError("a valid verification cannot contain issues")
    return Verification(valid=valid, candidate_id=candidate_id, issues=issues)


def parse_synthesis_choice(text: str, verified_plan_ids: Sequence[str]) -> SynthesisChoice:
    """Parse a bounded manager choice without retranscribing a long candidate ID."""

    item = _object(text)
    _exact_keys(item, {"plan_id", "reason"})
    plan_id, reason = item["plan_id"], item["reason"]
    if not isinstance(plan_id, str) or not isinstance(reason, str):
        raise ValueError("plan_id and reason must be strings")
    if plan_id not in set(verified_plan_ids):
        raise ValueError("plan_id must exactly match a verified plan")
    if not reason.strip():
        raise ValueError("reason must be non-empty")
    return SynthesisChoice(plan_id=plan_id, reason=reason.strip())


def _object(text: str) -> dict[str, Any]:
    try:
        return parse_json_object(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"response must contain a repairable JSON object: {exc}") from exc


def _exact_keys(item: dict[str, Any], expected: set[str]) -> None:
    if set(item) != expected:
        raise ValueError(f"response keys must be exactly {sorted(expected)}")
