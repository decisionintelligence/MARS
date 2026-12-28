"""Shared types for reproducible LLM model-selection baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

BaselineMethod = Literal["llm_ms_meta", "llm_ms_meta_cot", "automl_agent_adapt"]
ResponseKind = Literal["selection", "plan_selection", "verification", "synthesis"]


@dataclass(frozen=True)
class ChatRequest:
    """A provider-neutral chat request with non-provider control metadata."""

    messages: list[dict[str, str]]
    response_kind: ResponseKind
    candidates: tuple[str, ...]
    request_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatResponse:
    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_seconds: float = 0.0


class ChatBackend(Protocol):
    """Minimal interface implemented by mock, local, and HTTP backends."""

    name: str
    model: str

    def complete(self, request: ChatRequest) -> ChatResponse:
        """Return one non-streaming response for ``request``."""
