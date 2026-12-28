"""Provider-neutral mock, local vLLM, and OpenAI-compatible chat backends."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any

from .types import ChatRequest, ChatResponse


class MockChatBackend:
    """Deterministic backend for tests and end-to-end pipeline validation."""

    name = "mock"
    model = "deterministic-mock-v1"

    def complete(self, request: ChatRequest) -> ChatResponse:
        candidates = list(request.candidates)
        if not candidates:
            raise ValueError("Mock backend requires at least one candidate")
        if request.response_kind in {"selection", "plan_selection"}:
            offset = int(hashlib.sha256(request.request_id.encode()).hexdigest()[:8], 16) % len(candidates)
            payload: dict[str, Any] = {
                "selected_id": candidates[offset],
                "reason": "Deterministic mock selection from observable input.",
            }
        elif request.response_kind == "verification":
            selected_id = str(request.metadata["expected_id"])
            payload = {"valid": True, "candidate_id": selected_id, "issues": []}
        elif request.response_kind == "synthesis":
            verified_plans = list(request.metadata.get("verified_plans", []))
            if not verified_plans:
                raise ValueError("Mock synthesis requires at least one verified plan")
            candidate_counts = Counter(str(item["selected_id"]) for item in verified_plans)
            chosen = max(
                verified_plans,
                key=lambda item: (
                    candidate_counts[str(item["selected_id"])],
                    -verified_plans.index(item),
                ),
            )
            payload = {
                "plan_id": str(chosen["plan_id"]),
                "reason": "Deterministic synthesis of three verified mock plans.",
            }
        else:  # pragma: no cover - protected by the ResponseKind type
            raise ValueError(f"Unsupported response kind: {request.response_kind}")
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return ChatResponse(text=text, model=self.model, usage={"prompt_tokens": 0, "completion_tokens": 0})


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout_seconds: float = 120.0
    max_retries: int = 2
    max_tokens: int = 1024


class OpenAICompatibleBackend:
    """Dependency-free client for OpenAI-compatible chat-completions APIs."""

    name = "openai-compatible"

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self.config = config
        self.model = config.model

    def complete(self, request: ChatRequest) -> ChatResponse:
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing API key environment variable: {self.config.api_key_env}")
        body = json.dumps(
            {
                "model": self.config.model,
                "messages": request.messages,
                "temperature": 0.0,
                "max_tokens": self.config.max_tokens,
                "response_format": {"type": "json_object"},
            }
        ).encode()
        url = self.config.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            started = time.perf_counter()
            http_request = urllib.request.Request(
                url,
                data=body,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(http_request, timeout=self.config.timeout_seconds) as response:
                    payload = json.loads(response.read().decode())
                text = payload["choices"][0]["message"]["content"]
                if not isinstance(text, str):
                    raise ValueError("API response content is not a string")
                usage = {
                    key: int(value)
                    for key, value in (payload.get("usage") or {}).items()
                    if isinstance(value, (int, float))
                }
                return ChatResponse(
                    text=text,
                    model=str(payload.get("model") or self.model),
                    usage=usage,
                    latency_seconds=time.perf_counter() - started,
                )
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    time.sleep(2**attempt)
        raise RuntimeError(f"OpenAI-compatible request failed: {last_error}") from last_error


@dataclass(frozen=True)
class VLLMBackendConfig:
    model_path: str
    dtype: str = "bfloat16"
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8
    max_tokens: int = 1024


def render_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render a local chat prompt with model-internal thinking disabled when supported.

    Qwen3.5 templates expose ``enable_thinking`` and otherwise emit a long reasoning
    trace before the requested JSON. Older and non-Qwen tokenizers may reject the
    optional keyword, so retry without it only when that incompatibility is explicit.
    Other template errors remain visible.
    """

    render = tokenizer.apply_chat_template
    common = {"tokenize": False, "add_generation_prompt": True}
    try:
        return render(messages, **common, enable_thinking=False)
    except TypeError as exc:
        message = str(exc)
        if "enable_thinking" not in message and "unexpected keyword" not in message:
            raise
        return render(messages, **common)


class VLLMChatBackend:
    """Local deterministic vLLM backend, loaded only when explicitly selected."""

    name = "vllm"

    def __init__(self, config: VLLMBackendConfig) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.config = config
        self.model = config.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
        self.engine = LLM(
            model=config.model_path,
            trust_remote_code=True,
            dtype=config.dtype,
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
        )

    def complete(self, request: ChatRequest) -> ChatResponse:
        from vllm import SamplingParams

        started = time.perf_counter()
        prompt = render_chat_prompt(self.tokenizer, request.messages)
        outputs = self.engine.generate(
            [prompt], SamplingParams(temperature=0.0, max_tokens=self.config.max_tokens)
        )
        output = outputs[0].outputs[0]
        usage = {
            "prompt_tokens": len(outputs[0].prompt_token_ids),
            "completion_tokens": len(output.token_ids),
        }
        return ChatResponse(
            text=output.text,
            model=self.model,
            usage=usage,
            latency_seconds=time.perf_counter() - started,
        )
