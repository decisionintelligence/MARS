"""Qwen3.5 actor and resilient JSON output parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

try:
    import json_repair
except ImportError:  # optional production hardening
    json_repair = None

from ..paths import actor_model_path as _default_actor_model_path
from .data import BenchmarkDataset
from .memory_types import BaseRates, RetrievedCase
from .prompts import build_actor_messages, candidate_aliases
from .vllm_compat import (
    apply_vllm_transformers_compat_patches,
    map_local_gpu_index_to_physical,
    temporary_cuda_visible_devices,
    wait_for_vllm_engine_ready,
)


@dataclass(frozen=True)
class ActorConfig:
    model_path: str = ""

    def __post_init__(self) -> None:
        if not self.model_path:
            object.__setattr__(self, "model_path", str(_default_actor_model_path()))
    backend: str = "vllm"
    device: str = "cuda:1"
    dtype: str = "bfloat16"
    max_new_tokens: int = 1024
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.80


@dataclass(frozen=True)
class ActorRequest:
    query: BenchmarkDataset
    candidates: list[str]
    cases: list[RetrievedCase]
    top_k: int
    base_rates: BaseRates
    critic_feedback: dict[str, Any] | None = None
    matched_rules: dict[str, Any] | None = None


class QwenActor:
    def __init__(self, config: ActorConfig) -> None:
        self.config = config
        self.tokenizer, self.model = self._load_model()

    def select_many(self, requests: list[ActorRequest]) -> list[dict[str, Any]]:
        return [self._select(request) for request in requests]

    def _select(self, request: ActorRequest) -> dict[str, Any]:
        messages = build_actor_messages(
            request.query,
            candidates=request.candidates,
            cases=request.cases,
            top_k=request.top_k,
            critic_feedback=request.critic_feedback,
            base_rates=request.base_rates,
            matched_rules=request.matched_rules,
        )
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        import torch

        with torch.no_grad():
            output = self.model.generate(
                **encoded,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw = self.tokenizer.decode(output[0, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        return normalize_actor_output(raw, request.candidates, request.top_k)

    def _load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[self.config.dtype]
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, trust_remote_code=True)
        load_kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
        from transformers import PreTrainedModel as _PTM

        if hasattr(_PTM, "set_use_kernels"):
            load_kwargs["use_kernels"] = False
        model = AutoModelForCausalLM.from_pretrained(self.config.model_path, **load_kwargs)
        model.to(self.config.device).eval()
        return tokenizer, model


class VLLMQwenActor:
    def __init__(self, config: ActorConfig) -> None:
        self.config = config
        apply_vllm_transformers_compat_patches()
        from transformers import AutoTokenizer
        from vllm import LLM

        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path, trust_remote_code=True)
        visible = _vllm_visible_device(config.device)
        llm_kwargs: dict[str, Any] = {
            "model": config.model_path,
            "trust_remote_code": True,
            "dtype": config.dtype,
            "tensor_parallel_size": config.tensor_parallel_size,
            "gpu_memory_utilization": config.gpu_memory_utilization,
        }
        if float(config.gpu_memory_utilization) < 0.55:
            llm_kwargs["max_model_len"] = 16384
            llm_kwargs["max_num_seqs"] = 32
        try:
            import inspect as _inspect
            from vllm.engine.arg_utils import EngineArgs as _EngineArgs

            if "language_model_only" in _inspect.signature(_EngineArgs.__init__).parameters:
                llm_kwargs["language_model_only"] = True
        except Exception:
            pass
        with temporary_cuda_visible_devices(visible):
            self.model = LLM(**llm_kwargs)
            wait_for_vllm_engine_ready(self.model)

    def select_many(self, requests: list[ActorRequest]) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        prompts = [
            self.tokenizer.apply_chat_template(
                build_actor_messages(
                    request.query,
                    candidates=request.candidates,
                    cases=request.cases,
                    top_k=request.top_k,
                    critic_feedback=request.critic_feedback,
                    base_rates=request.base_rates,
                    matched_rules=request.matched_rules,
                ),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for request in requests
        ]
        outputs = self.model.generate(prompts, SamplingParams(temperature=0.0, max_tokens=self.config.max_new_tokens))
        return [
            normalize_actor_output(output.outputs[0].text, request.candidates, request.top_k)
            for output, request in zip(outputs, requests, strict=True)
        ]


class MockActor:
    def select_many(self, requests: list[ActorRequest]) -> list[dict[str, Any]]:
        results = []
        for request in requests:
            prior: dict[str, float] = {}
            for case in request.cases:
                for rank, candidate in enumerate(case.top_candidates, 1):
                    prior[candidate] = prior.get(candidate, 0.0) + max(case.retrieval_score, 0.0) / rank
            ordered = sorted(request.candidates, key=lambda item: prior.get(item, 0.0), reverse=True)[: request.top_k]
            results.append(_fallback(ordered, None, raw_text=""))
        return results


def build_actor(config: ActorConfig):
    if config.backend == "mock":
        return MockActor()
    if config.backend == "transformers":
        return QwenActor(config)
    if config.backend == "vllm":
        return VLLMQwenActor(config)
    raise ValueError(f"Unsupported actor backend: {config.backend}")


def parse_json_object(text: str, *, required_keys: tuple[str, ...] = ()) -> dict[str, Any]:
    """Parse the intended JSON object from a model response.

    ChatTS sometimes prepends a truncated Actor fragment to its Critic JSON.
    Simply taking the first/last brace then lets that fragment swallow the
    actual review.  In addition to the usual whole-response/fenced/outer-block
    attempts, scan every balanced object and prefer the first object containing
    all ``required_keys``.  ``json_repair`` is used only after strict parsing,
    and never lets a prefix object with unrelated fields win.
    """

    if not isinstance(text, str):
        raise ValueError("Model response is not a JSON object: expected text")

    stripped = text.strip()
    candidates = [stripped]
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1).strip())
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and _has_required_keys(parsed, required_keys):
                return parsed
        except (json.JSONDecodeError, TypeError) as exc:
            last_error = exc

    # A response can contain a broken prefix object followed by the real
    # review.  Decode each syntactically balanced object independently while
    # respecting JSON strings and escapes.
    for candidate in _balanced_json_objects(text):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict) and _has_required_keys(parsed, required_keys):
            return parsed

    # Even if a broken prefix contains an unclosed quote (e.g. '{"}\n{...}'),
    # scanning each '{' with raw_decode recovers a subsequent valid JSON object
    # without requiring optional json_repair.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text, match.start())
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if (
            isinstance(parsed, dict)
            and parsed
            and _has_required_keys(parsed, required_keys)
        ):
            return parsed

    if json_repair is not None:
        repair_candidates = [*candidates, *_balanced_json_objects(text)]
        # A truncated final review has no closing brace and is therefore not
        # emitted by the balanced scanner.  Try every top-level ``{`` suffix,
        # preferring starts nearest a required field.
        for match in re.finditer(r"\{", text):
            repair_candidates.append(text[match.start() :])
        # Prefer the original/outer candidate for ordinary malformed JSON.
        # Suffixes are useful for a broken prefix before a Critic object, but
        # can otherwise turn a scalar/string into an unrelated dictionary.
        ordered_candidates = list(dict.fromkeys(repair_candidates))
        if required_keys:
            # For Critic output, a broken prefix must not hide the review.
            # Try the shortest suffixes first so the actual decision object
            # wins over an outer span containing unrelated Actor fragments.
            ordered_candidates.sort(key=len)
        for candidate in ordered_candidates:
            try:
                parsed = json_repair.loads(candidate)
            except Exception as exc:  # json_repair has several parser paths.
                last_error = exc
                continue
            if isinstance(parsed, dict) and _has_required_keys(parsed, required_keys):
                return parsed
            if not required_keys and isinstance(parsed, dict) and parsed:
                return parsed

    if last_error is not None:
        raise ValueError(f"Model response is not a JSON object: {last_error}") from last_error
    raise ValueError("Model response is not a JSON object")


def _has_required_keys(value: dict[str, Any], required_keys: tuple[str, ...]) -> bool:
    return all(key in value for key in required_keys)


def _balanced_json_objects(text: str) -> list[str]:
    """Return brace-balanced object substrings, ignoring braces in strings."""

    objects: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start : index + 1])
                start = None
    return objects


def normalize_actor_output(raw_text: str, candidates: list[str], top_k: int) -> dict[str, Any]:
    try:
        parsed = parse_json_object(raw_text, required_keys=("top_k",))
    except ValueError as exc:
        return _fallback(candidates[:top_k], str(exc), raw_text)
    aliases = {alias: candidate for candidate, alias in candidate_aliases(candidates).items()}
    valid = set(candidates)
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in parsed.get("top_k", []):
        candidate = item.get("candidate_id") if isinstance(item, dict) else item
        if isinstance(candidate, str):
            candidate = _decode_alias(candidate, aliases)
        if candidate in valid and candidate not in seen:
            seen.add(candidate)
            selected.append(
                {
                    "candidate_id": candidate,
                    "rank": len(selected) + 1,
                    "confidence": _unit(item.get("confidence", 0.0) if isinstance(item, dict) else 0.0),
                    "rationale": str(item.get("rationale", "")) if isinstance(item, dict) else "",
                }
            )
        if len(selected) == top_k:
            break
    for candidate in candidates:
        if len(selected) == top_k:
            break
        if candidate not in seen:
            selected.append({"candidate_id": candidate, "rank": len(selected) + 1, "confidence": 0.0, "rationale": "Fallback completion."})
    return {
        "top_k": selected,
        "uncertainty": _unit(parsed.get("uncertainty", 0.0)),
        "raw_text": raw_text,
        "parse_error": None,
    }


def _decode_alias(value: str, aliases: dict[str, str]) -> str:
    """Accept M1, M01 and the exact generated alias."""

    value = value.strip()
    if value in aliases:
        return aliases[value]
    match = re.fullmatch(r"(?:__MARS_M|M)(\d{1,3})(?:__)?", value)
    if match:
        canonical = f"M{int(match.group(1)):02d}"
        return aliases.get(canonical, value)
    return value


def _fallback(candidates: list[str], error: str | None, raw_text: str) -> dict[str, Any]:
    return {
        "top_k": [
            {"candidate_id": candidate, "rank": rank, "confidence": 0.0, "rationale": "Retrieval fallback."}
            for rank, candidate in enumerate(candidates, 1)
        ],
        "uncertainty": 1.0,
        "raw_text": raw_text,
        "parse_error": error,
    }


def _vllm_visible_device(device: str) -> str | None:
    if not device.startswith("cuda:"):
        return None
    return str(map_local_gpu_index_to_physical(int(device.split(":", 1)[1])))


def _unit(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
