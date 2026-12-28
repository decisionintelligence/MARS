"""Fixed ChatTS-8B critic backends."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np

from ..paths import chatts_repo as _default_chatts_repo, critic_model_path as _default_critic_model_path
from .actor import _decode_alias, parse_json_object
from .chatts import MAX_CHATTS_TIMESERIES_PER_PROMPT, select_chatts_channels
from .data import BenchmarkDataset
from .memory_types import RetrievedCase
from .prompts import build_chatts_critic_messages, candidate_aliases
from .vllm_compat import (
    apply_vllm_transformers_compat_patches,
    map_local_gpu_index_to_physical,
    temporary_cuda_visible_devices,
    wait_for_vllm_engine_ready,
)


@dataclass(frozen=True)
class CriticConfig:
    model_path: str = ""
    chatts_repo: str = ""
    backend: str = "vllm"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_new_tokens: int = 2048
    stop_confidence: float = 0.7
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.70
    max_model_len: int = 16384

    def __post_init__(self) -> None:
        if not self.model_path:
            object.__setattr__(self, "model_path", str(_default_critic_model_path()))
        if not self.chatts_repo:
            object.__setattr__(self, "chatts_repo", str(_default_chatts_repo()))
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if self.max_model_len <= self.max_new_tokens:
            raise ValueError("max_model_len must exceed max_new_tokens")
        if self.tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")


@dataclass(frozen=True)
class CriticRequest:
    query: BenchmarkDataset
    candidates: list[str]
    cases: list[RetrievedCase]
    proposal: dict[str, Any]
    top_k: int


class ChatTSCritic:
    def __init__(self, config: CriticConfig) -> None:
        self.config = config
        self.tokenizer, self.processor, self.model = self._load_model()

    def critique_many(self, requests: list[CriticRequest]) -> list[dict[str, Any]]:
        prompts = [_format_prompt(_messages(request, self.config.stop_confidence)) for request in requests]
        timeseries = [
            _normalize_timeseries(item)
            for request in requests
            for item in select_chatts_channels(request.query).payload_items
        ]
        inputs = self.processor(text=prompts, timeseries=timeseries, padding=True, return_tensors="pt")
        import torch

        target_dtype = next(self.model.parameters()).dtype
        moved = {}
        for key, value in inputs.items():
            if torch.is_tensor(value) and torch.is_floating_point(value):
                moved[key] = value.to(device=self.model.device, dtype=target_dtype)
            elif hasattr(value, "to"):
                moved[key] = value.to(self.model.device)
            else:
                moved[key] = value
        prompt_length = moved["input_ids"].shape[1]
        with torch.no_grad():
            output = self.model.generate(
                **moved,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        texts = self.tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)
        return [
            normalize_critic_output(text, request.candidates, request.top_k, request.proposal)
            for text, request in zip(texts, requests, strict=True)
        ]

    def _load_model(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[self.config.dtype]
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, trust_remote_code=True)
        processor = AutoProcessor.from_pretrained(self.config.model_path, trust_remote_code=True, tokenizer=tokenizer)
        load_kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
        from transformers import PreTrainedModel as _PTM

        if hasattr(_PTM, "set_use_kernels"):
            load_kwargs["use_kernels"] = False
        model = AutoModelForCausalLM.from_pretrained(self.config.model_path, **load_kwargs)
        model.to(self.config.device).eval()
        _install_chatts_attention_mask_compat(model)
        return tokenizer, processor, model


class VLLMChatTSCritic:
    def __init__(self, config: CriticConfig) -> None:
        self.config = config
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        register_chatts_vllm(config.chatts_repo)
        apply_vllm_transformers_compat_patches()
        from vllm import LLM

        visible = _vllm_visible_device(config.device)
        with temporary_cuda_visible_devices(visible):
            self.model = LLM(
                model=config.model_path,
                trust_remote_code=True,
                dtype=config.dtype,
                max_model_len=config.max_model_len,
                tensor_parallel_size=config.tensor_parallel_size,
                gpu_memory_utilization=config.gpu_memory_utilization,
                limit_mm_per_prompt={
                    "timeseries": MAX_CHATTS_TIMESERIES_PER_PROMPT
                },
            )
            wait_for_vllm_engine_ready(self.model)

    def critique_many(self, requests: list[CriticRequest]) -> list[dict[str, Any]]:
        from vllm import SamplingParams

        inputs = []
        for request in requests:
            prompt = _format_prompt(_messages(request, self.config.stop_confidence))
            channels = select_chatts_channels(request.query)
            placeholder_count = prompt.count("<ts><ts/>")
            if placeholder_count != len(channels.payload_items):
                raise ValueError(
                    f"ChatTS prompt/payload mismatch for {request.query.dataset_id!r}: "
                    f"{placeholder_count} placeholders but "
                    f"{len(channels.payload_items)} payload items"
                )
            inputs.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {
                        "timeseries": [
                            _normalize_timeseries(item)
                            for item in channels.payload_items
                        ]
                    },
                }
            )
        outputs = self.model.generate(
            inputs,
            SamplingParams(temperature=0.0, max_tokens=self.config.max_new_tokens, n=1),
        )
        return [
            normalize_critic_output(
                output.outputs[0].text,
                request.candidates,
                request.top_k,
                request.proposal,
            )
            for output, request in zip(outputs, requests, strict=True)
        ]


class MockCritic:
    def __init__(self, config: CriticConfig) -> None:
        self.config = config

    def critique_many(self, requests: list[CriticRequest]) -> list[dict[str, Any]]:
        return [
            {
                "decision": "stop",
                "confidence": 1.0,
                "quality_score": 1.0,
                "advice": "Accepted by mock critic.",
                "issues": [],
                "accepted_top_k": request.proposal["top_k"],
                "raw_text": "",
                "parse_error": None,
            }
            for request in requests
        ]


def build_critic(config: CriticConfig):
    if config.backend == "mock":
        return MockCritic(config)
    if config.backend == "transformers":
        return ChatTSCritic(config)
    if config.backend == "vllm":
        return VLLMChatTSCritic(config)
    raise ValueError(f"Unsupported critic backend: {config.backend}")


def _install_chatts_attention_mask_compat(model: Any) -> None:
    """Ensure ChatTS receives a non-None attention_mask under Transformers >=5."""
    import torch

    orig_prep = getattr(model, "prepare_inputs_for_generation", None)
    if orig_prep is None or getattr(orig_prep, "_mars_attn_compat", False):
        return

    def _safe_prep(input_ids, *args, **kwargs):
        cache = kwargs.get("cache") or kwargs.get("past_key_values")
        past_len = cache.get_seq_length() if (cache is not None and hasattr(cache, "get_seq_length")) else 0
        if past_len > 0 and kwargs.get("timeseries") is not None:
            kwargs = dict(kwargs, timeseries=None)
        model_inputs = orig_prep(input_ids, *args, **kwargs)
        if past_len > 0:
            model_inputs["timeseries"] = None
        if model_inputs.get("attention_mask") is None and model_inputs.get("input_ids") is not None:
            ids = model_inputs["input_ids"]
            model_inputs["attention_mask"] = torch.ones(
                (ids.shape[0], ids.shape[1] + past_len),
                dtype=torch.long,
                device=ids.device,
            )
        return model_inputs

    _safe_prep._mars_attn_compat = True
    model.prepare_inputs_for_generation = _safe_prep


def _vllm_worker_site_dir() -> Path:
    return Path(__file__).resolve().parent / "_vllm_worker_site"


def _import_chatts_vllm_bootstrap() -> Any:
    site_dir = str(_vllm_worker_site_dir())
    if site_dir not in sys.path:
        sys.path.insert(0, site_dir)
    import chatts_vllm_bootstrap

    return chatts_vllm_bootstrap


def _configure_chatts_vllm_workers(chatts_repo: str | Path) -> None:
    """Register ChatTS before model initialization in spawned vLLM workers."""

    resolved_repo = Path(chatts_repo).resolve()
    site_dir = _vllm_worker_site_dir()
    sitecustomize = site_dir / "sitecustomize.py"
    if not sitecustomize.exists():
        raise FileNotFoundError(f"Missing vLLM worker bootstrap file {sitecustomize}")

    os.environ["AGENTIC_CHATTS_REPO"] = str(resolved_repo)
    existing = os.environ.get("PYTHONPATH", "")
    entries = existing.split(os.pathsep) if existing else []
    if str(site_dir) not in entries:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(site_dir), *entries])

    _import_chatts_vllm_bootstrap().install_vllm_plugin_hook()


def register_chatts_vllm(chatts_repo: str | Path) -> Path:
    """Dynamically register ChatTS for both this process and vLLM workers."""

    resolved_repo = resolve_chatts_repo(chatts_repo)
    _configure_chatts_vllm_workers(resolved_repo)
    bootstrap = _import_chatts_vllm_bootstrap()
    try:
        bootstrap.bootstrap_chatts_vllm(resolved_repo)
    except ImportError as exc:
        raise ImportError(
            "Failed to import the ChatTS vLLM registration module. Verify "
            f"--chatts-repo and vLLM compatibility. Resolved repo: {resolved_repo}. "
            f"Original error: {exc}"
        ) from exc
    return resolved_repo


def resolve_chatts_repo(chatts_repo: str | Path) -> Path:
    """Resolve a ChatTS checkout containing its vLLM registration module."""

    candidate = Path(chatts_repo).expanduser()
    registration_file = candidate / "chatts" / "vllm" / "chatts_vllm.py"
    if registration_file.exists():
        return candidate.resolve()
    raise FileNotFoundError(
        "Could not find ChatTS vLLM registration file "
        f"`chatts/vllm/chatts_vllm.py` under {candidate}"
    )


def normalize_critic_output(
    raw_text: str,
    candidates: list[str],
    top_k: int,
    proposal: dict[str, Any] | None = None,
) -> dict[str, Any]:
    try:
        parsed = parse_json_object(
            raw_text,
            required_keys=("decision", "confidence", "accepted_top_k"),
        )
        error = None
    except ValueError as exc:
        # Advice often survives a truncated accepted_top_k.  Preserve it for
        # the next Actor round instead of discarding the entire review, while
        # retaining a parse error and falling back to the proposed ranking.
        try:
            parsed = parse_json_object(raw_text, required_keys=("decision", "confidence"))
        except ValueError:
            parsed = {}
        error = str(exc)
    valid = set(candidates)
    aliases = candidate_aliases(candidates)
    proposal_top_k = proposal.get("top_k", []) if isinstance(proposal, dict) else []
    accepted: list[dict[str, Any]] = []
    seen: set[str] = set()
    raw_accepted = parsed.get("accepted_top_k", [])
    if isinstance(raw_accepted, str):
        raw_accepted = [raw_accepted]
    if not isinstance(raw_accepted, list):
        raw_accepted = []
    for item in raw_accepted:
        confidence = _unit(item.get("confidence", 0.0) if isinstance(item, dict) else parsed.get("confidence", 0.0))
        candidate = item.get("candidate_id") if isinstance(item, dict) else item
        candidate_values = candidate if isinstance(candidate, list) else [candidate]
        for value in candidate_values:
            if isinstance(value, dict):
                value = value.get("candidate_id")
            if isinstance(value, str):
                # aliases maps full ID -> short alias; decode in reverse.
                value = _decode_alias(value, {alias: candidate for candidate, alias in aliases.items()})
            if isinstance(value, str) and value in valid and value not in seen:
                seen.add(value)
                accepted.append({"candidate_id": value, "rank": len(accepted) + 1, "confidence": confidence})
            if len(accepted) == top_k:
                break
        if len(accepted) == top_k:
            break

    # A syntactically valid review can still omit/truncate the ranking.  Do
    # not turn that into a bogus empty acceptance: retain the Actor proposal
    # for this round and mark the review as structurally unusable.
    semantic_error = error
    if error is None and len(accepted) < min(top_k, len(proposal_top_k)):
        semantic_error = (
            f"Critic accepted_top_k contains only {len(accepted)} valid unique "
            f"candidates; expected {min(top_k, len(proposal_top_k))}"
        )
    if semantic_error is not None:
        accepted = _proposal_fallback(proposal_top_k, top_k)
    return {
        "decision": str(parsed.get("decision", "revise")) if parsed.get("decision") in {"stop", "revise", "abort"} else "revise",
        "confidence": _unit(parsed.get("confidence", 0.0)),
        "quality_score": _unit(parsed.get("quality_score", 0.0)),
        "advice": str(parsed.get("advice", "Return a valid signal-grounded ranking.")),
        "issues": list(parsed.get("issues", [])) if isinstance(parsed.get("issues", []), list) else [],
        "accepted_top_k": accepted,
        "raw_text": raw_text,
        "parse_error": semantic_error,
    }


def _proposal_fallback(proposal_top_k: list[Any], top_k: int) -> list[dict[str, Any]]:
    fallback: list[dict[str, Any]] = []
    for item in proposal_top_k:
        candidate = item.get("candidate_id") if isinstance(item, dict) else item
        if not isinstance(candidate, str):
            continue
        confidence = _unit(item.get("confidence", 0.0)) if isinstance(item, dict) else 0.0
        fallback.append({"candidate_id": candidate, "rank": len(fallback) + 1, "confidence": confidence})
        if len(fallback) == top_k:
            break
    return fallback


def _messages(request: CriticRequest, stop_confidence: float) -> list[dict[str, str]]:
    return build_chatts_critic_messages(
        request.query,
        candidates=request.candidates,
        cases=request.cases,
        proposal=request.proposal,
        top_k=request.top_k,
        stop_confidence=stop_confidence,
    )


def _format_prompt(messages: list[dict[str, str]]) -> str:
    return (
        f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
        f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _normalize_timeseries(time_series: Any) -> list[float] | list[list[float]]:
    if isinstance(time_series, list) and (not time_series or isinstance(time_series[0], Real)):
        return [float(value) for value in time_series]
    array = np.asarray(time_series, dtype=np.float32)
    if array.ndim == 0:
        array = array.reshape(1)
    return array.tolist()


def _vllm_visible_device(device: str) -> str | None:
    if not device.startswith("cuda:"):
        return None
    return str(map_local_gpu_index_to_physical(int(device.split(":", 1)[1])))


def _unit(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
