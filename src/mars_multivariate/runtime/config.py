"""Immutable defaults for the final fixed-critic evaluation path."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..paths import (
    actor_model_path as _default_actor_model_path,
    chatts_repo as _default_chatts_repo,
    critic_model_path as _default_critic_model_path,
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Multivariate evaluation settings; guided re-retrieval is intentionally absent."""

    benchmark_path: str
    memory_path: str
    encoder_checkpoint: str
    skillhub_path: str
    output_path: str
    encoder_config_path: str | None = None
    actor_model_path: str = field(default_factory=lambda: str(_default_actor_model_path()))
    critic_model_path: str = field(default_factory=lambda: str(_default_critic_model_path()))
    chatts_repo: str = field(default_factory=lambda: str(_default_chatts_repo()))
    actor_backend: str = "vllm"
    critic_backend: str = "vllm"
    actor_device: str = "cuda:1"
    critic_device: str = "cuda:0"
    encoder_device: str = "cuda:0"
    dtype: str = "bfloat16"
    actor_tensor_parallel_size: int = 1
    critic_tensor_parallel_size: int = 1
    actor_gpu_memory_utilization: float = 0.80
    critic_gpu_memory_utilization: float = 0.70
    critic_max_model_len: int = 16384
    top_m: int = 20
    top_k: int = 5
    actor_case_count: int = 5
    skill_alpha: float = 0.3
    skill_candidate_depth: int = 5
    max_rounds: int = 3
    early_stop_confidence: float = 0.7
    critic_max_new_tokens: int = 2048
    actor_max_new_tokens: int = 1024
    embedding_batch_size: int = 8
    eval_batch_size: int = 1
    max_records: int | None = None
    leave_one_out: bool = True
    inject_curator_rules: bool = True

    def __post_init__(self) -> None:
        if self.top_m <= 0 or self.top_k <= 0 or self.actor_case_count <= 0:
            raise ValueError("top_m, top_k, and actor_case_count must be positive")
        if not 0.0 <= self.skill_alpha <= 1.0 or self.skill_candidate_depth <= 0:
            raise ValueError("skill_alpha must be in [0, 1] and skill_candidate_depth must be positive")
        if self.max_rounds <= 0 or not 0.0 <= self.early_stop_confidence <= 1.0:
            raise ValueError("max_rounds must be positive and early_stop_confidence must be in [0, 1]")
        if self.critic_max_new_tokens <= 0 or self.actor_max_new_tokens <= 0:
            raise ValueError("actor_max_new_tokens and critic_max_new_tokens must be positive")
        if self.critic_max_model_len <= self.critic_max_new_tokens:
            raise ValueError("critic_max_model_len must exceed critic_max_new_tokens")
        if self.actor_tensor_parallel_size <= 0 or self.critic_tensor_parallel_size <= 0:
            raise ValueError("tensor_parallel_size must be positive")
        if not (0.0 < self.actor_gpu_memory_utilization <= 1.0) or not (0.0 < self.critic_gpu_memory_utilization <= 1.0):
            raise ValueError("GPU memory utilization must be in (0, 1]")
        if self.actor_backend not in {"transformers", "vllm", "mock"}:
            raise ValueError(f"Unsupported actor backend: {self.actor_backend}")
        if self.critic_backend not in {"transformers", "vllm", "mock"}:
            raise ValueError(f"Unsupported critic backend: {self.critic_backend}")
