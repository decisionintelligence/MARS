"""Configuration for the final Dual-Gate encoder path."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EncoderConfig:
    """Fixed production architecture with overrideable capacity parameters."""

    temporal_model: str = "timesnet"
    temporal_input_layout: str = "channel_major"
    channel_aggregation: str = "masked_identity_attention"
    text_model: str = "Qwen/Qwen3.5-0.8B-Base"
    temporal_dim: int = 128
    text_dim: int = 128
    projection_dim: int = 256
    temporal_d_model: int = 128
    temporal_d_ff: int = 256
    temporal_num_layers: int = 4
    temporal_top_k: int = 3
    temporal_dropout: float = 0.1
    max_ts_length: int = 1024
    max_text_length: int = 256
    text_pooling: str = "last"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    meta_feature_dim: int = 18

    def __post_init__(self) -> None:
        if self.temporal_model != "timesnet":
            raise ValueError("The production encoder requires the TimesNet temporal channel")
        if self.temporal_input_layout != "channel_major":
            raise ValueError("The temporal input layout must be channel_major")
        if self.channel_aggregation != "masked_identity_attention":
            raise ValueError("Unsupported multivariate channel aggregation")
        if self.temporal_dim != self.text_dim:
            raise ValueError("Scalar-gate fusion requires equal temporal and text dimensions")
        if min(self.temporal_dim, self.text_dim, self.projection_dim) <= 0:
            raise ValueError("Embedding dimensions must be positive")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("LoRA rank and alpha must be positive")


@dataclass(frozen=True)
class TrainingConfig:
    """Selection-aware contrastive training configuration."""

    data_dir: str
    output_dir: str
    datasets_file: str = "datasets.jsonl"
    triplets_file: str = "triplets.jsonl"
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    warm_start_checkpoint: str | None = None
    max_train_samples: int | None = None
    batch_size: int = 16
    num_epochs: int = 20
    contrastive_temperature: float = 0.07
    consistency_weight: float = 0.1
    llm_lr: float = 1e-5
    encoder_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    grad_accum_steps: int = 1
    encode_micro_batch: int = 0
    use_bf16: bool = False
    seed: int = 42

    def __post_init__(self) -> None:
        if self.contrastive_temperature <= 0:
            raise ValueError("contrastive_temperature must be positive")
        if self.consistency_weight < 0:
            raise ValueError("consistency_weight must be non-negative")
        if self.batch_size <= 0 or self.num_epochs <= 0:
            raise ValueError("batch_size and num_epochs must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")


@dataclass(frozen=True)
class MultivariateTrainingConfig:
    """Multivariate Dual-Gate training profile (default pure contrastive, lambda=0.0)."""

    data_dir: str
    output_dir: str
    train_datasets_file: str = "train_datasets.jsonl"
    validation_datasets_file: str = "validation_datasets.jsonl"
    train_listwise_file: str = "train_listwise.jsonl"
    validation_listwise_file: str = "validation_listwise.jsonl"
    train_triplets_file: str = "train_triplets.jsonl"
    validation_triplets_file: str = "validation_triplets.jsonl"
    manifest_file: str = "split_manifest.json"
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    warm_start_checkpoint: str | None = None
    resume_checkpoint: str | None = None
    max_train_samples: int | None = None
    max_validation_samples: int | None = None
    loss_type: str = "multi_task"
    listwise_lambda: float = 0.0
    contrastive_temperature: float = 0.07
    listwise_temperature: float = 0.07
    listwise_true_temperature: float = 0.05
    list_size: int = 8
    lists_per_query: int = 3
    batch_size: int = 8
    num_epochs: int = 5
    llm_lr: float = 3e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    grad_clip: float = 1.0
    seed: int = 42
    use_bf16: bool = True
    grad_accum_steps: int = 2
    encode_micro_batch: int = 8
    eval_every_n_steps: int = 200
    best_checkpoint_name: str = "checkpoint_best_M_dualgate_lambda0_v1.pt"
    latest_checkpoint_name: str = "checkpoint_latest_M_dualgate_lambda0_v1.pt"
    preflight_only: bool = False
    distributed: bool = False
    distributed_backend: str | None = None
    smoke_steps: int | None = None
    smoke_high_cost_steps: int | None = None
    resume_smoke: bool = False

    def __post_init__(self) -> None:
        if self.loss_type not in {"multi_task", "contrastive", "listwise"}:
            raise ValueError(f"Unsupported loss_type: {self.loss_type}")
        if not 0.0 <= self.listwise_lambda <= 1.0:
            raise ValueError("listwise_lambda must be in [0, 1]")
        if (
            self.contrastive_temperature <= 0
            or self.listwise_temperature <= 0
            or self.listwise_true_temperature <= 0
        ):
            raise ValueError("training temperatures must be positive")
        if self.list_size < 2 or self.lists_per_query <= 0:
            raise ValueError("M supervision requires list_size>=2 and lists_per_query>=1")
        if min(self.batch_size, self.num_epochs, self.grad_accum_steps, self.encode_micro_batch) <= 0:
            raise ValueError("batch, epoch, accumulation, and microbatch values must be positive")
        if self.eval_every_n_steps <= 0:
            raise ValueError("eval_every_n_steps must be positive")
        if self.warm_start_checkpoint and self.resume_checkpoint:
            raise ValueError("warm start and resume are mutually exclusive")
        if self.distributed_backend not in {None, "nccl", "gloo"}:
            raise ValueError("distributed_backend must be nccl or gloo")
        if self.distributed and (
            self.batch_size != 1
            or self.encode_micro_batch != 1
            or self.grad_accum_steps != 2
        ):
            raise ValueError(
                "distributed M training is fixed to per-rank batch1, microbatch1, accumulation2"
            )
        if self.smoke_steps is not None and self.smoke_steps <= 0:
            raise ValueError("smoke_steps must be positive")
        if self.smoke_high_cost_steps is not None and self.smoke_high_cost_steps <= 0:
            raise ValueError("smoke_high_cost_steps must be positive")
        if self.smoke_steps is not None and self.smoke_high_cost_steps is not None:
            raise ValueError("smoke_steps and smoke_high_cost_steps are mutually exclusive")
        if self.resume_smoke and (
            self.resume_checkpoint is None
            or (self.smoke_steps is None and self.smoke_high_cost_steps is None)
        ):
            raise ValueError(
                "resume_smoke requires resume_checkpoint and a bounded smoke mode"
            )
