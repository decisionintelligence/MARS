"""Fixed-world torchrun implementation for multivariate lambda-0.7 training."""

from __future__ import annotations

import gc
import json
import random
import shutil
import time
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from ..config import MultivariateTrainingConfig
from ..encoder import DualGateEncoder
from .data import (
    LISTWISE_COST_STRATEGY,
    SelectionListwiseDataset,
    collate_listwise,
)
from .distributed import (
    COLLECTIVE_TIMEOUT_MINUTES,
    DistributedContext,
    ExactDistributedEpochSampler,
    PhaseTimings,
    average_gradients,
    collective_raise_if_failed,
    distributed_multivariate_objective,
    gather_rank_objects,
)
from .losses import MultiTaskLossBreakdown
from .trainer import (
    _encode_listwise_batch,
    _restore_rng_state,
    _rng_state,
    create_model,
    evaluate_multivariate,
    set_seed,
    validate_multivariate_artifacts,
    validation_is_better,
)
from .utils import (
    cosine_schedule,
    grouped_parameters,
    load_resume_checkpoint,
    load_warm_start_checkpoint,
    save_checkpoint,
)


_DDP_PROFILE = "M_dualgate_lambda0_v1_ddp"


def _validate_balanced_timeout_sampler(sampler: ExactDistributedEpochSampler) -> None:
    if COLLECTIVE_TIMEOUT_MINUTES == 60 and (
        sampler.cost_strategy != LISTWISE_COST_STRATEGY or not sampler.cost_hash
    ):
        raise ValueError(
            "60-minute D248 compute allowance requires the validated cost-balanced sampler"
        )


_OBJECTIVE = {
    "formula": "0.3 * contrastive + 0.7 * listwise_regret",
    "contrastive_weight": 0.3,
    "listwise_regret_weight": 0.7,
    "consistency_weight": 0.0,
    "lambda_sweep": False,
}


def _optimizer_scheduler(
    model: DualGateEncoder,
    config: MultivariateTrainingConfig,
    *,
    dataset_size: int,
    world_size: int,
):
    optimizer = torch.optim.AdamW(
        grouped_parameters(
            model,
            llm_lr=config.llm_lr,
            encoder_lr=config.encoder_lr,
            weight_decay=config.weight_decay,
        )
    )
    logical_microbatches = (dataset_size + world_size - 1) // world_size
    updates_per_epoch = (
        logical_microbatches + config.grad_accum_steps - 1
    ) // config.grad_accum_steps
    scheduler = cosine_schedule(
        optimizer,
        warmup_steps=config.warmup_steps,
        training_steps=updates_per_epoch * config.num_epochs,
    )
    return optimizer, scheduler, updates_per_epoch


def _inactive_anchor(model: DistributedDataParallel) -> torch.Tensor:
    terms = [
        parameter.reshape(-1)[0] * 0.0
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    if not terms:
        raise RuntimeError("distributed model has no trainable parameters")
    return torch.stack(terms).sum()


def _empty_local_embeddings(
    config: MultivariateTrainingConfig,
    context: DistributedContext,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = (
        torch.bfloat16
        if config.use_bf16 and context.device.type == "cuda"
        else torch.float32
    )
    return (
        torch.zeros(
            (1, config.encoder.projection_dim),
            dtype=dtype,
            device=context.device,
        ),
        torch.zeros(
            (1, config.list_size, config.encoder.projection_dim),
            dtype=dtype,
            device=context.device,
        ),
        torch.zeros(
            (1, config.list_size), dtype=torch.float32, device=context.device
        ),
    )


def _microstep(
    ddp_model: DistributedDataParallel,
    dataset: SelectionListwiseDataset,
    dataset_index: int | None,
    *,
    active_count: int,
    accumulation_sample_count: int,
    config: MultivariateTrainingConfig,
    context: DistributedContext,
    timings: PhaseTimings,
) -> MultiTaskLossBreakdown:
    """Run one global microbatch with no DDP reduction during backward."""

    batch_started = time.perf_counter()
    active = dataset_index is not None
    local_query, local_candidates, local_regrets = _empty_local_embeddings(
        config, context
    )
    anchor: torch.Tensor | None = None
    with ddp_model.no_sync():
        error: BaseException | None = None
        try:
            if active:
                batch = collate_listwise([dataset[int(dataset_index)]])
                autocast = (
                    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if config.use_bf16 and context.device.type == "cuda"
                    else nullcontext()
                )
                with autocast:
                    local_query, local_candidates, local_regrets = (
                        _encode_listwise_batch(
                            ddp_model,
                            batch,
                            config,
                            context.device,
                            timings,
                        )
                    )
            else:
                anchor = _inactive_anchor(ddp_model)
        except BaseException as exc:
            error = exc
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
        collective_raise_if_failed(context, error, phase="forward")

        error = None
        try:
            with timings.measure("collective_wait", context.device):
                losses = distributed_multivariate_objective(
                    local_query,
                    local_candidates,
                    local_regrets,
                    active=active,
                    context=context,
                    contrastive_temperature=config.contrastive_temperature,
                    listwise_temperature=config.listwise_temperature,
                    listwise_true_temperature=config.listwise_true_temperature,
                    listwise_weight=config.listwise_lambda,
                    sample_weight=active_count / accumulation_sample_count,
                    inactive_anchor=anchor,
                )
        except BaseException as exc:
            error = exc
        collective_raise_if_failed(context, error, phase="loss_gather")

        error = None
        try:
            with timings.measure("backward", context.device):
                losses.total.backward()
        except BaseException as exc:
            error = exc
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
        collective_raise_if_failed(context, error, phase="backward")
    timings.add("batch", time.perf_counter() - batch_started)
    return losses


def _snapshot_trainable(model: DualGateEncoder) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _restore_trainable(
    model: DualGateEncoder, state: dict[str, torch.Tensor]
) -> None:
    parameters = dict(model.named_parameters())
    expected = {
        name for name, parameter in parameters.items() if parameter.requires_grad
    }
    if set(state) != expected:
        raise RuntimeError("preflight trainable snapshot does not match model")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(parameters[name].device))


def _memory_preflight(
    ddp_model: DistributedDataParallel,
    model: DualGateEncoder,
    optimizer: torch.optim.Optimizer,
    dataset: SelectionListwiseDataset,
    sampler: ExactDistributedEpochSampler,
    config: MultivariateTrainingConfig,
    context: DistributedContext,
) -> dict[str, Any]:
    """Run accumulation and first optimizer materialization, then roll back."""

    if sampler.position >= sampler.logical_microbatches:
        return {"skipped": "sampler epoch already complete"}
    timings = PhaseTimings()
    rng_before = _rng_state()
    model_before = _snapshot_trainable(model)
    optimizer.zero_grad(set_to_none=True)
    start = sampler.position
    stop = min(start + config.grad_accum_steps, sampler.logical_microbatches)
    window_count = sum(
        sampler.active_count_at(item) for item in range(start, stop)
    )
    try:
        for position in range(start, stop):
            _microstep(
                ddp_model,
                dataset,
                sampler.index_at(position),
                active_count=sampler.active_count_at(position),
                accumulation_sample_count=window_count,
                config=config,
                context=context,
                timings=timings,
            )
        error: BaseException | None = None
        try:
            with timings.measure("gradient_all_reduce", context.device):
                average_gradients(ddp_model, context)
            if config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            with timings.measure("first_optimizer_materialization", context.device):
                optimizer.step()
        except BaseException as exc:
            error = exc
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
        collective_raise_if_failed(
            context, error, phase="first_optimizer_materialization"
        )
    finally:
        optimizer.zero_grad(set_to_none=True)
        _restore_trainable(model, model_before)
        _restore_rng_state(rng_before)
    return {
        "logical_microbatches": stop - start,
        "active_samples": window_count,
        "optimizer_state_materialized": True,
        "rank_timing": timings.report(context.device, context.rank),
    }


def _run_rank0_validation(
    model: DualGateEncoder,
    validation_loader: DataLoader,
    config: MultivariateTrainingConfig,
    context: DistributedContext,
    timings: PhaseTimings,
) -> dict[str, float]:
    context.barrier()
    payload: list[Any] = [None]
    if context.is_main:
        try:
            with timings.measure("validation", context.device):
                payload[0] = {
                    "metrics": evaluate_multivariate(
                        model,
                        validation_loader,
                        config,
                        context.device,
                        timings,
                    ),
                    "error": None,
                }
        except BaseException as exc:
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
            payload[0] = {
                "metrics": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
    dist.broadcast_object_list(payload, src=0)
    result = payload[0]
    if result["error"] is not None:
        raise RuntimeError(f"rank0 validation failed: {result['error']}")
    context.barrier()
    return result["metrics"]


def _rank_states(
    context: DistributedContext, timings: PhaseTimings
) -> list[Any] | None:
    return gather_rank_objects(
        context,
        {
            "rank": context.rank,
            "rng_state": _rng_state(),
            "timings": timings.report(context.device, context.rank),
        },
    )


def _save_distributed(
    *,
    model: DualGateEncoder,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    paths: list[Path],
    metadata: dict[str, Any],
    sampler: ExactDistributedEpochSampler,
    context: DistributedContext,
    timings: PhaseTimings,
) -> None:
    per_rank = _rank_states(context, timings)
    error: BaseException | None = None
    if context.is_main:
        try:
            payload = {
                **metadata,
                "distributed_state": {
                    "world_size": context.world_size,
                    "backend": context.backend,
                    "sampler": sampler.state_dict(),
                    "cost_balance": sampler.epoch_diagnostics(),
                    "per_rank": per_rank,
                    "scaler": None,
                },
            }
            for path in paths:
                save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    path,
                    payload,
                    scaler=None,
                )
        except BaseException as exc:
            error = exc
    collective_raise_if_failed(context, error, phase="rank0_checkpoint_save")
    context.barrier()


def _restore_resume_metadata(
    metadata: dict[str, Any],
    sampler: ExactDistributedEpochSampler,
    context: DistributedContext,
) -> tuple[int, dict[str, float] | None, int]:
    if metadata.get("training_profile") != _DDP_PROFILE:
        raise ValueError("resume checkpoint is not the distributed M profile")
    state = metadata.get("distributed_state") or {}
    if int(state.get("world_size", -1)) != context.world_size:
        raise ValueError("resume world size differs from checkpoint world size")
    sampler_state = state.get("sampler") or {}
    expected = {
        "dataset_size": sampler.dataset_size,
        "num_replicas": sampler.num_replicas,
        "seed": sampler.seed,
    }
    if any(int(sampler_state.get(key, -1)) != value for key, value in expected.items()):
        raise ValueError("resume sampler contract differs")
    expected_cost_state = {
        "cost_strategy": sampler.cost_strategy,
        "cost_hash": sampler.cost_hash,
        "ordering": sampler.state_dict()["ordering"],
    }
    if any(
        sampler_state.get(key) != value
        for key, value in expected_cost_state.items()
    ):
        raise ValueError("resume sampler cost strategy/hash/order differs")
    sampler.set_state(
        epoch=int(sampler_state["epoch"]),
        position=int(sampler_state["position"]),
    )
    per_rank = state.get("per_rank") or []
    if len(per_rank) != context.world_size:
        raise ValueError("resume checkpoint lacks per-rank state")
    rank_state = per_rank[context.rank]
    if int(rank_state.get("rank", -1)) != context.rank:
        raise ValueError("resume per-rank state ordering is invalid")
    _restore_rng_state(rank_state.get("rng_state"))
    return (
        int(metadata.get("optimizer_step", 0)),
        metadata.get("best_validation"),
        int(metadata.get("completed_epochs", 0)),
    )


def _common_metadata(
    *,
    optimizer_step: int,
    completed_epochs: int,
    best_validation: dict[str, float] | None,
    audit: dict[str, Any],
    warm_start_report: Any,
    config: MultivariateTrainingConfig,
    preflight: dict[str, Any],
    updates_per_epoch: int,
    validation: dict[str, float] | None = None,
    train_last: dict[str, float] | None = None,
    smoke_stop: bool = False,
) -> dict[str, Any]:
    return {
        "training_profile": _DDP_PROFILE,
        "optimizer_step": optimizer_step,
        "completed_epochs": completed_epochs,
        "train_last": train_last,
        "validation": validation,
        "best_validation": best_validation,
        "objective": _OBJECTIVE,
        "validation_groups": audit["validation_groups"],
        "manifest_sha256": audit["manifest_sha256"],
        "warm_start": (
            warm_start_report.to_dict()
            if warm_start_report is not None
            else None
        ),
        "resume_source": config.resume_checkpoint,
        "preflight": preflight,
        "updates_per_epoch": updates_per_epoch,
        "smoke_stop": smoke_stop,
    }


def _validate_decide_save(
    *,
    model: DualGateEncoder,
    validation_loader: DataLoader,
    validation_config: MultivariateTrainingConfig,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    sampler: ExactDistributedEpochSampler,
    context: DistributedContext,
    timings: PhaseTimings,
    best_validation: dict[str, float] | None,
    best_path: Path,
    latest_path: Path,
    metadata_args: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float] | None]:
    validation = _run_rank0_validation(
        model, validation_loader, validation_config, context, timings
    )
    decision: list[Any] = [None]
    if context.is_main:
        improved = validation_is_better(validation, best_validation)
        updated = dict(validation) if improved else best_validation
        decision[0] = {"improved": improved, "best_validation": updated}
    dist.broadcast_object_list(decision, src=0)
    best_validation = decision[0]["best_validation"]
    metadata = _common_metadata(
        best_validation=best_validation,
        validation=validation,
        **metadata_args,
    )
    paths = [latest_path]
    if decision[0]["improved"]:
        paths.append(best_path)
    _save_distributed(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        paths=paths,
        metadata=metadata,
        sampler=sampler,
        context=context,
        timings=timings,
    )
    return validation, best_validation


def train_multivariate_distributed(
    config: MultivariateTrainingConfig,
) -> dict[str, object]:
    """Run fixed per-rank batch1 × accumulation2 torchrun training."""

    context = DistributedContext.initialize(
        enabled=True, backend=config.distributed_backend
    )
    timings = PhaseTimings()
    try:
        bounded_smoke_steps = (
            config.smoke_high_cost_steps
            if config.smoke_high_cost_steps is not None
            else config.smoke_steps
        )
        if context.device.type == "cuda" and context.world_size != 8:
            if bounded_smoke_steps is None:
                raise ValueError("full CUDA DDP training requires world size 8")
        if context.device.type == "cpu" and bounded_smoke_steps is None:
            raise ValueError("CPU DDP is supported only with a bounded smoke mode")
        if config.preflight_only:
            raise ValueError("run static --preflight-only without --distributed")

        error: BaseException | None = None
        try:
            audit = validate_multivariate_artifacts(config)
        except BaseException as exc:
            error = exc
        collective_raise_if_failed(context, error, phase="artifact_validation")
        set_seed(config.seed)
        output_dir = Path(config.output_dir)
        error: BaseException | None = None
        if context.is_main:
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / "encoder_config_M_dualgate_lambda0_v1.json").write_text(
                    json.dumps(asdict(config), indent=2), encoding="utf-8"
                )
                (output_dir / "preflight_static_report.json").write_text(
                    json.dumps(audit, indent=2), encoding="utf-8"
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="rank0_output_setup")
        context.barrier()

        started = time.perf_counter()
        data_dir = Path(config.data_dir)
        error: BaseException | None = None
        try:
            train_dataset = SelectionListwiseDataset(
                data_dir / config.train_datasets_file,
                data_dir / config.train_listwise_file,
                expected_list_size=config.list_size,
                max_samples=config.max_train_samples,
                seed=config.seed,
            )
            validation_dataset = SelectionListwiseDataset(
                data_dir / config.validation_datasets_file,
                data_dir / config.validation_listwise_file,
                expected_list_size=config.list_size,
                max_samples=config.max_validation_samples,
                seed=config.seed,
            )
        except BaseException as exc:
            error = exc
        timings.add("source_resolve", time.perf_counter() - started)
        collective_raise_if_failed(context, error, phase="source_resolve")
        sampler = ExactDistributedEpochSampler(
            len(train_dataset),
            num_replicas=context.world_size,
            rank=context.rank,
            seed=config.seed,
            sample_costs=train_dataset.sample_costs,
            cost_strategy=train_dataset.cost_strategy,
            cost_hash=train_dataset.sample_cost_hash,
            high_cost_first=config.smoke_high_cost_steps is not None,
        )
        _validate_balanced_timeout_sampler(sampler)
        error = None
        if context.is_main:
            try:
                (output_dir / "cost_balance_plan_epoch0.json").write_text(
                    json.dumps(sampler.epoch_diagnostics(), indent=2),
                    encoding="utf-8",
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="cost_balance_plan")
        validation_config = replace(
            config, batch_size=1, encode_micro_batch=1, grad_accum_steps=2
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=1,
            shuffle=False,
            collate_fn=collate_listwise,
            drop_last=False,
        )

        error = None
        warm_start_report = None
        try:
            model = create_model(config).to(context.device)
            if config.warm_start_checkpoint:
                warm_start_report = load_warm_start_checkpoint(
                    model, config.warm_start_checkpoint
                )
        except BaseException as exc:
            error = exc
            if context.device.type == "cuda":
                torch.cuda.empty_cache()
        collective_raise_if_failed(context, error, phase="model_initialization")
        error = None
        if context.is_main and warm_start_report is not None:
            try:
                (output_dir / "warm_start_report.json").write_text(
                    json.dumps(warm_start_report.to_dict(), indent=2),
                    encoding="utf-8",
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="warm_start_report")
        ddp_model = DistributedDataParallel(
            model,
            device_ids=[context.local_rank] if context.device.type == "cuda" else None,
            output_device=context.local_rank if context.device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        set_seed(config.seed + context.rank)
        if context.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(context.device)

        error = None
        try:
            optimizer, scheduler, updates_per_epoch = _optimizer_scheduler(
                model,
                config,
                dataset_size=len(train_dataset),
                world_size=context.world_size,
            )
        except BaseException as exc:
            error = exc
        collective_raise_if_failed(context, error, phase="optimizer_initialization")
        optimizer_step = 0
        completed_epochs = 0
        best_validation: dict[str, float] | None = None
        error = None
        if config.resume_checkpoint:
            try:
                metadata = load_resume_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    config.resume_checkpoint,
                    scaler=None,
                )
                if metadata.get("manifest_sha256") != audit["manifest_sha256"]:
                    raise ValueError("resume artifact manifest hash differs")
                optimizer_step, best_validation, completed_epochs = (
                    _restore_resume_metadata(metadata, sampler, context)
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="resume_load")

        local_preflight = _memory_preflight(
            ddp_model,
            model,
            optimizer,
            train_dataset,
            sampler,
            config,
            context,
        )
        gathered_preflight = gather_rank_objects(context, local_preflight)
        preflight_payload: list[Any] = [gathered_preflight]
        dist.broadcast_object_list(preflight_payload, src=0)
        preflight = {"per_rank": preflight_payload[0]}
        error = None
        if context.is_main:
            try:
                (output_dir / "preflight_report.json").write_text(
                    json.dumps(
                        {
                            "static_artifact_validation": audit,
                            "real_optimizer_preflight": preflight,
                            "memory_safe": True,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="preflight_report")
        del optimizer, scheduler
        gc.collect()
        if context.device.type == "cuda":
            torch.cuda.empty_cache()
        optimizer, scheduler, updates_per_epoch = _optimizer_scheduler(
            model,
            config,
            dataset_size=len(train_dataset),
            world_size=context.world_size,
        )
        if config.resume_checkpoint:
            metadata = load_resume_checkpoint(
                model, optimizer, scheduler, config.resume_checkpoint, scaler=None
            )
            if metadata.get("manifest_sha256") != audit["manifest_sha256"]:
                raise ValueError("resume artifact manifest hash differs")
            optimizer_step, best_validation, completed_epochs = (
                _restore_resume_metadata(metadata, sampler, context)
            )

        best_path = output_dir / config.best_checkpoint_name
        latest_path = output_dir / config.latest_checkpoint_name
        error: BaseException | None = None
        if config.resume_checkpoint and best_validation is not None and context.is_main:
            try:
                if not best_path.is_file():
                    source_best = Path(config.resume_checkpoint).with_name(
                        config.best_checkpoint_name
                    )
                    if not source_best.is_file():
                        raise FileNotFoundError(
                            "resume requires prior best checkpoint beside latest"
                        )
                    temporary = best_path.with_name(
                        f".{best_path.name}.resume-copy"
                    )
                    shutil.copy2(source_best, temporary)
                    temporary.replace(best_path)
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="resume_best_checkpoint")
        context.barrier()

        invocation_start_step = optimizer_step
        smoke_target = (
            invocation_start_step + bounded_smoke_steps
            if bounded_smoke_steps is not None
            else None
        )
        history: list[dict[str, Any]] = []
        stop_requested = False
        last_train: dict[str, float] = {}
        optimizer.zero_grad(set_to_none=True)
        model.train()

        while sampler.epoch < config.num_epochs and not stop_requested:
            while sampler.position < sampler.logical_microbatches:
                position = sampler.position
                losses = _microstep(
                    ddp_model,
                    train_dataset,
                    sampler.index_at(position),
                    active_count=sampler.active_count_at(position),
                    accumulation_sample_count=sampler.accumulation_window_count(
                        position, config.grad_accum_steps
                    ),
                    config=config,
                    context=context,
                    timings=timings,
                )
                sampler.advance(position + 1)
                should_update = (
                    sampler.position % config.grad_accum_steps == 0
                    or sampler.position == sampler.logical_microbatches
                )
                last_train = {
                    "total": float(
                        0.3 * losses.contrastive.detach()
                        + 0.7 * losses.listwise_regret.detach()
                    ),
                    "contrastive": float(losses.contrastive.detach()),
                    "listwise_regret": float(losses.listwise_regret.detach()),
                }
                if not should_update:
                    continue

                error = None
                try:
                    with timings.measure("gradient_all_reduce", context.device):
                        average_gradients(ddp_model, context)
                    if config.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.grad_clip
                        )
                    with timings.measure("step", context.device):
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                except BaseException as exc:
                    error = exc
                    if context.device.type == "cuda":
                        torch.cuda.empty_cache()
                collective_raise_if_failed(context, error, phase="optimizer_step")
                optimizer_step += 1

                if optimizer_step % config.eval_every_n_steps == 0:
                    validation, best_validation = _validate_decide_save(
                        model=model,
                        validation_loader=validation_loader,
                        validation_config=validation_config,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        sampler=sampler,
                        context=context,
                        timings=timings,
                        best_validation=best_validation,
                        best_path=best_path,
                        latest_path=latest_path,
                        metadata_args={
                            "optimizer_step": optimizer_step,
                            "completed_epochs": completed_epochs,
                            "audit": audit,
                            "warm_start_report": warm_start_report,
                            "config": config,
                            "preflight": preflight,
                            "updates_per_epoch": updates_per_epoch,
                            "train_last": last_train,
                        },
                    )
                    history.append(
                        {
                            "epoch": sampler.epoch + 1,
                            "optimizer_step": optimizer_step,
                            "validation": validation,
                        }
                    )

                if smoke_target is not None and optimizer_step >= smoke_target:
                    stop_requested = True
                    break

            if stop_requested:
                break
            sampler.next_epoch()
            completed_epochs = sampler.epoch
            validation, best_validation = _validate_decide_save(
                model=model,
                validation_loader=validation_loader,
                validation_config=validation_config,
                optimizer=optimizer,
                scheduler=scheduler,
                sampler=sampler,
                context=context,
                timings=timings,
                best_validation=best_validation,
                best_path=best_path,
                latest_path=latest_path,
                metadata_args={
                    "optimizer_step": optimizer_step,
                    "completed_epochs": completed_epochs,
                    "audit": audit,
                    "warm_start_report": warm_start_report,
                    "config": config,
                    "preflight": preflight,
                    "updates_per_epoch": updates_per_epoch,
                    "train_last": last_train,
                },
            )
            history.append(
                {
                    "epoch": completed_epochs,
                    "optimizer_step": optimizer_step,
                    "train_last": last_train,
                    "validation": validation,
                }
            )

        if stop_requested:
            _save_distributed(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                paths=[latest_path],
                metadata=_common_metadata(
                    optimizer_step=optimizer_step,
                    completed_epochs=completed_epochs,
                    best_validation=best_validation,
                    audit=audit,
                    warm_start_report=warm_start_report,
                    config=config,
                    preflight=preflight,
                    updates_per_epoch=updates_per_epoch,
                    train_last=last_train,
                    smoke_stop=True,
                ),
                sampler=sampler,
                context=context,
                timings=timings,
            )

        result: dict[str, object] = {
            "training_profile": _DDP_PROFILE,
            "objective": _OBJECTIVE,
            "world_size": context.world_size,
            "global_effective_batch_size": (
                context.world_size
                * config.batch_size
                * config.grad_accum_steps
            ),
            "optimizer_steps": optimizer_step,
            "completed_epochs": completed_epochs,
            "sampler": sampler.state_dict(),
            "cost_balance": sampler.epoch_diagnostics(),
            "best_checkpoint": str(best_path),
            "latest_checkpoint": str(latest_path),
            "best_validation": best_validation,
            "validation_groups": audit["validation_groups"],
            "evaluation_inputs": [],
            "preflight": preflight,
            "smoke_stop": stop_requested,
            "history": history,
        }
        rank_reports = gather_rank_objects(
            context, timings.report(context.device, context.rank)
        )
        error = None
        if context.is_main:
            try:
                result["rank_reports"] = rank_reports
                (output_dir / "metrics_M_dualgate_lambda0_v1.json").write_text(
                    json.dumps(result, indent=2), encoding="utf-8"
                )
            except BaseException as exc:
                error = exc
        collective_raise_if_failed(context, error, phase="rank0_metrics_save")
        context.barrier()
        if context.is_main:
            return result
        return {
            "training_profile": _DDP_PROFILE,
            "rank": context.rank,
            "optimizer_steps": optimizer_step,
            "sampler": sampler.state_dict(),
        }
    finally:
        context.close()
