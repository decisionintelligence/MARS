"""Training loop for the production Dual-Gate encoder."""

from __future__ import annotations

import gc
import hashlib
import json
import random
import shutil
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import MultivariateTrainingConfig, TrainingConfig
from ..data_contract import canonicalize_time_series
from ..encoder import DualGateEncoder, DualGateOutput
from .data import (
    BenchmarkCase,
    SelectionListwiseDataset,
    SelectionTripletDataset,
    collate_listwise,
    collate_triplets,
    prepare_channel_major_batch,
    prepare_meta_batch,
    prepare_temporal_batch,
    prepare_text_batch,
)
from .distributed import PhaseTimings
from .losses import multivariate_selection_objective, selection_objective
from .utils import (
    cosine_schedule,
    grouped_parameters,
    load_resume_checkpoint,
    load_warm_start_checkpoint,
    save_checkpoint,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_model(
    config: TrainingConfig | MultivariateTrainingConfig,
) -> DualGateEncoder:
    return DualGateEncoder(config.encoder)


def _base_encoder(
    model: DualGateEncoder | DistributedDataParallel,
) -> DualGateEncoder:
    base = model.module if isinstance(model, DistributedDataParallel) else model
    if not isinstance(base, DualGateEncoder):
        raise TypeError("expected a DualGateEncoder or its DDP wrapper")
    return base


def _phase(
    timings: PhaseTimings | None, phase: str, device: torch.device
):
    return timings.measure(phase, device) if timings is not None else nullcontext()


def _encode_once(
    model: DualGateEncoder | DistributedDataParallel,
    cases: list[BenchmarkCase],
    config: TrainingConfig | MultivariateTrainingConfig,
    device: torch.device,
    timings: PhaseTimings | None = None,
) -> DualGateOutput:
    base = _base_encoder(model)
    contracts = tuple(
        case.time_series_contract or canonicalize_time_series(case.time_series)
        for case in cases
    )
    multivariate = any(contract.declared_channel_count > 1 for contract in contracts)
    temporal_arguments = {}
    with _phase(timings, "temporal", device):
        if multivariate:
            channel_batch = prepare_channel_major_batch(
                cases, config.encoder.max_ts_length, device
            )
            temporal = channel_batch.values
            temporal_arguments = {
                "channel_mask": channel_batch.channel_mask,
                "time_mask": channel_batch.time_mask,
                "channel_ids": channel_batch.channel_ids,
            }
        else:
            # Keep the exact padded univariate preparation and encoder call path.
            temporal = prepare_temporal_batch(
                cases, config.encoder.max_ts_length, device
            )
    with _phase(timings, "text", device):
        text = prepare_text_batch(
            cases,
            base.text_encoder.tokenizer,
            config.encoder.max_text_length,
            device,
        )
        meta = prepare_meta_batch(cases, device)
    with _phase(timings, "forward", device):
        output = model(
            temporal,
            text["input_ids"],
            text.get("attention_mask"),
            meta,
            **temporal_arguments,
            return_channels=True,
        )
    assert isinstance(output, DualGateOutput)
    return output


def encode_cases(
    model: DualGateEncoder | DistributedDataParallel,
    cases: list[BenchmarkCase],
    config: TrainingConfig | MultivariateTrainingConfig,
    device: torch.device,
    timings: PhaseTimings | None = None,
) -> DualGateOutput:
    size = config.encode_micro_batch or len(cases)
    chunks = [
        _encode_once(
            model,
            cases[start : start + size],
            config,
            device,
            timings,
        )
        for start in range(0, len(cases), size)
    ]
    return DualGateOutput(
        embedding=torch.cat([item.embedding for item in chunks]),
        temporal_embedding=torch.cat([item.temporal_embedding for item in chunks]),
        text_embedding=torch.cat([item.text_embedding for item in chunks]),
        gate_weights=torch.cat([item.gate_weights for item in chunks]),
    )


def train(config: TrainingConfig) -> dict[str, float | int | str]:
    """Train the final encoder and write resumable trainable-state checkpoints."""

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(config.data_dir)
    dataset = SelectionTripletDataset(
        data_dir / config.datasets_file,
        data_dir / config.triplets_file,
        max_samples=config.max_train_samples,
        seed=config.seed,
    )
    if not dataset:
        raise ValueError("No selection triplets were loaded")
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_triplets,
        drop_last=False,
    )
    model = create_model(config).to(device)
    warm_start_report = None
    if config.warm_start_checkpoint:
        warm_start_report = load_warm_start_checkpoint(
            model, config.warm_start_checkpoint
        )
    optimizer = torch.optim.AdamW(
        grouped_parameters(
            model,
            llm_lr=config.llm_lr,
            encoder_lr=config.encoder_lr,
            weight_decay=config.weight_decay,
        )
    )
    update_steps = max(1, (len(loader) + config.grad_accum_steps - 1) // config.grad_accum_steps)
    scheduler = cosine_schedule(
        optimizer,
        warmup_steps=config.warmup_steps,
        training_steps=update_steps * config.num_epochs,
    )
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    if warm_start_report is not None:
        (output_dir / "warm_start_report.json").write_text(
            json.dumps(warm_start_report.to_dict(), indent=2), encoding="utf-8"
        )

    global_step = 0
    last_metrics: dict[str, float] = {}
    optimizer.zero_grad(set_to_none=True)
    model.train()
    for epoch in range(1, config.num_epochs + 1):
        progress = tqdm(loader, desc=f"epoch {epoch}/{config.num_epochs}")
        for batch_index, batch in enumerate(progress, start=1):
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if config.use_bf16 and device.type == "cuda"
                else nullcontext()
            )
            with autocast:
                query = encode_cases(model, batch["query"], config, device)
                positive = encode_cases(model, batch["positive"], config, device)
                negative = encode_cases(model, batch["negative"], config, device)
                losses = selection_objective(
                    query.embedding,
                    positive.embedding,
                    negative.embedding,
                    channel_pairs=(
                        (query.temporal_embedding, query.text_embedding),
                        (positive.temporal_embedding, positive.text_embedding),
                        (negative.temporal_embedding, negative.text_embedding),
                    ),
                    temperature=config.contrastive_temperature,
                    consistency_weight=config.consistency_weight,
                )
                backward_loss = losses.total / config.grad_accum_steps
            backward_loss.backward()
            should_update = batch_index % config.grad_accum_steps == 0 or batch_index == len(loader)
            if should_update:
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            global_step += 1
            last_metrics = {
                "total": float(losses.total.detach()),
                "contrastive": float(losses.contrastive.detach()),
                "consistency": float(losses.consistency.detach()),
            }
            progress.set_postfix(last_metrics)
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            output_dir / "checkpoint_latest.pt",
            {
                "epoch": epoch,
                "step": global_step,
                "metrics": last_metrics,
                "warm_start": (
                    warm_start_report.to_dict() if warm_start_report is not None else None
                ),
            },
        )
    result: dict[str, float | int | str] = {
        "epochs": config.num_epochs,
        "steps": global_step,
        "checkpoint": str(output_dir / "checkpoint_latest.pt"),
        **last_metrics,
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def estimate_activation_memory(
    config: MultivariateTrainingConfig,
    *,
    max_channels: int,
    sequence_length: int,
) -> dict[str, object]:
    """Conservative D-max activation estimate and effective-batch fallback plan."""

    patch_steps = max(1, (min(sequence_length, config.encoder.max_ts_length) + 7) // 8)
    bytes_per_value = 2 if config.use_bf16 else 4
    input_bytes = (
        config.encode_micro_batch
        * max_channels
        * min(sequence_length, config.encoder.max_ts_length)
        * bytes_per_value
    )
    saved_temporal_bytes = (
        config.encode_micro_batch
        * max_channels
        * patch_steps
        * (config.encoder.temporal_d_model + config.encoder.temporal_d_ff)
        * config.encoder.temporal_num_layers
        * 6
        * bytes_per_value
    )
    fallback = (
        [{"batch_size": 1, "encode_micro_batch": 1, "grad_accum_steps": 2}]
        if config.distributed
        else [
            {"batch_size": 8, "encode_micro_batch": 8, "grad_accum_steps": 2},
            {"batch_size": 4, "encode_micro_batch": 4, "grad_accum_steps": 4},
            {"batch_size": 2, "encode_micro_batch": 2, "grad_accum_steps": 8},
            {"batch_size": 1, "encode_micro_batch": 1, "grad_accum_steps": 16},
        ]
    )
    return {
        "max_declared_channels": max_channels,
        "max_sequence_length": sequence_length,
        "authorized_initial": fallback[0],
        "effective_batch_size": 16,
        "effective_batch_assumes_world_size": 8 if config.distributed else 1,
        "input_mib": input_bytes / (1024**2),
        "conservative_temporal_saved_activation_gib": saved_temporal_bytes / (1024**3),
        "excludes_qwen_and_optimizer_memory": True,
        "oom_fallback_order": fallback,
        "fallback_preserves_effective_batch_size": True,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_multivariate_artifacts(
    config: MultivariateTrainingConfig,
) -> dict[str, object]:
    """Validate the authorized 900/200 split and every supervision boundary."""

    data_dir = Path(config.data_dir)
    manifest_path = data_dir / config.manifest_file
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source", {}).get("evaluation_inputs") != []:
        raise ValueError("artifact manifest must prove that evaluation inputs were never read")
    expected_groups = ["CalIt2", "Exathlon", "PSM", "TODS"]
    if manifest.get("validation_groups") != expected_groups:
        raise ValueError("validation groups do not match the authorized fixed holdout")
    counts = manifest.get("counts") or {}
    if counts.get("train") != 900 or counts.get("validation") != 200:
        raise ValueError("authorized M artifacts require exactly 900 train and 200 validation rows")
    supervision = manifest.get("supervision") or {}
    required_supervision = {
        "top_k": 5,
        "list_size": 8,
        "lists_per_query": 3,
        "hard_negative_ratio": 0.6,
        "transfer_metric": "vus_pr",
        "partition_local_mining": True,
        "same_file_excluded": True,
        "overlapping_segments_excluded": True,
        "contains_raw_time_series": False,
    }
    if any(supervision.get(key) != value for key, value in required_supervision.items()):
        raise ValueError("artifact supervision settings differ from the authorized profile")
    for name, metadata in (manifest.get("artifact_files") or {}).items():
        if _sha256_file(data_dir / name) != metadata.get("sha256"):
            raise ValueError(f"artifact hash mismatch: {name}")

    split_data: dict[str, dict[str, dict[str, object]]] = {}
    max_channels = 0
    max_length = 0
    for split, datasets_file, listwise_file, triplets_file, expected_count in (
        (
            "train",
            config.train_datasets_file,
            config.train_listwise_file,
            config.train_triplets_file,
            900,
        ),
        (
            "validation",
            config.validation_datasets_file,
            config.validation_listwise_file,
            config.validation_triplets_file,
            200,
        ),
    ):
        dataset_rows = [
            json.loads(line)
            for line in (data_dir / datasets_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(dataset_rows) != expected_count:
            raise ValueError(f"{split} dataset count differs from manifest")
        indexed = {str(row["dataset_id"]): row for row in dataset_rows}
        if len(indexed) != expected_count:
            raise ValueError(f"duplicate dataset id in {split} datasets")
        split_data[split] = indexed
        for row in dataset_rows:
            summary = row["series"]
            max_channels = max(max_channels, int(summary["declared_channel_count"]))
            max_length = max(max_length, int(summary["sequence_length"]))
        list_rows = [
            json.loads(line)
            for line in (data_dir / listwise_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(list_rows) != expected_count * config.lists_per_query:
            raise ValueError(f"{split} must contain exactly three lists per query")
        query_counts: dict[str, int] = {}
        for entry in list_rows:
            query_id = str(entry["query_id"])
            candidate_ids = [str(value) for value in entry["candidate_ids"]]
            regrets = [float(value) for value in entry["regrets"]]
            if query_id not in indexed or any(value not in indexed for value in candidate_ids):
                raise ValueError(f"{split} supervision crosses partition boundaries")
            if len(candidate_ids) != 8 or len(set(candidate_ids)) != 8:
                raise ValueError("listwise supervision must contain eight unique candidates")
            if regrets != sorted(regrets):
                raise ValueError("listwise supervision must be ordered by ascending regret")
            query_file = indexed[query_id]["file_name"]
            if any(indexed[value]["file_name"] == query_file for value in candidate_ids):
                raise ValueError("same-file case present in listwise supervision")
            query_counts[query_id] = query_counts.get(query_id, 0) + 1
        if set(query_counts.values()) != {3} or set(query_counts) != set(indexed):
            raise ValueError(f"{split} does not contain exactly three lists per query")
        triplet_rows = [
            json.loads(line)
            for line in (data_dir / triplets_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(triplet_rows) != expected_count * config.lists_per_query:
            raise ValueError(f"{split} must contain exactly three triplets per query")
        triplet_counts: dict[str, int] = {}
        for entry in triplet_rows:
            query_id = str(entry["query_id"])
            positive_id = str(entry["positive_id"])
            negative_id = str(entry["negative_id"])
            if any(value not in indexed for value in (query_id, positive_id, negative_id)):
                raise ValueError(f"{split} triplet supervision crosses partition boundaries")
            query_file = indexed[query_id]["file_name"]
            if indexed[positive_id]["file_name"] == query_file or indexed[negative_id]["file_name"] == query_file:
                raise ValueError("same-file case present in triplet supervision")
            if float(entry["positive_regret"]) > float(entry["negative_regret"]):
                raise ValueError("triplet positive regret exceeds negative regret")
            triplet_counts[query_id] = triplet_counts.get(query_id, 0) + 1
        if set(triplet_counts.values()) != {3} or set(triplet_counts) != set(indexed):
            raise ValueError(f"{split} does not contain exactly three triplets per query")
    if set(split_data["train"]) & set(split_data["validation"]):
        raise ValueError("dataset ids cross train/validation boundaries")
    if {
        str(row["dataset_name"])
        for row in split_data["validation"].values()
    } != set(expected_groups):
        raise ValueError("best-checkpoint validation data is not the fixed heldout groups")
    return {
        "manifest_sha256": _sha256_file(manifest_path),
        "counts": {"train": 900, "validation": 200},
        "validation_groups": expected_groups,
        "evaluation_inputs": [],
        "memory_estimate": estimate_activation_memory(
            config,
            max_channels=max_channels,
            sequence_length=max_length,
        ),
        "passed": True,
    }


def _reshape_listwise_embeddings(
    embeddings: torch.Tensor, batch_size: int, list_size: int
) -> torch.Tensor:
    expected = batch_size * list_size
    if embeddings.shape[0] != expected:
        raise ValueError(f"expected {expected} candidate embeddings, got {embeddings.shape[0]}")
    return embeddings.reshape(batch_size, list_size, embeddings.shape[-1])


def _encode_listwise_batch(
    model: DualGateEncoder | DistributedDataParallel,
    batch: dict[str, object],
    config: MultivariateTrainingConfig,
    device: torch.device,
    timings: PhaseTimings | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    queries = batch["query"]
    nested_candidates = batch["candidates"]
    assert isinstance(queries, list) and isinstance(nested_candidates, list)
    flat_candidates = [candidate for row in nested_candidates for candidate in row]
    query_output = encode_cases(model, queries, config, device, timings)
    candidate_output = encode_cases(
        model, flat_candidates, config, device, timings
    )
    candidate_embeddings = _reshape_listwise_embeddings(
        candidate_output.embedding, len(queries), config.list_size
    )
    regrets = torch.tensor(batch["regrets"], dtype=torch.float32, device=device)
    return query_output.embedding, candidate_embeddings, regrets


def evaluate_multivariate(
    model: DualGateEncoder,
    loader: DataLoader,
    config: MultivariateTrainingConfig,
    device: torch.device,
    timings: PhaseTimings | None = None,
) -> dict[str, float]:
    """Evaluate only on the fixed training-group holdout supervision."""

    model.eval()
    totals = {"total": 0.0, "contrastive": 0.0, "listwise_regret": 0.0}
    top1_regret_sum = 0.0
    rows = 0
    with torch.no_grad():
        for batch in loader:
            query, candidates, regrets = _encode_listwise_batch(
                model, batch, config, device, timings
            )
            losses = multivariate_selection_objective(
                query,
                candidates,
                regrets,
                contrastive_temperature=config.contrastive_temperature,
                listwise_temperature=config.listwise_temperature,
                listwise_true_temperature=config.listwise_true_temperature,
                listwise_weight=config.listwise_lambda,
            )
            size = query.shape[0]
            totals["total"] += float(losses.total) * size
            totals["contrastive"] += float(losses.contrastive) * size
            totals["listwise_regret"] += float(losses.listwise_regret) * size
            selected = torch.einsum("bd,bld->bl", query, candidates).argmax(dim=1)
            top1_regret_sum += float(regrets.gather(1, selected[:, None]).sum())
            rows += size
    model.train()
    if rows == 0:
        raise ValueError("validation loader is empty")
    return {
        "total": totals["total"] / rows,
        "contrastive": totals["contrastive"] / rows,
        "listwise_regret": totals["listwise_regret"] / rows,
        "mean_selected_transfer_regret": top1_regret_sum / rows,
        "rows": float(rows),
    }


def validation_is_better(
    metrics: dict[str, float], best: dict[str, float] | None
) -> bool:
    if best is None:
        return True
    current_key = (metrics["mean_selected_transfer_regret"], metrics["total"])
    best_key = (best["mean_selected_transfer_regret"], best["total"])
    return current_key < best_key


def _rng_state() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, object] | None) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _make_listwise_loaders(
    config: MultivariateTrainingConfig,
) -> tuple[DataLoader, DataLoader]:
    data_dir = Path(config.data_dir)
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
    if not train_dataset or not validation_dataset:
        raise ValueError("multivariate train and validation supervision must be non-empty")
    return (
        DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_listwise,
            drop_last=False,
        ),
        DataLoader(
            validation_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_listwise,
            drop_last=False,
        ),
    )


def _run_memory_preflight(
    model: DualGateEncoder,
    loader: DataLoader,
    config: MultivariateTrainingConfig,
    device: torch.device,
) -> None:
    """Run one real forward/backward before any optimizer step to detect OOM."""

    batch = next(iter(loader))
    try:
        query, candidates, regrets = _encode_listwise_batch(
            model, batch, config, device
        )
        losses = multivariate_selection_objective(
            query,
            candidates,
            regrets,
            contrastive_temperature=config.contrastive_temperature,
            listwise_temperature=config.listwise_temperature,
            listwise_true_temperature=config.listwise_true_temperature,
            listwise_weight=config.listwise_lambda,
        )
        losses.total.backward()
        model.zero_grad(set_to_none=True)
    except torch.cuda.OutOfMemoryError:
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


def train_multivariate(
    config: MultivariateTrainingConfig,
) -> dict[str, object]:
    """Train only the authorized lambda-0.7 M objective with heldout selection."""

    if config.distributed:
        from .distributed_trainer import train_multivariate_distributed

        return train_multivariate_distributed(config)
    audit = validate_multivariate_artifacts(config)
    if config.preflight_only:
        return {"mode": "preflight_only", **audit}
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "encoder_config_M_dualgate_lambda0_v1.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (output_dir / "preflight_report.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    effective = config
    train_loader, validation_loader = _make_listwise_loaders(effective)
    model = create_model(effective).to(device)
    warm_start_report = None
    if effective.warm_start_checkpoint:
        warm_start_report = load_warm_start_checkpoint(
            model, effective.warm_start_checkpoint
        )
        (output_dir / "warm_start_report.json").write_text(
            json.dumps(warm_start_report.to_dict(), indent=2), encoding="utf-8"
        )
    optimizer = torch.optim.AdamW(
        grouped_parameters(
            model,
            llm_lr=effective.llm_lr,
            encoder_lr=effective.encoder_lr,
            weight_decay=effective.weight_decay,
        )
    )
    updates_per_epoch = max(
        1,
        (len(train_loader) + effective.grad_accum_steps - 1)
        // effective.grad_accum_steps,
    )
    scheduler = cosine_schedule(
        optimizer,
        warmup_steps=effective.warmup_steps,
        training_steps=updates_per_epoch * effective.num_epochs,
    )

    resume_metadata: dict[str, object] = {}
    start_epoch = 1
    optimizer_step = 0
    best_validation: dict[str, float] | None = None
    if effective.resume_checkpoint:
        resume_metadata = load_resume_checkpoint(
            model, optimizer, scheduler, effective.resume_checkpoint
        )
        if resume_metadata.get("training_profile") != "M_dualgate_lambda0_v1":
            raise ValueError("resume checkpoint training profile does not match")
        start_epoch = int(resume_metadata["epoch"]) + 1
        optimizer_step = int(resume_metadata["optimizer_step"])
        best_validation = resume_metadata.get("best_validation")
        _restore_rng_state(resume_metadata.get("rng_state"))

    fallback_attempts = [
        (8, 8, 2),
        (4, 4, 4),
        (2, 2, 8),
        (1, 1, 16),
    ]
    if (effective.batch_size, effective.encode_micro_batch, effective.grad_accum_steps) not in fallback_attempts:
        fallback_attempts.insert(
            0,
            (
                effective.batch_size,
                effective.encode_micro_batch,
                effective.grad_accum_steps,
            ),
        )
    preflight_failures: list[dict[str, int]] = []
    for batch_size, micro_batch, accumulation in fallback_attempts:
        candidate_config = replace(
            effective,
            batch_size=batch_size,
            encode_micro_batch=micro_batch,
            grad_accum_steps=accumulation,
        )
        candidate_loader, candidate_validation_loader = _make_listwise_loaders(
            candidate_config
        )
        try:
            _run_memory_preflight(model, candidate_loader, candidate_config, device)
        except torch.cuda.OutOfMemoryError:
            preflight_failures.append(
                {
                    "batch_size": batch_size,
                    "encode_micro_batch": micro_batch,
                    "grad_accum_steps": accumulation,
                }
            )
            gc.collect()
            continue
        effective = candidate_config
        train_loader = candidate_loader
        validation_loader = candidate_validation_loader
        break
    else:
        raise RuntimeError(
            "D-max memory preflight failed for every effective-batch-preserving fallback"
        )

    # Recreate schedule only when a fresh run changes the loader after OOM fallback.
    if not effective.resume_checkpoint and preflight_failures:
        updates_per_epoch = max(
            1,
            (len(train_loader) + effective.grad_accum_steps - 1)
            // effective.grad_accum_steps,
        )
        scheduler = cosine_schedule(
            optimizer,
            warmup_steps=effective.warmup_steps,
            training_steps=updates_per_epoch * effective.num_epochs,
        )
    objective = {
        "formula": "0.3 * contrastive + 0.7 * listwise_regret",
        "contrastive_weight": 0.3,
        "listwise_regret_weight": 0.7,
        "consistency_weight": 0.0,
        "lambda_sweep": False,
    }
    history: list[dict[str, object]] = []
    optimizer.zero_grad(set_to_none=True)
    model.train()
    best_path = output_dir / effective.best_checkpoint_name
    latest_path = output_dir / effective.latest_checkpoint_name
    if effective.resume_checkpoint and best_validation is not None and not best_path.is_file():
        source_best = Path(effective.resume_checkpoint).with_name(
            effective.best_checkpoint_name
        )
        if not source_best.is_file():
            raise FileNotFoundError(
                "resume requires the prior best checkpoint beside the latest checkpoint"
            )
        copied_best = best_path.with_name(f".{best_path.name}.resume-copy")
        shutil.copy2(source_best, copied_best)
        copied_best.replace(best_path)
    last_train: dict[str, float] = {}

    def validate_and_maybe_save(epoch: int) -> dict[str, float]:
        nonlocal best_validation
        validation = evaluate_multivariate(
            model, validation_loader, effective, device
        )
        if validation_is_better(validation, best_validation):
            best_validation = dict(validation)
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                best_path,
                {
                    "training_profile": "M_dualgate_lambda0_v1",
                    "epoch": epoch,
                    "optimizer_step": optimizer_step,
                    "validation": validation,
                    "best_validation": best_validation,
                    "objective": objective,
                    "validation_groups": audit["validation_groups"],
                    "manifest_sha256": audit["manifest_sha256"],
                    "warm_start": (
                        warm_start_report.to_dict()
                        if warm_start_report is not None
                        else None
                    ),
                    "resume_source": effective.resume_checkpoint,
                    "effective_memory_settings": {
                        "batch_size": effective.batch_size,
                        "encode_micro_batch": effective.encode_micro_batch,
                        "grad_accum_steps": effective.grad_accum_steps,
                    },
                    "rng_state": _rng_state(),
                },
            )
        return validation

    for epoch in range(start_epoch, effective.num_epochs + 1):
        progress = tqdm(train_loader, desc=f"M epoch {epoch}/{effective.num_epochs}")
        for batch_index, batch in enumerate(progress, start=1):
            autocast = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if effective.use_bf16 and device.type == "cuda"
                else nullcontext()
            )
            with autocast:
                query, candidates, regrets = _encode_listwise_batch(
                    model, batch, effective, device
                )
                losses = multivariate_selection_objective(
                    query,
                    candidates,
                    regrets,
                    contrastive_temperature=effective.contrastive_temperature,
                    listwise_temperature=effective.listwise_temperature,
                    listwise_true_temperature=effective.listwise_true_temperature,
                    listwise_weight=effective.listwise_lambda,
                )
                backward_loss = losses.total / effective.grad_accum_steps
            backward_loss.backward()
            should_update = (
                batch_index % effective.grad_accum_steps == 0
                or batch_index == len(train_loader)
            )
            if should_update:
                if effective.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), effective.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_step += 1
                if optimizer_step % effective.eval_every_n_steps == 0:
                    validation = validate_and_maybe_save(epoch)
                    history.append(
                        {
                            "epoch": epoch,
                            "optimizer_step": optimizer_step,
                            "validation": validation,
                        }
                    )
            last_train = {
                "total": float(losses.total.detach()),
                "contrastive": float(losses.contrastive.detach()),
                "listwise_regret": float(losses.listwise_regret.detach()),
            }
            progress.set_postfix(last_train)
        validation = validate_and_maybe_save(epoch)
        history.append(
            {
                "epoch": epoch,
                "optimizer_step": optimizer_step,
                "train_last": last_train,
                "validation": validation,
            }
        )
        save_checkpoint(
            model,
            optimizer,
            scheduler,
            latest_path,
            {
                "training_profile": "M_dualgate_lambda0_v1",
                "epoch": epoch,
                "optimizer_step": optimizer_step,
                "train_last": last_train,
                "validation": validation,
                "best_validation": best_validation,
                "objective": objective,
                "validation_groups": audit["validation_groups"],
                "manifest_sha256": audit["manifest_sha256"],
                "warm_start": (
                    warm_start_report.to_dict()
                    if warm_start_report is not None
                    else None
                ),
                "resume_source": effective.resume_checkpoint,
                "effective_memory_settings": {
                    "batch_size": effective.batch_size,
                    "encode_micro_batch": effective.encode_micro_batch,
                    "grad_accum_steps": effective.grad_accum_steps,
                },
                "preflight_oom_failures": preflight_failures,
                "rng_state": _rng_state(),
            },
        )

    result: dict[str, object] = {
        "training_profile": "M_dualgate_lambda0_v1",
        "objective": objective,
        "epochs_completed": max(start_epoch - 1, effective.num_epochs),
        "optimizer_steps": optimizer_step,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "best_validation": best_validation,
        "validation_groups": audit["validation_groups"],
        "evaluation_inputs": [],
        "effective_memory_settings": {
            "batch_size": effective.batch_size,
            "encode_micro_batch": effective.encode_micro_batch,
            "grad_accum_steps": effective.grad_accum_steps,
        },
        "preflight_oom_failures": preflight_failures,
        "history": history,
    }
    (output_dir / "metrics_M_dualgate_lambda0_v1.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
