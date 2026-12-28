"""Deterministic exact-coverage helpers for multivariate torchrun training."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from datetime import timedelta
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.distributed as dist

from .losses import MultiTaskLossBreakdown, multivariate_selection_objective


COLLECTIVE_TIMEOUT_MINUTES = 60


class DistributedTrainingError(RuntimeError):
    """A failure observed collectively by every live rank."""


@dataclass
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int
    backend: str | None
    device: torch.device
    status_tensor: torch.Tensor | None = None

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @classmethod
    def initialize(
        cls,
        *,
        enabled: bool,
        backend: str | None = None,
    ) -> "DistributedContext":
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if enabled:
            if world_size <= 1:
                raise ValueError("--distributed requires torchrun with WORLD_SIZE > 1")
            if not dist.is_available():
                raise RuntimeError("torch.distributed is unavailable")
            if torch.cuda.is_available():
                device = torch.device("cuda", local_rank)
                torch.cuda.set_device(device)
                selected_backend = backend or "nccl"
            else:
                device = torch.device("cpu")
                selected_backend = backend or "gloo"
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=selected_backend,
                    init_method="env://",
                    timeout=timedelta(minutes=COLLECTIVE_TIMEOUT_MINUTES),
                )
            status = torch.zeros(1, dtype=torch.int32, device=device)
            return cls(
                True,
                rank,
                world_size,
                local_rank,
                selected_backend,
                device,
                status,
            )
        if world_size > 1:
            raise ValueError("torchrun detected but --distributed was not supplied")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return cls(False, 0, 1, 0, None, device, None)

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()

    def close(self) -> None:
        if self.enabled and dist.is_initialized():
            dist.destroy_process_group()


class ExactDistributedEpochSampler:
    """Exact-coverage, deterministic, input-shape-cost-balanced rank schedule.

    Samples are sorted only by observable query-plus-candidate tensor workload,
    bucketed into similar-cost global microbatches, and then microbatch order and
    rank assignment are deterministically shuffled per epoch. For 2,700 samples
    at world size 8 this remains exactly 338 optimizer-facing microbatches:
    337 full groups and one four-sample partial group, with no padding, duplicate,
    or omitted dataset index.
    """

    UNIFORM_COST_STRATEGY = "uniform_cost_legacy_v1"

    def __init__(
        self,
        dataset_size: int,
        *,
        num_replicas: int,
        rank: int,
        seed: int,
        sample_costs: list[int] | tuple[int, ...] | None = None,
        cost_strategy: str | None = None,
        cost_hash: str | None = None,
        high_cost_first: bool = False,
    ) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        if num_replicas <= 0 or not 0 <= rank < num_replicas:
            raise ValueError("invalid distributed sampler rank/world size")
        if sample_costs is None:
            sample_costs = [1] * dataset_size
            cost_strategy = cost_strategy or self.UNIFORM_COST_STRATEGY
        if len(sample_costs) != dataset_size:
            raise ValueError("sample_costs length must equal dataset_size")
        if any(isinstance(cost, bool) or int(cost) <= 0 for cost in sample_costs):
            raise ValueError("sample costs must be positive integers")
        self.dataset_size = int(dataset_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.seed = int(seed)
        self.sample_costs = tuple(int(cost) for cost in sample_costs)
        self.cost_strategy = cost_strategy or self.UNIFORM_COST_STRATEGY
        computed_hash = hashlib.sha256(
            json.dumps(
                {
                    "strategy": self.cost_strategy,
                    "costs_by_dataset_index": self.sample_costs,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if cost_hash is not None and cost_hash != computed_hash:
            raise ValueError("provided sampler cost hash does not match costs")
        self.cost_hash = computed_hash
        self.high_cost_first = bool(high_cost_first)
        self.epoch = 0
        self.position = 0
        self._schedule: list[tuple[int | None, ...]] | None = None

    @property
    def logical_microbatches(self) -> int:
        return math.ceil(self.dataset_size / self.num_replicas)

    def set_state(self, *, epoch: int, position: int) -> None:
        if epoch < 0 or not 0 <= position <= self.logical_microbatches:
            raise ValueError("invalid sampler epoch/position")
        self.epoch = int(epoch)
        self.position = int(position)
        self._schedule = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "position": self.position,
            "dataset_size": self.dataset_size,
            "num_replicas": self.num_replicas,
            "seed": self.seed,
            "cost_strategy": self.cost_strategy,
            "cost_hash": self.cost_hash,
            "ordering": (
                "representative_high_low_cost_smoke"
                if self.high_cost_first
                else "deterministic_epoch_shuffle"
            ),
        }

    def _groups_by_cost(self) -> list[list[int]]:
        ordered = sorted(
            range(self.dataset_size),
            key=lambda index: (self.sample_costs[index], index),
        )
        return [
            ordered[start : start + self.num_replicas]
            for start in range(0, len(ordered), self.num_replicas)
        ]

    def _build_schedule(self) -> list[tuple[int | None, ...]]:
        groups = self._groups_by_cost()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed + self.epoch)
        if self.high_cost_first:
            by_cost = sorted(
                range(len(groups)),
                key=lambda index: (
                    max(self.sample_costs[item] for item in groups[index]),
                    index,
                ),
            )
            group_order = []
            low, high = 0, len(by_cost) - 1
            while low <= high:
                group_order.append(by_cost[high])
                high -= 1
                if low <= high:
                    group_order.append(by_cost[low])
                    low += 1
        else:
            group_order = torch.randperm(
                len(groups), generator=generator
            ).tolist()
        schedule: list[tuple[int | None, ...]] = []
        for group_index in group_order:
            group = groups[group_index]
            rank_order = torch.randperm(
                self.num_replicas, generator=generator
            ).tolist()
            slots: list[int | None] = [None] * self.num_replicas
            for item_index, dataset_index in enumerate(group):
                slots[rank_order[item_index]] = dataset_index
            schedule.append(tuple(slots))
        return schedule

    def _slots(self) -> list[tuple[int | None, ...]]:
        if self._schedule is None:
            self._schedule = self._build_schedule()
        return self._schedule

    def index_at(self, position: int) -> int | None:
        if not 0 <= position < self.logical_microbatches:
            raise IndexError(position)
        return self._slots()[position][self.rank]

    def active_count_at(self, position: int) -> int:
        if not 0 <= position < self.logical_microbatches:
            raise IndexError(position)
        return sum(index is not None for index in self._slots()[position])

    def accumulation_window_count(self, position: int, accumulation: int) -> int:
        start = position - (position % accumulation)
        stop = min(start + accumulation, self.logical_microbatches)
        return sum(self.active_count_at(item) for item in range(start, stop))

    def microbatch_diagnostic(self, position: int) -> dict[str, Any]:
        slots = self._slots()[position]
        costs = [self.sample_costs[index] for index in slots if index is not None]
        minimum = min(costs)
        maximum = max(costs)
        return {
            "position": position,
            "active_count": len(costs),
            "min_cost": minimum,
            "max_cost": maximum,
            "max_min_ratio": maximum / minimum,
            "rank_costs": [
                self.sample_costs[index] if index is not None else None
                for index in slots
            ],
        }

    def epoch_diagnostics(self) -> dict[str, Any]:
        microbatches = [
            self.microbatch_diagnostic(position)
            for position in range(self.logical_microbatches)
        ]
        rank_cumulative_cost = [0] * self.num_replicas
        rank_sample_counts = [0] * self.num_replicas
        for slots in self._slots():
            for rank, index in enumerate(slots):
                if index is not None:
                    rank_cumulative_cost[rank] += self.sample_costs[index]
                    rank_sample_counts[rank] += 1
        return {
            "epoch": self.epoch,
            "strategy": self.cost_strategy,
            "cost_hash": self.cost_hash,
            "ordering": self.state_dict()["ordering"],
            "microbatches": microbatches,
            "max_microbatch_cost_ratio": max(
                item["max_min_ratio"] for item in microbatches
            ),
            "rank_cumulative_cost": rank_cumulative_cost,
            "rank_sample_counts": rank_sample_counts,
        }

    def remaining(
        self, accumulation: int = 2
    ) -> Iterator[tuple[int, int | None, int, int]]:
        for position in range(self.position, self.logical_microbatches):
            yield (
                position,
                self.index_at(position),
                self.active_count_at(position),
                self.accumulation_window_count(position, accumulation),
            )

    def advance(self, next_position: int) -> None:
        if not self.position < next_position <= self.logical_microbatches:
            raise ValueError("sampler position must advance monotonically")
        self.position = next_position

    def next_epoch(self) -> None:
        if self.position != self.logical_microbatches:
            raise ValueError("cannot advance an incomplete sampler epoch")
        self.epoch += 1
        self.position = 0
        self._schedule = None


@dataclass
class PhaseTimings:
    """Per-rank wall-clock totals and counts for auditable phase timing."""

    seconds: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @contextmanager
    def measure(self, phase: str, device: torch.device) -> Iterator[None]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        try:
            yield
        finally:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            self.seconds[phase] = self.seconds.get(phase, 0.0) + (
                time.perf_counter() - started
            )
            self.counts[phase] = self.counts.get(phase, 0) + 1

    def add(self, phase: str, elapsed: float) -> None:
        self.seconds[phase] = self.seconds.get(phase, 0.0) + float(elapsed)
        self.counts[phase] = self.counts.get(phase, 0) + 1

    def report(self, device: torch.device, rank: int) -> dict[str, Any]:
        memory = {
            "peak_allocated_bytes": 0,
            "peak_reserved_bytes": 0,
        }
        if device.type == "cuda":
            memory = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }
        return {
            "rank": rank,
            "seconds": dict(sorted(self.seconds.items())),
            "counts": dict(sorted(self.counts.items())),
            "peak_memory": memory,
        }


def collective_raise_if_failed(
    context: DistributedContext,
    error: BaseException | None,
    *,
    phase: str,
) -> None:
    """Propagate a caught local failure before the next expensive collective."""

    if not context.enabled:
        if error is not None:
            raise error
        return
    assert context.status_tensor is not None
    context.status_tensor.fill_(1 if error is not None else 0)
    dist.all_reduce(context.status_tensor, op=dist.ReduceOp.MAX)
    if int(context.status_tensor.item()) == 0:
        return
    local = None if error is None else f"{type(error).__name__}: {error}"
    messages: list[str | None] = [None for _ in range(context.world_size)]
    dist.all_gather_object(messages, local)
    details = "; ".join(
        f"rank {rank}: {message}"
        for rank, message in enumerate(messages)
        if message is not None
    )
    raise DistributedTrainingError(f"collective failure during {phase}: {details}")


def _all_gather_with_local_gradient(
    tensor: torch.Tensor,
    context: DistributedContext,
    *,
    active: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    gathered = [torch.zeros_like(tensor) for _ in range(context.world_size)]
    dist.all_gather(gathered, tensor.detach())
    if active:
        gathered[context.rank] = tensor
    flags = torch.tensor([1 if active else 0], dtype=torch.int64, device=tensor.device)
    gathered_flags = [torch.zeros_like(flags) for _ in range(context.world_size)]
    dist.all_gather(gathered_flags, flags)
    return torch.cat(gathered, dim=0), torch.cat(gathered_flags, dim=0).bool()


def distributed_multivariate_objective(
    local_query: torch.Tensor,
    local_candidates: torch.Tensor,
    local_regrets: torch.Tensor,
    *,
    active: bool,
    context: DistributedContext,
    contrastive_temperature: float,
    listwise_temperature: float,
    listwise_true_temperature: float,
    listwise_weight: float,
    sample_weight: float,
    inactive_anchor: torch.Tensor | None = None,
) -> MultiTaskLossBreakdown:
    """Compute the global microbatch objective with exact DDP normalization.

    Remote embeddings are gathered detached and each rank retains autograd only
    for its local slot. Multiplying by world size compensates DDP/manual gradient
    averaging, yielding the same parameter gradient as one process evaluating
    the global microbatch. ``sample_weight`` handles the final 8+4 accumulation
    window without padding.
    """

    if not context.enabled:
        losses = multivariate_selection_objective(
            local_query,
            local_candidates,
            local_regrets,
            contrastive_temperature=contrastive_temperature,
            listwise_temperature=listwise_temperature,
            listwise_true_temperature=listwise_true_temperature,
            listwise_weight=listwise_weight,
        )
        losses.total = losses.total * sample_weight
        return losses
    query, active_flags = _all_gather_with_local_gradient(
        local_query, context, active=active
    )
    candidates, candidate_flags = _all_gather_with_local_gradient(
        local_candidates, context, active=active
    )
    regrets, regret_flags = _all_gather_with_local_gradient(
        local_regrets, context, active=active
    )
    if not torch.equal(active_flags, candidate_flags) or not torch.equal(
        active_flags, regret_flags
    ):
        raise RuntimeError("distributed active masks disagree")
    query = query[active_flags]
    candidates = candidates[active_flags]
    regrets = regrets[active_flags]
    losses = multivariate_selection_objective(
        query,
        candidates,
        regrets,
        contrastive_temperature=contrastive_temperature,
        listwise_temperature=listwise_temperature,
        listwise_true_temperature=listwise_true_temperature,
        listwise_weight=listwise_weight,
    )
    total = losses.total * context.world_size * sample_weight
    if not active:
        if inactive_anchor is None:
            raise ValueError("inactive distributed rank requires a gradient anchor")
        total = total + inactive_anchor
    losses.total = total
    return losses


def average_gradients(model: torch.nn.Module, context: DistributedContext) -> None:
    """Bucketed all-reduce after failure-safe no_sync accumulation."""

    if not context.enabled:
        return
    buckets: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            parameter.grad = torch.zeros_like(parameter)
        buckets.setdefault(
            (parameter.grad.device, parameter.grad.dtype), []
        ).append(parameter.grad)
    max_bucket_bytes = 25 * 1024 * 1024
    for gradients in buckets.values():
        bucket: list[torch.Tensor] = []
        bucket_bytes = 0
        for gradient in gradients:
            gradient_bytes = gradient.numel() * gradient.element_size()
            if bucket and bucket_bytes + gradient_bytes > max_bucket_bytes:
                dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
                for item in bucket:
                    item.div_(context.world_size)
                bucket = []
                bucket_bytes = 0
            bucket.append(gradient)
            bucket_bytes += gradient_bytes
        if bucket:
            dist.all_reduce_coalesced(bucket, op=dist.ReduceOp.SUM)
            for item in bucket:
                item.div_(context.world_size)


def gather_rank_objects(
    context: DistributedContext, value: Any
) -> list[Any] | None:
    if not context.enabled:
        return [value]
    output = [None for _ in range(context.world_size)] if context.is_main else None
    dist.gather_object(value, output, dst=0)
    return output
