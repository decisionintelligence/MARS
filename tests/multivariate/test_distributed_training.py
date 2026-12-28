import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

import mars_multivariate.training.distributed_trainer as distributed_trainer_module
from mars_multivariate.cli.train_multivariate import build_parser, config_from_args
from mars_multivariate.config import MultivariateTrainingConfig
from mars_multivariate.training.distributed import (
    COLLECTIVE_TIMEOUT_MINUTES,
    DistributedContext,
    DistributedTrainingError,
    ExactDistributedEpochSampler,
    PhaseTimings,
    average_gradients,
    collective_raise_if_failed,
    distributed_multivariate_objective,
)
from mars_multivariate.training.data import (
    LISTWISE_COST_STRATEGY,
    BenchmarkCase,
    SelectionListwiseDataset,
    _case_shape_workload,
)
from mars_multivariate.training.distributed_trainer import (
    _memory_preflight,
    _restore_resume_metadata,
    _validate_balanced_timeout_sampler,
)
from mars_multivariate.training.losses import multivariate_selection_objective
from mars_multivariate.training.trainer import _rng_state
from mars_multivariate.training.utils import (
    load_resume_checkpoint,
    save_checkpoint,
)


def test_balanced_collective_timeout_allows_measured_d248_compute_only_with_cost_hash():
    assert COLLECTIVE_TIMEOUT_MINUTES == 60
    balanced = ExactDistributedEpochSampler(
        2,
        num_replicas=2,
        rank=0,
        seed=42,
        sample_costs=[10, 11],
        cost_strategy=LISTWISE_COST_STRATEGY,
    )
    _validate_balanced_timeout_sampler(balanced)
    unbalanced = ExactDistributedEpochSampler(2, num_replicas=2, rank=0, seed=42)
    with pytest.raises(ValueError, match="requires the validated cost-balanced sampler"):
        _validate_balanced_timeout_sampler(unbalanced)


def test_exact_sampler_covers_2700_once_without_padding():
    samplers = [
        ExactDistributedEpochSampler(
            2700, num_replicas=8, rank=rank, seed=42
        )
        for rank in range(8)
    ]
    assert {sampler.logical_microbatches for sampler in samplers} == {338}
    observed = []
    for position in range(338):
        for sampler in samplers:
            index = sampler.index_at(position)
            if index is not None:
                observed.append(index)
    assert len(observed) == 2700
    assert len(set(observed)) == 2700
    assert sorted(observed) == list(range(2700))
    partial_positions = [
        position
        for position in range(338)
        if samplers[0].active_count_at(position) == 4
    ]
    assert len(partial_positions) == 1
    partial = partial_positions[0]
    assert sum(
        sampler.index_at(partial) is not None for sampler in samplers
    ) == 4
    assert samplers[0].accumulation_window_count(partial, 2) == 12
    optimizer_steps = [
        (sampler.logical_microbatches + 1) // 2 for sampler in samplers
    ]
    assert optimizer_steps == [169] * 8


def test_sampler_resume_state_preserves_remaining_order_and_epoch():
    original = ExactDistributedEpochSampler(
        2700, num_replicas=8, rank=3, seed=42
    )
    before = [original.index_at(position) for position in range(20)]
    original.set_state(epoch=2, position=20)
    remaining = [
        original.index_at(position)
        for position in range(20, original.logical_microbatches)
    ]
    resumed = ExactDistributedEpochSampler(
        2700, num_replicas=8, rank=3, seed=42
    )
    resumed.set_state(**{
        "epoch": original.state_dict()["epoch"],
        "position": original.state_dict()["position"],
    })
    assert resumed.state_dict()["position"] == 20
    assert [
        resumed.index_at(position)
        for position in range(20, resumed.logical_microbatches)
    ] == remaining
    epoch_zero = ExactDistributedEpochSampler(
        2700, num_replicas=8, rank=3, seed=42
    )
    assert before == [epoch_zero.index_at(position) for position in range(20)]
    assert remaining != [
        epoch_zero.index_at(position)
        for position in range(20, epoch_zero.logical_microbatches)
    ]


def _assignments(samplers):
    return [
        tuple(sampler.index_at(position) for sampler in samplers)
        for position in range(samplers[0].logical_microbatches)
    ]


def test_cost_balancing_is_deterministic_varies_by_epoch_and_bounds_extremes():
    costs = [1] * 16 + [10] * 16 + [1_000] * 16 + [10_000] * 16
    first = [
        ExactDistributedEpochSampler(
            len(costs),
            num_replicas=8,
            rank=rank,
            seed=42,
            sample_costs=costs,
            cost_strategy="synthetic_shape_only_v1",
        )
        for rank in range(8)
    ]
    restart = [
        ExactDistributedEpochSampler(
            len(costs),
            num_replicas=8,
            rank=rank,
            seed=42,
            sample_costs=costs,
            cost_strategy="synthetic_shape_only_v1",
        )
        for rank in range(8)
    ]
    assert _assignments(first) == _assignments(restart)
    epoch_zero = _assignments(first)
    for sampler in first:
        sampler.set_state(epoch=1, position=0)
    assert _assignments(first) != epoch_zero
    diagnostics = first[0].epoch_diagnostics()
    assert diagnostics["max_microbatch_cost_ratio"] == 1.0
    assert max(diagnostics["rank_sample_counts"]) == min(
        diagnostics["rank_sample_counts"]
    )
    assert sorted(index for group in _assignments(first) for index in group if index is not None) == list(
        range(len(costs))
    )


def test_representative_cost_smoke_alternates_extreme_and_low_groups():
    costs = [1] * 16 + [10] * 16 + [1_000] * 16 + [10_000] * 16
    sampler = ExactDistributedEpochSampler(
        len(costs),
        num_replicas=8,
        rank=0,
        seed=42,
        sample_costs=costs,
        cost_strategy="synthetic_shape_only_v1",
        high_cost_first=True,
    )
    first_four = [
        sampler.microbatch_diagnostic(position) for position in range(4)
    ]
    assert first_four[0]["min_cost"] == 10_000
    assert first_four[1]["max_cost"] == 1
    assert first_four[2]["min_cost"] == 10_000
    assert first_four[3]["max_cost"] == 1
    assert sampler.state_dict()["ordering"] == "representative_high_low_cost_smoke"


def test_shape_cost_ignores_labels_performance_and_group_metadata():
    series = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    first = BenchmarkCase(
        "first",
        series,
        {
            "dataset_name": "group-a",
            "candidate_rank": 1,
            "regret": 0.0,
            "performance": 1.0,
        },
    )
    second = BenchmarkCase(
        "second",
        series,
        {
            "dataset_name": "group-z",
            "candidate_rank": 99,
            "regret": 1.0,
            "performance": 0.0,
        },
    )
    assert _case_shape_workload(first) == _case_shape_workload(second) == 6


def test_actual_2700_listwise_cost_balance_is_bounded():
    data_dir = (
        Path(__file__).resolve().parents[2]
        / "resources"
        / "selection_data_M_dualgate_lambda0.7_v1"
    )
    if not data_dir.is_dir():
        pytest.skip("actual multivariate supervision artifacts are unavailable")
    dataset = SelectionListwiseDataset(
        data_dir / "train_datasets.jsonl",
        data_dir / "train_listwise.jsonl",
        seed=42,
    )
    assert len(dataset) == 2700
    sampler = ExactDistributedEpochSampler(
        len(dataset),
        num_replicas=8,
        rank=0,
        seed=42,
        sample_costs=dataset.sample_costs,
        cost_strategy=dataset.cost_strategy,
        cost_hash=dataset.sample_cost_hash,
    )
    diagnostics = sampler.epoch_diagnostics()
    assert diagnostics["max_microbatch_cost_ratio"] < 1.4
    assert sum(diagnostics["rank_sample_counts"]) == 2700
    assert max(diagnostics["rank_sample_counts"]) - min(
        diagnostics["rank_sample_counts"]
    ) == 1
    assert max(diagnostics["rank_cumulative_cost"]) / min(
        diagnostics["rank_cumulative_cost"]
    ) < 1.05
    assert diagnostics["cost_hash"] == dataset.sample_cost_hash


def test_ddp_cli_locks_per_rank_batch_and_bounded_resume_smoke():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--data-dir",
            "data",
            "--output-dir",
            "out",
            "--distributed",
            "--distributed-backend",
            "gloo",
            "--smoke-steps",
            "2",
        ]
    )
    config = config_from_args(args)
    assert config.distributed
    assert config.distributed_backend == "gloo"
    assert (config.batch_size, config.encode_micro_batch, config.grad_accum_steps) == (
        1,
        1,
        2,
    )
    assert config.smoke_steps == 2
    high_args = parser.parse_args(
        [
            "--data-dir",
            "data",
            "--output-dir",
            "out",
            "--distributed",
            "--smoke-high-cost-steps",
            "2",
        ]
    )
    high_config = config_from_args(high_args)
    assert high_config.smoke_high_cost_steps == 2
    assert high_config.smoke_steps is None
    destinations = {action.dest for action in parser._actions}
    assert not {"batch_size", "grad_accum_steps"} & destinations
    assert "listwise_lambda" in destinations
    with pytest.raises(ValueError, match="resume_smoke requires"):
        MultivariateTrainingConfig(
            data_dir="data",
            output_dir="out",
            distributed=True,
            batch_size=1,
            encode_micro_batch=1,
            resume_smoke=True,
        )


def _gloo_gradient_worker(rank, world_size, init_file, result_dir):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    context = DistributedContext(
        enabled=True,
        rank=rank,
        world_size=world_size,
        local_rank=rank,
        backend="gloo",
        device=torch.device("cpu"),
        status_tensor=torch.zeros(1, dtype=torch.int32),
    )
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.3, -0.2], [0.1, 0.4]]))
    ddp = DistributedDataParallel(model, broadcast_buffers=False)
    regrets = torch.tensor([[offset / 10.0 for offset in range(8)]])
    for microstep in range(2):
        query_inputs = torch.tensor(
            [[float(rank + 1) + microstep / 4.0, 0.5]]
        )
        candidate_inputs = torch.stack(
            [
                torch.tensor(
                    [
                        float(rank + 1) + microstep / 4.0 + offset / 10.0,
                        (-1.0) ** offset,
                    ]
                )
                for offset in range(8)
            ]
        )
        with ddp.no_sync():
            query = ddp(query_inputs)
            candidates = ddp(candidate_inputs).reshape(1, 8, 2)
            losses = distributed_multivariate_objective(
                query,
                candidates,
                regrets,
                active=True,
                context=context,
                contrastive_temperature=0.07,
                listwise_temperature=0.07,
                listwise_true_temperature=0.05,
                listwise_weight=0.7,
                sample_weight=0.5,
            )
            losses.total.backward()
    average_gradients(ddp, context)
    distributed_gradient = model.weight.grad.detach().clone()

    if rank == 0:
        reference = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            reference.weight.copy_(torch.tensor([[0.3, -0.2], [0.1, 0.4]]))
        for microstep in range(2):
            all_query_inputs = torch.tensor(
                [
                    [float(owner + 1) + microstep / 4.0, 0.5]
                    for owner in range(world_size)
                ]
            )
            all_candidate_inputs = torch.stack(
                [
                    torch.tensor(
                        [
                            float(owner + 1)
                            + microstep / 4.0
                            + offset / 10.0,
                            (-1.0) ** offset,
                        ]
                    )
                    for owner in range(world_size)
                    for offset in range(8)
                ]
            )
            reference_query = reference(all_query_inputs)
            reference_candidates = reference(all_candidate_inputs).reshape(
                world_size, 8, 2
            )
            reference_regrets = torch.tensor(
                [[offset / 10.0 for offset in range(8)]] * world_size
            )
            reference_loss = multivariate_selection_objective(
                reference_query,
                reference_candidates,
                reference_regrets,
                listwise_weight=0.7,
            )
            (reference_loss.total * 0.5).backward()
        difference = float(
            (distributed_gradient - reference.weight.grad).abs().max()
        )
    else:
        difference = 0.0
    difference_tensor = torch.tensor([difference])
    dist.broadcast(difference_tensor, src=0)

    failure_propagated = False
    try:
        collective_raise_if_failed(
            context,
            RuntimeError("intentional rank failure") if rank == 1 else None,
            phase="integration_test",
        )
    except DistributedTrainingError:
        failure_propagated = True
    Path(result_dir, f"rank-{rank}.json").write_text(
        json.dumps(
            {
                "gradient_max_difference": float(difference_tensor.item()),
                "failure_propagated": failure_propagated,
            }
        ),
        encoding="utf-8",
    )
    dist.barrier()
    dist.destroy_process_group()


def test_spawned_two_rank_gloo_gradient_equivalence_and_failure_propagation(
    tmp_path,
):
    init_file = tmp_path / "gloo-init"
    result_dir = tmp_path / "results"
    result_dir.mkdir()
    mp.spawn(
        _gloo_gradient_worker,
        args=(2, str(init_file), str(result_dir)),
        nprocs=2,
        join=True,
    )
    results = [
        json.loads((result_dir / f"rank-{rank}.json").read_text())
        for rank in range(2)
    ]
    assert max(item["gradient_max_difference"] for item in results) < 1e-5
    assert all(item["failure_propagated"] for item in results)


def test_real_preflight_contract_materializes_first_optimizer_then_restores_model(
    monkeypatch,
):
    model = nn.Linear(2, 1, bias=False)
    initial = model.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    sampler = ExactDistributedEpochSampler(
        1, num_replicas=1, rank=0, seed=42
    )
    context = DistributedContext(
        enabled=False,
        rank=0,
        world_size=1,
        local_rank=0,
        backend=None,
        device=torch.device("cpu"),
    )
    config = MultivariateTrainingConfig(
        data_dir="data",
        output_dir="out",
        distributed=True,
        batch_size=1,
        encode_micro_batch=1,
        grad_accum_steps=2,
    )

    def fake_microstep(ddp_model, *args, **kwargs):
        for parameter in ddp_model.parameters():
            parameter.grad = torch.ones_like(parameter)
        return None

    monkeypatch.setattr(distributed_trainer_module, "_microstep", fake_microstep)
    report = _memory_preflight(
        model,
        model,
        optimizer,
        [object()],
        sampler,
        config,
        context,
    )
    assert report["optimizer_state_materialized"] is True
    assert optimizer.state
    torch.testing.assert_close(model.weight, initial)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_distributed_interruption_resume_restores_optimizer_sampler_and_rank_rng(
    tmp_path,
):
    model = nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    loss = model(torch.tensor([[1.0, 2.0]])).sum()
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    saved_weight = model.weight.detach().clone()
    saved_optimizer_step = next(iter(optimizer.state.values()))["step"].clone()
    sampler = ExactDistributedEpochSampler(
        20, num_replicas=2, rank=1, seed=42
    )
    sampler.set_state(epoch=2, position=4)
    rank_rng = _rng_state()
    checkpoint = tmp_path / "interrupted.pt"
    save_checkpoint(
        model,
        optimizer,
        scheduler,
        checkpoint,
        {
            "training_profile": "M_dualgate_lambda0_v1_ddp",
            "optimizer_step": 9,
            "completed_epochs": 2,
            "best_validation": {
                "mean_selected_transfer_regret": 0.2,
                "total": 1.0,
            },
            "distributed_state": {
                "world_size": 2,
                "backend": "gloo",
                "sampler": sampler.state_dict(),
                "per_rank": [
                    {"rank": 0, "rng_state": rank_rng, "timings": {}},
                    {"rank": 1, "rng_state": rank_rng, "timings": {}},
                ],
                "scaler": None,
            },
        },
        scaler=None,
    )

    resumed_model = nn.Linear(2, 1, bias=False)
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=0.1)
    resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
        resumed_optimizer, lambda _: 1.0
    )
    metadata = load_resume_checkpoint(
        resumed_model,
        resumed_optimizer,
        resumed_scheduler,
        checkpoint,
        scaler=None,
    )
    resumed_sampler = ExactDistributedEpochSampler(
        20, num_replicas=2, rank=1, seed=42
    )
    context = DistributedContext(
        enabled=False,
        rank=1,
        world_size=2,
        local_rank=1,
        backend="gloo",
        device=torch.device("cpu"),
    )
    optimizer_step, best, completed = _restore_resume_metadata(
        metadata, resumed_sampler, context
    )
    torch.testing.assert_close(resumed_model.weight, saved_weight)
    resumed_state = next(iter(resumed_optimizer.state.values()))
    torch.testing.assert_close(resumed_state["step"], saved_optimizer_step)
    assert resumed_scheduler.last_epoch == scheduler.last_epoch
    assert resumed_sampler.state_dict()["epoch"] == 2
    assert resumed_sampler.state_dict()["position"] == 4
    assert optimizer_step == 9
    assert completed == 2
    assert best["mean_selected_transfer_regret"] == 0.2
    assert [
        resumed_sampler.index_at(position)
        for position in range(4, resumed_sampler.logical_microbatches)
    ] == [
        sampler.index_at(position)
        for position in range(4, sampler.logical_microbatches)
    ]
    mismatched_cost_sampler = ExactDistributedEpochSampler(
        20,
        num_replicas=2,
        rank=1,
        seed=42,
        sample_costs=[2] * 20,
        cost_strategy=ExactDistributedEpochSampler.UNIFORM_COST_STRATEGY,
    )
    with pytest.raises(ValueError, match="cost strategy/hash/order differs"):
        _restore_resume_metadata(metadata, mismatched_cost_sampler, context)


def test_phase_timing_reports_required_phases_and_cpu_memory():
    timings = PhaseTimings()
    for phase in (
        "source_resolve",
        "temporal",
        "text",
        "forward",
        "batch",
        "collective_wait",
        "backward",
        "step",
        "validation",
    ):
        timings.add(phase, 0.01)
    report = timings.report(torch.device("cpu"), rank=3)
    assert set(report["seconds"]) == {
        "source_resolve",
        "temporal",
        "text",
        "forward",
        "batch",
        "collective_wait",
        "backward",
        "step",
        "validation",
    }
    assert report["rank"] == 3
    assert report["peak_memory"] == {
        "peak_allocated_bytes": 0,
        "peak_reserved_bytes": 0,
    }
