import hashlib
import json

import pytest
import torch
from torch import nn

from mars_multivariate.cli.train_multivariate import build_parser, config_from_args
from mars_multivariate.config import MultivariateTrainingConfig
from mars_multivariate.training.features import format_text_description
from mars_multivariate.training.losses import (
    listwise_regret_loss,
    multivariate_selection_objective,
)
from mars_multivariate.training.trainer import (
    estimate_activation_memory,
    validate_multivariate_artifacts,
    validation_is_better,
)
from mars_multivariate.training.utils import (
    load_resume_checkpoint,
    save_checkpoint,
)


def test_authorized_multivariate_defaults_are_exact_and_cli_does_not_expose_sweep():
    config = MultivariateTrainingConfig(data_dir="data", output_dir="out")
    assert config.loss_type == "multi_task"
    assert config.listwise_lambda == 0.0
    assert (
        config.contrastive_temperature,
        config.listwise_temperature,
        config.listwise_true_temperature,
    ) == (0.07, 0.07, 0.05)
    assert (config.list_size, config.lists_per_query) == (8, 3)
    assert (config.batch_size, config.num_epochs) == (8, 5)
    assert (config.llm_lr, config.encoder_lr, config.weight_decay) == (
        3e-4,
        1e-4,
        0.01,
    )
    assert (config.warmup_steps, config.grad_clip, config.seed) == (100, 1.0, 42)
    assert config.use_bf16
    assert (config.grad_accum_steps, config.encode_micro_batch) == (2, 8)
    assert config.eval_every_n_steps == 200
    parser = build_parser()
    destinations = {action.dest for action in parser._actions}
    assert "listwise_lambda" in destinations
    assert "consistency_weight" not in destinations
    assert not any("evaluation" in destination or "benchmark" in destination for destination in destinations)
    args = parser.parse_args(["--data-dir", "data", "--output-dir", "out"])
    assert config_from_args(args) == config


def test_multivariate_text_description_does_not_treat_nan_metadata_as_true():
    description = format_text_description(
        {
            "dataset_name": "M",
            "if_univariate": False,
            "trend": float("nan"),
            "seasonal": float("nan"),
            "stationary": float("nan"),
            "declared_channels": 248,
            "active_channels": 248,
            "missing_channels": 0,
        }
    )
    assert "trend" not in description
    assert "seasonal" not in description
    assert "stationary" not in description
    assert "multivariate" in description
    assert "declared=248" in description


def test_multivariate_objective_is_exact_point3_point7_and_has_gradients():
    query = torch.randn(3, 5, requires_grad=True)
    candidates = torch.randn(3, 8, 5, requires_grad=True)
    regrets = torch.tensor(
        [[0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]] * 3,
        dtype=torch.float32,
    )
    losses = multivariate_selection_objective(query, candidates, regrets)
    torch.testing.assert_close(losses.total, losses.contrastive)
    assert not hasattr(losses, "consistency")
    losses.total.backward()
    assert query.grad is not None and torch.isfinite(query.grad).all()
    assert candidates.grad is not None and torch.isfinite(candidates.grad).all()
    custom = multivariate_selection_objective(
        query.detach(), candidates.detach(), regrets, listwise_weight=0.7
    )
    torch.testing.assert_close(
        custom.total,
        0.3 * custom.contrastive + 0.7 * custom.listwise_regret,
    )
    with pytest.raises(ValueError, match="listwise_weight"):
        multivariate_selection_objective(
            query.detach(), candidates.detach(), regrets, listwise_weight=1.5
        )


def test_listwise_regret_loss_rewards_low_regret_similarity_ordering():
    query = torch.tensor([[1.0, 0.0]])
    candidates_aligned = torch.tensor(
        [[[1.0, 0.0], [0.5, 0.5], [-1.0, 0.0]]]
    )
    candidates_reversed = candidates_aligned.flip(1)
    regrets = torch.tensor([[0.0, 0.5, 1.0]])
    aligned = listwise_regret_loss(query, candidates_aligned, regrets)
    reversed_loss = listwise_regret_loss(query, candidates_reversed, regrets)
    assert aligned < reversed_loss


def test_validation_selection_prefers_regret_then_loss_only():
    best = {"mean_selected_transfer_regret": 0.2, "total": 1.0}
    assert validation_is_better(
        {"mean_selected_transfer_regret": 0.1, "total": 99.0}, best
    )
    assert validation_is_better(
        {"mean_selected_transfer_regret": 0.2, "total": 0.9}, best
    )
    assert not validation_is_better(
        {"mean_selected_transfer_regret": 0.3, "total": 0.1}, best
    )


def test_d248_preflight_reports_estimate_and_effective_batch_fallback():
    config = MultivariateTrainingConfig(data_dir="data", output_dir="out")
    report = estimate_activation_memory(
        config, max_channels=248, sequence_length=256
    )
    assert report["max_declared_channels"] == 248
    assert report["authorized_initial"] == {
        "batch_size": 8,
        "encode_micro_batch": 8,
        "grad_accum_steps": 2,
    }
    assert report["conservative_temporal_saved_activation_gib"] > 0
    assert all(
        item["batch_size"] * item["grad_accum_steps"] == 16
        for item in report["oom_fallback_order"]
    )


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_preflight_accepts_only_exact_fixed_900_200_partition_artifacts(tmp_path):
    validation_groups = ["CalIt2", "Exathlon", "PSM", "TODS"]
    train_rows = [
        {
            "dataset_id": f"train-{index}",
            "dataset_name": "TrainOnly",
            "file_name": f"train-{index}.csv",
            "series": {
                "declared_channel_count": 248 if index == 0 else 2,
                "sequence_length": 256,
            },
        }
        for index in range(900)
    ]
    validation_rows = [
        {
            "dataset_id": f"validation-{index}",
            "dataset_name": validation_groups[index % 4],
            "file_name": f"validation-{index}.csv",
            "series": {"declared_channel_count": 72, "sequence_length": 256},
        }
        for index in range(200)
    ]

    def supervision(rows, split):
        listwise = []
        triplets = []
        for index, row in enumerate(rows):
            candidates = [
                rows[(index + offset) % len(rows)]["dataset_id"]
                for offset in range(1, 9)
            ]
            regrets = [offset / 10 for offset in range(8)]
            for list_index in range(3):
                listwise.append(
                    {
                        "split": split,
                        "query_id": row["dataset_id"],
                        "candidate_ids": candidates,
                        "regrets": regrets,
                        "list_index": list_index,
                    }
                )
                triplets.append(
                    {
                        "split": split,
                        "query_id": row["dataset_id"],
                        "positive_id": candidates[0],
                        "negative_id": candidates[-1],
                        "positive_regret": regrets[0],
                        "negative_regret": regrets[-1],
                        "list_index": list_index,
                    }
                )
        return listwise, triplets

    train_lists, train_triplets = supervision(train_rows, "train")
    validation_lists, validation_triplets = supervision(
        validation_rows, "validation"
    )
    files = {
        "train_datasets.jsonl": train_rows,
        "validation_datasets.jsonl": validation_rows,
        "train_listwise.jsonl": train_lists,
        "validation_listwise.jsonl": validation_lists,
        "train_triplets.jsonl": train_triplets,
        "validation_triplets.jsonl": validation_triplets,
    }
    for name, rows in files.items():
        _write_jsonl(tmp_path / name, rows)
    manifest = {
        "source": {"evaluation_inputs": []},
        "validation_groups": validation_groups,
        "counts": {"train": 900, "validation": 200},
        "supervision": {
            "top_k": 5,
            "list_size": 8,
            "lists_per_query": 3,
            "hard_negative_ratio": 0.6,
            "transfer_metric": "vus_pr",
            "partition_local_mining": True,
            "same_file_excluded": True,
            "overlapping_segments_excluded": True,
            "contains_raw_time_series": False,
        },
        "artifact_files": {
            name: {"sha256": _sha256(tmp_path / name), "rows": len(rows)}
            for name, rows in files.items()
        },
    }
    (tmp_path / "split_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    config = MultivariateTrainingConfig(
        data_dir=str(tmp_path), output_dir=str(tmp_path / "output")
    )
    report = validate_multivariate_artifacts(config)
    assert report["counts"] == {"train": 900, "validation": 200}
    assert report["validation_groups"] == validation_groups
    assert report["evaluation_inputs"] == []
    assert report["memory_estimate"]["max_declared_channels"] == 248


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))


def test_resume_restores_exact_trainable_state_and_metadata(tmp_path):
    model = _TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    checkpoint = tmp_path / "latest.pt"
    metadata = {
        "training_profile": "M_dualgate_lambda0_v1",
        "epoch": 2,
        "optimizer_step": 7,
        "best_validation": {
            "mean_selected_transfer_regret": 0.1,
            "total": 0.5,
        },
        "objective": {
            "formula": "0.3 * contrastive + 0.7 * listwise_regret",
            "consistency_weight": 0.0,
            "lambda_sweep": False,
        },
    }
    save_checkpoint(model, optimizer, scheduler, checkpoint, metadata)
    with torch.no_grad():
        model.weight.fill_(9.0)
    restored = load_resume_checkpoint(model, optimizer, scheduler, checkpoint)
    torch.testing.assert_close(model.weight, torch.tensor([1.0]))
    assert restored["epoch"] == 2
    assert restored["optimizer_step"] == 7
    assert restored["best_validation"]["mean_selected_transfer_regret"] == 0.1
    assert restored["objective"]["consistency_weight"] == 0.0
    assert restored["objective"]["lambda_sweep"] is False


def test_multivariate_config_rejects_objective_drift():
    cfg_contrastive = MultivariateTrainingConfig(
        data_dir="data", output_dir="out", listwise_lambda=0.0
    )
    assert cfg_contrastive.listwise_lambda == 0.0
    with pytest.raises(ValueError, match="listwise_lambda"):
        MultivariateTrainingConfig(
            data_dir="data", output_dir="out", listwise_lambda=1.5
        )
    with pytest.raises(ValueError, match="temperatures must be positive"):
        MultivariateTrainingConfig(
            data_dir="data", output_dir="out", listwise_true_temperature=0.0
        )
