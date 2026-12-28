#!/usr/bin/env python3
"""Evaluation script for trained selection embedding models.

Supports concat, cross_attention, and dual-gate fusion as well as LoRA-adapted
text encoders. Automatically reads sibling ``config.json`` next to
``--checkpoint`` when ``--encoder_config`` is not explicitly provided.

Usage:
    python scripts/eval.py \
        --checkpoint /path/to/dual_gate_loss_lambda_0/checkpoint_best.pt \
        --data_dir /path/to/selection_embedding_data
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch

from selection_embed.data.dataset import load_benchmark_datasets, split_datasets
from selection_embed.training.trainer import create_model, TrainingConfig, encode_batch
from selection_embed.training.utils import load_checkpoint
from selection_embed.eval.retrieval import evaluate_retrieval


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate selection embedding model")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to data directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint file")
    parser.add_argument(
        "--encoder_config",
        type=str,
        default=None,
        help="Optional path to encoder config.json (defaults to sibling config.json next to checkpoint if present).",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        choices=["temporal_only", "text_only", "dual", "stat_only"],
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default=None,
        choices=["concat", "cross_attention", "gate"],
    )
    parser.add_argument("--use_lora", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--meta_feature_dim", type=int, default=None)
    parser.add_argument("--text_model", type=str, default=None)
    parser.add_argument("--temporal_dim", type=int, default=None)
    parser.add_argument("--text_dim", type=int, default=None)
    parser.add_argument("--projection_dim", type=int, default=None)
    parser.add_argument("--temporal_d_model", type=int, default=None)
    parser.add_argument("--temporal_d_ff", type=int, default=None)
    parser.add_argument("--temporal_num_layers", type=int, default=None)
    parser.add_argument("--temporal_top_k", type=int, default=None)
    parser.add_argument("--text_pooling", type=str, default=None)
    parser.add_argument("--max_ts_length", type=int, default=None)
    parser.add_argument("--max_text_length", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--output", type=str, default=None, help="Path to save evaluation results JSON")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def build_eval_config(args: argparse.Namespace) -> TrainingConfig:
    """Resolve TrainingConfig from checkpoint config.json + explicit CLI overrides."""
    config_kwargs: dict = {}
    cfg_path = Path(args.encoder_config) if args.encoder_config else Path(args.checkpoint).parent / "config.json"
    if cfg_path.is_file():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        valid = {f.name for f in fields(TrainingConfig)}
        config_kwargs.update({k: v for k, v in raw.items() if k in valid})

    cli_overrides = {
        "model_type": args.model_type,
        "fusion_mode": args.fusion_mode,
        "use_lora": args.use_lora,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "meta_feature_dim": args.meta_feature_dim,
        "text_model": args.text_model,
        "temporal_dim": args.temporal_dim,
        "text_dim": args.text_dim,
        "projection_dim": args.projection_dim,
        "temporal_d_model": args.temporal_d_model,
        "temporal_d_ff": args.temporal_d_ff,
        "temporal_num_layers": args.temporal_num_layers,
        "temporal_top_k": args.temporal_top_k,
        "text_pooling": args.text_pooling,
        "max_ts_length": args.max_ts_length,
        "max_text_length": args.max_text_length,
        "batch_size": args.batch_size,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            config_kwargs[key] = value
    return TrainingConfig(**config_kwargs)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    config = build_eval_config(args)

    print(
        f"Creating {config.model_type} model "
        f"(fusion_mode={config.fusion_mode}, use_lora={config.use_lora}, text_model={config.text_model})..."
    )
    model = create_model(config)
    model = model.to(device)

    print(f"Loading checkpoint from {args.checkpoint}...")
    load_checkpoint(model, args.checkpoint, device=str(device))
    model.eval()

    data_dir = Path(args.data_dir)
    datasets_path = data_dir / "datasets.jsonl"
    print(f"Loading datasets from {datasets_path}...")
    all_datasets = load_benchmark_datasets(datasets_path)
    print(f"Loaded {len(all_datasets)} datasets")

    train_ds, val_ds, test_ds = split_datasets(all_datasets)
    if args.split == "train":
        eval_datasets = train_ds
    elif args.split == "val":
        eval_datasets = val_ds
    elif args.split == "test":
        eval_datasets = test_ds
    else:
        eval_datasets = all_datasets

    print(f"Evaluating on {args.split} split: {len(eval_datasets)} datasets")

    print("Encoding datasets...")
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(eval_datasets), args.batch_size):
            batch = eval_datasets[i : i + args.batch_size]
            emb = encode_batch(model, batch, config, device)
            all_embeddings.append(emb.cpu().numpy())
            if (i // args.batch_size) % 10 == 0:
                print(f"  Encoded {min(i + args.batch_size, len(eval_datasets))}/{len(eval_datasets)}")

    embeddings = np.concatenate(all_embeddings, axis=0)
    print(f"Embeddings shape: {embeddings.shape}")

    print("Running retrieval evaluation...")
    summary = evaluate_retrieval(eval_datasets, embeddings)

    print("\n" + "=" * 60)
    print(f"EVALUATION RESULTS ({args.split} set, {len(eval_datasets)} queries)")
    print("=" * 60)
    print(f"  NDCG@5:   {summary.ndcg_at_5:.4f}")
    print(f"  NDCG@10:  {summary.ndcg_at_10:.4f}")
    print(f"  NDCG@20:  {summary.ndcg_at_20:.4f}")
    print(f"  Recall@1:  {summary.recall_at_1:.4f}")
    print(f"  Recall@5:  {summary.recall_at_5:.4f}")
    print(f"  Recall@20: {summary.recall_at_20:.4f}")
    print(f"  Top-1 avg regret: {summary.top_1_regret_mean:.4f}")
    print(f"  Top-5 avg regret: {summary.top_5_avg_regret_mean:.4f}")
    print(f"  Top-10 avg regret: {summary.top_10_avg_regret_mean:.4f}")
    print(f"  Spearman corr: {summary.spearman_corr_mean:.4f}")

    if args.output:
        results = {
            "model_type": config.model_type,
            "fusion_mode": config.fusion_mode,
            "use_lora": config.use_lora,
            "checkpoint": args.checkpoint,
            "split": args.split,
            "num_queries": summary.num_queries,
            "ndcg_at_5": summary.ndcg_at_5,
            "ndcg_at_10": summary.ndcg_at_10,
            "ndcg_at_20": summary.ndcg_at_20,
            "recall_at_1": summary.recall_at_1,
            "recall_at_5": summary.recall_at_5,
            "recall_at_20": summary.recall_at_20,
            "top_1_regret_mean": summary.top_1_regret_mean,
            "top_5_avg_regret_mean": summary.top_5_avg_regret_mean,
            "top_10_avg_regret_mean": summary.top_10_avg_regret_mean,
            "spearman_corr_mean": summary.spearman_corr_mean,
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
