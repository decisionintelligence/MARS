"""Primary command-line interface for Dual-Gate encoder training."""

from __future__ import annotations

import argparse
import json

from ..config import EncoderConfig, TrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the Dual-Gate encoder with selection contrast and channel consistency",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", required=True, help="Directory containing dataset and triplet JSONL files")
    parser.add_argument("--output-dir", required=True, help="Directory for config, results, and checkpoints")
    parser.add_argument("--datasets-file", default="datasets.jsonl")
    parser.add_argument("--triplets-file", default="triplets.jsonl")
    parser.add_argument(
        "--warm-start-checkpoint",
        help=(
            "Legacy checkpoint used only for exact-shape initialization; "
            "multivariate compatibility is never inferred from this source"
        ),
    )
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument(
        "--text-model",
        default="Qwen/Qwen3.5-0.8B-Base",
        help="Hugging Face model name or local Qwen3.5 base-model path",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=20)
    parser.add_argument("--contrastive-temperature", type=float, default=0.07)
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--llm-lr", type=float, default=1e-5)
    parser.add_argument("--encoder-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--encode-micro-batch", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def config_from_args(args: argparse.Namespace) -> TrainingConfig:
    encoder = EncoderConfig(text_model=args.text_model)
    return TrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        datasets_file=args.datasets_file,
        triplets_file=args.triplets_file,
        encoder=encoder,
        warm_start_checkpoint=args.warm_start_checkpoint,
        max_train_samples=args.max_train_samples,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        contrastive_temperature=args.contrastive_temperature,
        consistency_weight=args.consistency_weight,
        llm_lr=args.llm_lr,
        encoder_lr=args.encoder_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        grad_accum_steps=args.grad_accum_steps,
        encode_micro_batch=args.encode_micro_batch,
        use_bf16=args.bf16,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = config_from_args(args)
    from ..training.trainer import train

    print(json.dumps(train(config), indent=2))


if __name__ == "__main__":
    main()
