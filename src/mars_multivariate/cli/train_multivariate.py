"""Train the multivariate Dual-Gate encoder (default pure InfoNCE, listwise_lambda=0.0)."""

from __future__ import annotations

import argparse
import json
import os

from ..config import EncoderConfig, MultivariateTrainingConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data-dir", required=True, help="Grouped supervision artifact directory")
    parser.add_argument("--output-dir", required=True, help="New or resumable checkpoint directory")
    parser.add_argument("--text-model", default="Qwen/Qwen3.5-0.8B-Base")
    parser.add_argument(
        "--listwise-lambda",
        type=float,
        default=0.0,
        help="Weight for listwise regret term (0.0 = pure InfoNCE matching paper Eq. 2)",
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--warm-start-checkpoint",
        help="Legacy checkpoint for exact-shape initialization only",
    )
    initialization.add_argument(
        "--resume-checkpoint",
        help="Exact multivariate latest checkpoint to resume",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate artifacts and report D=248 activation estimates without training",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Use the fixed torchrun DDP profile (rank batch1, accumulation2)",
    )
    parser.add_argument(
        "--distributed-backend",
        choices=("nccl", "gloo"),
        help="Defaults to nccl on CUDA and gloo on CPU",
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        help="Stop and checkpoint after this many optimizer steps in this invocation",
    )
    parser.add_argument(
        "--smoke-high-cost-steps",
        type=int,
        help="Bounded smoke alternating extreme high- and low-shape-cost microbatches",
    )
    parser.add_argument(
        "--resume-smoke",
        action="store_true",
        help="Require resume state and run a bounded continuation smoke",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> MultivariateTrainingConfig:
    return MultivariateTrainingConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        encoder=EncoderConfig(text_model=args.text_model),
        listwise_lambda=args.listwise_lambda,
        warm_start_checkpoint=args.warm_start_checkpoint,
        resume_checkpoint=args.resume_checkpoint,
        preflight_only=args.preflight_only,
        distributed=args.distributed,
        distributed_backend=args.distributed_backend,
        smoke_steps=args.smoke_steps,
        smoke_high_cost_steps=args.smoke_high_cost_steps,
        resume_smoke=args.resume_smoke,
        batch_size=1 if args.distributed else 8,
        encode_micro_batch=1 if args.distributed else 8,
        grad_accum_steps=2,
    )


def main(argv: list[str] | None = None) -> None:
    config = config_from_args(build_parser().parse_args(argv))
    from ..training.trainer import train_multivariate

    result = train_multivariate(config)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
