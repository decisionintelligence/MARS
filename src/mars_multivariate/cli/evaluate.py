"""Run the final Dual-Gate + SkillReranker + fixed ChatTS critic evaluation."""

from __future__ import annotations

import argparse
import json

from ..paths import actor_model_path, chatts_repo, critic_model_path
from ..runtime.config import EvaluationConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Published multivariate defaults: retrieve Top-20, rerank with skill alpha 0.3, "
            "supply Top-5 cases, select Top-5, run at most 3 rounds, stop at confidence "
            "0.7, and use a 2048-token ChatTS critic. Retrieval is not changed between rounds."
        ),
    )
    parser.add_argument("--benchmark", required=True, help="Evaluation JSONL")
    parser.add_argument("--memory-benchmark", required=True, help="Historical memory JSONL")
    parser.add_argument("--encoder-checkpoint", required=True, help="Dual-Gate checkpoint file or directory")
    parser.add_argument("--encoder-config", help="Encoder config JSON; defaults next to checkpoint")
    parser.add_argument("--skillhub", required=True, help="Frozen offline SkillHub JSON")
    parser.add_argument("--output", required=True, help="Output records JSONL")
    parser.add_argument("--actor-model", default=str(actor_model_path()))
    parser.add_argument("--critic-model", default=str(critic_model_path()))
    parser.add_argument("--chatts-repo", default=str(chatts_repo()))
    parser.add_argument("--actor-backend", choices=("vllm", "transformers", "mock"), default="vllm")
    parser.add_argument("--critic-backend", choices=("vllm", "transformers", "mock"), default="vllm")
    parser.add_argument("--actor-device", default="cuda:1")
    parser.add_argument("--critic-device", default="cuda:0")
    parser.add_argument("--encoder-device", default="cuda:0")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--top-m", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--actor-case-count", type=int, default=5)
    parser.add_argument("--skill-alpha", type=float, default=0.3)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--early-stop-confidence", type=float, default=0.7)
    parser.add_argument("--actor-gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--critic-gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--no-leave-one-out", action="store_true", help="Allow the query ID in memory (not recommended)")
    parser.add_argument("--no-curator-prompt", action="store_true", help="Disable injecting matched Curator rule descriptions into the Actor prompt (rerank-only)")
    return parser


def config_from_args(args: argparse.Namespace) -> EvaluationConfig:
    return EvaluationConfig(
        benchmark_path=args.benchmark,
        memory_path=args.memory_benchmark,
        encoder_checkpoint=args.encoder_checkpoint,
        encoder_config_path=args.encoder_config,
        skillhub_path=args.skillhub,
        output_path=args.output,
        actor_model_path=args.actor_model,
        critic_model_path=args.critic_model,
        chatts_repo=args.chatts_repo,
        actor_backend=args.actor_backend,
        critic_backend=args.critic_backend,
        actor_device=args.actor_device,
        critic_device=args.critic_device,
        encoder_device=args.encoder_device,
        dtype=args.dtype,
        top_m=args.top_m,
        top_k=args.top_k,
        actor_case_count=args.actor_case_count,
        skill_alpha=args.skill_alpha,
        max_rounds=args.max_rounds,
        early_stop_confidence=args.early_stop_confidence,
        actor_gpu_memory_utilization=args.actor_gpu_memory_utilization,
        critic_gpu_memory_utilization=args.critic_gpu_memory_utilization,
        embedding_batch_size=args.embedding_batch_size,
        eval_batch_size=args.eval_batch_size,
        max_records=args.max_records,
        leave_one_out=not args.no_leave_one_out,
        inject_curator_rules=not args.no_curator_prompt,
    )


def main(argv: list[str] | None = None) -> None:
    config = config_from_args(build_parser().parse_args(argv))
    from ..runtime.evaluation import run_evaluation

    print(json.dumps(run_evaluation(config), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
