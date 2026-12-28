"""Run leakage-safe LLM model-selection baseline adaptations."""

from __future__ import annotations

import argparse
import json

from ..baselines.backends import (
    MockChatBackend,
    OpenAICompatibleBackend,
    OpenAICompatibleConfig,
    VLLMBackendConfig,
    VLLMChatBackend,
)
from ..baselines.runner import BaselineRunConfig, run_baselines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--benchmark", required=True, help="Evaluation benchmark JSONL")
    parser.add_argument("--output", required=True, help="Resumable output records JSONL")
    parser.add_argument(
        "--method",
        required=True,
        choices=("llm_ms_meta", "llm_ms_meta_cot", "automl_agent_adapt"),
        help="TSAD baseline adaptation to run",
    )
    parser.add_argument("--backend", choices=("mock", "vllm", "openai"), default="mock")
    parser.add_argument("--model", default="deterministic-mock-v1", help="Model path or API model name")
    parser.add_argument("--max-records", type=int)
    parser.add_argument(
        "--candidate-descriptions",
        help="Optional JSON mapping candidate/model names to neutral mechanism strings",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Generation budget for the top-1 JSON response",
    )
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--api-base-url", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--api-timeout", type=float, default=120.0)
    parser.add_argument("--api-max-retries", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.backend == "mock":
        backend = MockChatBackend()
    elif args.backend == "vllm":
        if args.model == "deterministic-mock-v1":
            raise SystemExit("--model must be a local model path for --backend vllm")
        backend = VLLMChatBackend(
            VLLMBackendConfig(
                model_path=args.model,
                dtype=args.dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_tokens=args.max_tokens,
            )
        )
    else:
        if not args.api_base_url:
            raise SystemExit("--api-base-url is required for --backend openai")
        if args.model == "deterministic-mock-v1":
            raise SystemExit("--model must be an API model name for --backend openai")
        backend = OpenAICompatibleBackend(
            OpenAICompatibleConfig(
                base_url=args.api_base_url,
                model=args.model,
                api_key_env=args.api_key_env,
                timeout_seconds=args.api_timeout,
                max_retries=args.api_max_retries,
                max_tokens=args.max_tokens,
            )
        )
    config = BaselineRunConfig(
        benchmark_path=args.benchmark,
        output_path=args.output,
        method=args.method,
        max_records=args.max_records,
        descriptions_path=args.candidate_descriptions,
    )
    print(json.dumps(run_baselines(config, backend=backend), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
