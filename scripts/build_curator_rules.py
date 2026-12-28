#!/usr/bin/env python3
"""Build offline paper-aligned Curator rules (Equations 4-6) from training data only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_model_selection.curator import build_curator_rule_bank  # noqa: E402
from agentic_model_selection.data import load_benchmark  # noqa: E402
from mars_multivariate.runtime.curator import build_multivariate_curator_rules  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build offline paper-aligned CuratorRuleBank (Eq. 4-6) from training data only.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--benchmark", required=True, help="Training benchmark JSONL (never evaluation data)")
    parser.add_argument("--output", required=True, help="Destination JSON file")
    parser.add_argument("--modality", choices=("univariate", "multivariate"), default="univariate")
    parser.add_argument("--min_support", type=int, default=5)
    parser.add_argument("--regret_threshold", type=float, default=0.30)
    parser.add_argument("--top_k_selection", type=int, default=5)
    parser.add_argument("--min_selection_rate", type=float, default=0.20)
    parser.add_argument("--min_failure_rate", type=float, default=0.20)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.modality == "multivariate":
        bank = build_multivariate_curator_rules(
            args.benchmark,
            min_support=args.min_support,
            regret_threshold=args.regret_threshold,
            top_k_selection=args.top_k_selection,
            min_selection_rate=args.min_selection_rate,
            min_failure_rate=args.min_failure_rate,
        )
    else:
        datasets = load_benchmark(args.benchmark)
        bank = build_curator_rule_bank(
            datasets,
            min_support=args.min_support,
            regret_threshold=args.regret_threshold,
            top_k_selection=args.top_k_selection,
            min_selection_rate=args.min_selection_rate,
            min_failure_rate=args.min_failure_rate,
            provenance={"source_role": "training_only", "source": str(Path(args.benchmark).resolve())},
            compatibility={"production_ready": True, "modality": "univariate"},
        )
    bank.save(args.output)
    print(
        f"Saved CuratorRuleBank ({args.modality}) to {args.output}: "
        f"total_memory={bank.total_memory}, "
        f"R+={len(bank.selection_rules)}, R-={len(bank.failure_rules)}, total={len(bank.rules)}"
    )


if __name__ == "__main__":
    main()
