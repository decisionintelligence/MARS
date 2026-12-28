"""Stream and audit canonical train/evaluation time-series JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..data_contract import audit_train_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--train", required=True, help="Training benchmark JSONL")
    parser.add_argument("--evaluation", required=True, help="Held-out evaluation JSONL")
    parser.add_argument("--output", help="Optional JSON report path")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if either file has contract or candidate integrity errors",
    )
    return parser


def _strict_errors(report: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for split in ("train", "evaluation"):
        audit = report[split]
        for key in (
            "invalid_contract_count",
            "duplicate_candidate_rows",
            "candidate_key_mismatch_rows",
            "nonfinite_candidate_values",
            "duplicate_sample_ids",
        ):
            if audit[key]:
                errors.append(f"{split}.{key}={audit[key]}")
    return errors


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    report = audit_train_evaluation(args.train, args.evaluation)
    if args.strict:
        errors = _strict_errors(report)
        if errors:
            raise SystemExit("strict audit failed: " + ", ".join(errors))
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
