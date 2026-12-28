"""Rescore model-selection predictions with the full-candidate VUS-PR oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..runtime.reporting import load_jsonl, score_predictions, write_scored_jsonl


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--benchmark", required=True, help="Canonical benchmark JSONL")
    parser.add_argument("--predictions", required=True, help="Prediction records JSONL")
    parser.add_argument("--report", required=True, help="Output aggregate report JSON")
    parser.add_argument("--scored-records", help="Optional output canonical per-sample JSONL")
    parser.add_argument(
        "--invalid-selection",
        choices=("zero", "error"),
        default="zero",
        help="Score invalid/missing selections as zero or reject them",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Reject prediction files that omit benchmark samples",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows, report = score_predictions(
        args.benchmark,
        load_jsonl(args.predictions),
        invalid_selection=args.invalid_selection,
        require_complete=args.require_complete,
    )
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.scored_records:
        write_scored_jsonl(rows, args.scored_records)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
