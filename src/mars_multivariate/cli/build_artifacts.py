"""Build fixed-group, leakage-safe multivariate supervision artifacts."""

from __future__ import annotations

import argparse
import json

from ..training.artifacts import build_grouped_artifacts, plan_grouped_artifacts


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--training-data",
        required=True,
        help="Training JSONL only; held-out evaluation data is intentionally unsupported",
    )
    parser.add_argument(
        "--output-dir",
        help="New directory for canonical references, supervision, and hash manifest",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Print the split manifest without writing any artifacts",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.validate_only:
        if args.output_dir:
            raise SystemExit("--output-dir cannot be used with --validate-only")
        manifest = plan_grouped_artifacts(args.training_data).manifest
    else:
        if not args.output_dir:
            raise SystemExit("--output-dir is required unless --validate-only is set")
        manifest = build_grouped_artifacts(args.training_data, args.output_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
