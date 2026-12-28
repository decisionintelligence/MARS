"""Build a provenance-marked multivariate M SkillHub from training data only."""

from __future__ import annotations

import argparse
import json

from ..runtime.skillhub_builder import (
    build_multivariate_skillhub,
    write_multivariate_skillhub,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--training-data",
        required=True,
        help="M training JSONL only; evaluation inputs are intentionally unsupported",
    )
    parser.add_argument("--output", help="New SkillHub JSON artifact")
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--preferred-depth", type=int, default=5)
    parser.add_argument("--avoided-depth", type=int, default=5)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Build and print provenance/compatibility without writing a file",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    kwargs = {
        "min_support": args.min_support,
        "preferred_depth": args.preferred_depth,
        "avoided_depth": args.avoided_depth,
    }
    if args.validate_only:
        if args.output:
            raise SystemExit("--output cannot be used with --validate-only")
        artifact = build_multivariate_skillhub(args.training_data, **kwargs)
    else:
        if not args.output:
            raise SystemExit("--output is required unless --validate-only is set")
        artifact = write_multivariate_skillhub(args.training_data, args.output, **kwargs)
    summary = {
        "artifact_version": artifact["artifact_version"],
        "provenance": artifact["provenance"],
        "compatibility": artifact["compatibility"],
        "calibration": artifact["calibration"],
        "skill_count": len(artifact["skills"]),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
