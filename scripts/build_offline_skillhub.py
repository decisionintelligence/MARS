#!/usr/bin/env python3
"""Build offline pre-trained EvolvingSkillHub from training data.

Mines skills from the TRAINING benchmark (lm_training_data.jsonl) using oracle
rankings and saves the resulting skillhub to JSON for later frozen evaluation.
The SkillHub must NEVER be built from or updated with evaluation data to avoid
data leakage.

Two variants are produced:
  - original: full-signature only, no base-rate calibration
  - calibrated: v2 behavior (subsignature mining + confidence levels + base-rate calibration)

Usage:
    python scripts/build_offline_skillhub.py \
        --benchmark /path/to/lm_training_data.jsonl \
        --output_dir outputs/offline_skillhub
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

# Make the src package importable when run from a source checkout
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agentic_model_selection.data import load_benchmark  # noqa: E402
from agentic_model_selection.evolving_skillhub import EvolvingSkillHub  # noqa: E402
from agentic_model_selection.paths import data_dir  # noqa: E402


def build_skillhub_from_datasets(
    datasets,
    *,
    enable_subsignature: bool = True,
    enable_calibration: bool = True,
    min_support: int = 5,
    min_support_2feat: int = 20,
    min_support_3feat: int = 10,
    enable_failure_patterns: bool = True,
    enable_sensitive_features: bool = True,
    max_skills_for_actor: int = 8,
) -> EvolvingSkillHub:
    """Build an EvolvingSkillHub by feeding oracle rankings from datasets."""
    hub = EvolvingSkillHub(
        min_support=min_support,
        enable_failure_patterns=enable_failure_patterns,
        enable_sensitive_features=enable_sensitive_features,
        enable_cross_domain=False,
        enable_subsignature_mining=enable_subsignature,
        min_support_2feat=min_support_2feat,
        min_support_3feat=min_support_3feat,
        enable_base_rate_calibration=enable_calibration,
        max_skills_for_actor=max_skills_for_actor,
    )

    n_added = 0
    for ds in datasets:
        ranked = ds.ranked_candidates()
        if not ranked:
            continue
        oracle_top1 = ranked[0].candidate_id
        oracle_vus_pr = float(ranked[0].metrics.get("vus_pr", 0.0))

        all_regrets = {}
        for cand in ranked[:20]:
            vus = float(cand.metrics.get("vus_pr", 0.0))
            all_regrets[cand.candidate_id] = oracle_vus_pr - vus

        hub.add_oracle_experience(
            ds,
            oracle_top1=oracle_top1,
            oracle_vus_pr=oracle_vus_pr,
            all_candidate_regrets=all_regrets,
            failure_regret_threshold=0.3,
        )
        n_added += 1

    hub._remine_skills()

    print(f"  Added {n_added} oracle experiences")
    print(f"  Total skills: {len(hub.skills)}")
    return hub


def summarize_skillhub(hub: EvolvingSkillHub, label: str) -> None:
    """Print a summary of skillhub contents."""
    print(f"\n--- {label} ---")
    print(f"Total skills: {len(hub.skills)}")
    print(f"Total experiences: {len(hub.experiences)}")

    type_counts = Counter(s.skill_type for s in hub.skills)
    print(f"Skill types: {dict(type_counts)}")

    if hub.skills:
        level_counts = Counter(s.confidence_level for s in hub.skills)
        print(f"Confidence levels: {dict(level_counts)}")

    sel_skills = [s for s in hub.skills if s.skill_type == "selection_pattern"]
    if sel_skills:
        print("\nTop selection skills (by calibrated_strength * support):")
        sel_sorted = sorted(
            sel_skills,
            key=lambda s: getattr(s, "calibrated_strength", s.confidence) * s.support_count,
            reverse=True,
        )
        for s in sel_sorted[:10]:
            top = s.preferred_models[0] if s.preferred_models else None
            model = top["model"] if top else "?"
            top1_rate = top.get("support_rate", 0) if top else 0
            vus = top.get("mean_vus_pr", 0) if top else 0
            cal = getattr(s, "calibrated_strength", s.confidence)
            lvl = getattr(s, "confidence_level", "?")
            gran = getattr(s, "signature_granularity", len(s.signature))
            print(
                f"  [{lvl:6s}] {model:20s} "
                f"top1={top1_rate:.1%} vus={vus:.3f} "
                f"cal={cal:.3f} sup={s.support_count:3d} "
                f"gran={gran}f sig={','.join(sorted(s.signature.keys()))}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build offline pre-trained EvolvingSkillHub from training data."
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=str(data_dir() / "lm_training_data.jsonl"),
        help="Path to the TRAINING benchmark JSONL file (must be training data, NOT evaluation data).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/offline_skillhub",
        help="Directory to save skillhub JSON files.",
    )
    parser.add_argument(
        "--min_support",
        type=int,
        default=5,
        help="Minimum support for full-signature skills.",
    )
    parser.add_argument(
        "--min_support_2feat",
        type=int,
        default=20,
        help="Minimum support for 2-feature sub-combination skills.",
    )
    parser.add_argument(
        "--min_support_3feat",
        type=int,
        default=10,
        help="Minimum support for 3-feature sub-combination skills.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Building Offline EvolvingSkillHub (from training data only)")
    print("=" * 60)
    print(f"Benchmark: {args.benchmark}")
    print(f"Output dir: {output_dir}")
    print()

    datasets = load_benchmark(args.benchmark)
    print(f"Loaded {len(datasets)} datasets\n")

    print("Building ORIGINAL skillhub (full-signature only, no calibration)...")
    original_hub = build_skillhub_from_datasets(
        datasets,
        enable_subsignature=False,
        enable_calibration=False,
        min_support=args.min_support,
        enable_failure_patterns=True,
        enable_sensitive_features=True,
    )
    summarize_skillhub(original_hub, "ORIGINAL SkillHub")
    original_path = output_dir / "skillhub_original.json"
    original_hub.save(original_path)
    print(f"\nSaved to {original_path}")

    print("\nBuilding CALIBRATED skillhub (subsignature + calibration + levels)...")
    calibrated_hub = build_skillhub_from_datasets(
        datasets,
        enable_subsignature=True,
        enable_calibration=True,
        min_support=args.min_support,
        min_support_2feat=args.min_support_2feat,
        min_support_3feat=args.min_support_3feat,
        enable_failure_patterns=True,
        enable_sensitive_features=True,
    )
    summarize_skillhub(calibrated_hub, "CALIBRATED SkillHub")
    calibrated_path = output_dir / "skillhub_calibrated.json"
    calibrated_hub.save(calibrated_path)
    print(f"\nSaved to {calibrated_path}")


if __name__ == "__main__":
    main()
