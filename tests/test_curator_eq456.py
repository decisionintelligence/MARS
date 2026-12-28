"""Unit tests verifying strict Equation (4)-(6) Curator alignment."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agentic_model_selection.curator import (
    Curator,
    CuratorRule,
    CuratorRuleBank,
    build_curator_rule_bank,
    curator_signature,
    is_curator_artifact,
)
from agentic_model_selection.memory import RetrievedCase


def _make_record(
    dataset_name: str,
    time_steps: int,
    seasonal: bool,
    stationary: bool,
    vus_by_cand: dict[str, float],
    *,
    if_univariate: bool = True,
    anomaly_rate: float = 0.02,
) -> dict:
    ordered = sorted(vus_by_cand.keys(), key=lambda c: (-vus_by_cand[c], c))
    ranks = {c: idx for idx, c in enumerate(ordered, 1)}
    return {
        "dataset_id": f"{dataset_name}_{time_steps}",
        "file_name": f"{dataset_name}.csv",
        "meta_features": {
            "dataset_name": dataset_name,
            "time_steps": time_steps,
            "seasonal": seasonal,
            "stationary": stationary,
            "if_univariate": if_univariate,
            "anomaly_rate": anomaly_rate,
        },
        "candidates": sorted(vus_by_cand.keys()),
        "candidate_vus_pr": vus_by_cand,
        "candidate_ranks": ranks,
    }


def test_five_field_signature_ignores_anomaly_rate() -> None:
    sig_low = curator_signature(
        {
            "time_steps": 6000,
            "seasonal": True,
            "stationary": False,
            "if_univariate": True,
            "dataset_name": "YAHOO",
            "anomaly_rate": 0.001,
        }
    )
    sig_high = curator_signature(
        {
            "time_steps": 6000,
            "seasonal": True,
            "stationary": False,
            "if_univariate": True,
            "dataset_name": "YAHOO",
            "anomaly_rate": 0.45,
        }
    )
    assert set(sig_low.keys()) == {
        "length_bucket",
        "periodicity_bucket",
        "noise_bucket",
        "dimension_bucket",
        "dataset_group",
    }
    assert sig_low == sig_high


def test_equation_4_5_6_exact_numerical_values() -> None:
    # Build 10 training records across 2 signatures (5 each)
    # Sig A (long, seasonal=True, stationary=True): FamA always top-5 (5/5), FamZ always reg>=0.5 (5/5)
    # Sig B (medium, seasonal=False, stationary=True): FamB always top-5 (5/5), FamA reg>=0.5 (5/5), FamZ top-5 (5/5)
    records = []
    for _ in range(5):
        records.append(
            _make_record(
                "TRAIN_A",
                8000,
                True,
                True,
                {
                    "FamA_{p=1}": 0.90,
                    "FamC_{p=1}": 0.80,
                    "FamD_{p=1}": 0.75,
                    "FamE_{p=1}": 0.70,
                    "FamF_{p=1}": 0.65,
                    "FamZ_{p=1}": 0.20,  # reg = 0.70 >= 0.30
                },
            )
        )
    for _ in range(5):
        records.append(
            _make_record(
                "TRAIN_B",
                2000,
                False,
                True,
                {
                    "FamB_{p=1}": 0.90,
                    "FamZ_{p=1}": 0.85,
                    "FamC_{p=1}": 0.80,
                    "FamD_{p=1}": 0.75,
                    "FamE_{p=1}": 0.70,
                    "FamA_{p=1}": 0.10,  # reg = 0.80 >= 0.30
                },
            )
        )

    bank = build_curator_rule_bank(
        records,
        min_support=5,
        regret_threshold=0.30,
        top_k_selection=5,
        min_selection_rate=0.50,
        min_failure_rate=0.50,
    )

    # Cross-domain query matching Sig A's 4-field signature with an unseen dataset_group
    query_meta = {
        "dataset_name": "UNSEEN_TEST",
        "time_steps": 9000,
        "seasonal": True,
        "stationary": True,
        "if_univariate": True,
    }
    pos, neg = bank.match_rules(query_meta)
    pos_by_fam = {r.model_family: r for r in pos}
    neg_by_fam = {r.model_family: r for r in neg}

    # Check exact Eq.(4) for FamA in R+: n_j=5, n_{j,m}=5 -> rho=1.0; N_m=5, |M|=10 -> b=0.5; w = 1.0 * sqrt(2)
    assert "FamA" in pos_by_fam
    rule_a = pos_by_fam["FamA"]
    assert math.isclose(rule_a.rho, 1.0, rel_tol=1e-9)
    assert math.isclose(rule_a.base_rate, 0.5, rel_tol=1e-9)
    assert math.isclose(rule_a.weight, 1.0 * math.sqrt(1.0 / 0.5), rel_tol=1e-9)

    # Check exact Eq.(4) for FamZ in R-: n_j=5, n_{j,m}=5 -> rho=1.0; N_m=5, |M|=10 -> b=0.5; w = 1.0 * sqrt(2)
    assert "FamZ" in neg_by_fam
    rule_z = neg_by_fam["FamZ"]
    assert math.isclose(rule_z.rho, 1.0, rel_tol=1e-9)
    assert math.isclose(rule_z.base_rate, 0.5, rel_tol=1e-9)
    assert math.isclose(rule_z.weight, 1.0 * math.sqrt(1.0 / 0.5), rel_tol=1e-9)

    # Check exact Eq.(5) and Eq.(6) on two synthetic retrieved cases
    curator = Curator(bank, alpha=0.3, top_k_candidates=5)
    case_good = RetrievedCase(
        dataset_id="c1",
        file_name="c1.csv",
        retrieval_score=0.80,  # lower base retrieval
        top_candidates=["FamA_{p=1}", "FamX_{p=1}"],
        ranked_candidates=[],
        meta_features={},
    )
    case_bad = RetrievedCase(
        dataset_id="c2",
        file_name="c2.csv",
        retrieval_score=0.85,  # slightly higher base retrieval
        top_candidates=["FamZ_{p=1}", "FamX_{p=1}"],
        ranked_candidates=[],
        meta_features={},
    )
    total_rq = len(pos) + len(neg)
    expected_good = (rule_a.weight * rule_a.rho) / total_rq
    expected_bad = -(rule_z.weight * rule_z.rho) / total_rq
    assert math.isclose(curator.stat_score(case_good, pos, neg), expected_good, rel_tol=1e-9)
    assert math.isclose(curator.stat_score(case_bad, pos, neg), expected_bad, rel_tol=1e-9)

    # With 2 cases: norm_ret(c2)=1.0, norm_ret(c1)=0.0; norm_stat(c1)=1.0, norm_stat(c2)=0.0
    # s_ctx(c2) = 0.7 * 1.0 + 0.3 * 0.0 = 0.7; s_ctx(c1) = 0.7 * 0.0 + 0.3 * 1.0 = 0.3
    reranked = curator.rerank([case_bad, case_good], query_meta)
    assert len(reranked) == 2
    assert reranked[0].dataset_id == "c2"
    assert math.isclose(reranked[0].retrieval_score, 0.7, rel_tol=1e-9)
    assert reranked[1].dataset_id == "c1"
    assert math.isclose(reranked[1].retrieval_score, 0.3, rel_tol=1e-9)

    # When alpha=0.8, stat score dominates and flips the order
    curator_strong = Curator(bank, alpha=0.8, top_k_candidates=5)
    reranked_strong = curator_strong.rerank([case_bad, case_good], query_meta)
    assert reranked_strong[0].dataset_id == "c1"
    assert math.isclose(reranked_strong[0].retrieval_score, 0.8, rel_tol=1e-9)


def test_empty_matched_rules_returns_zero_and_preserves_order(tmp_path: Path) -> None:
    bank = CuratorRuleBank(
        rules=[
            CuratorRule(
                rule_id="pos_4f_x_FamA",
                rule_type="selection",
                signature={
                    "length_bucket": "short",
                    "periodicity_bucket": "high",
                    "noise_bucket": "medium",
                    "dimension_bucket": "univariate",
                },
                model_family="FamA",
                n_j=10,
                n_j_m=8,
                global_count=20,
                total_memory=100,
                rho=0.8,
                base_rate=0.2,
                lift=4.0,
                weight=1.6,
                description="test rule",
            )
        ],
        total_memory=100,
    )
    out_path = tmp_path / "curator_rules.json"
    bank.save(out_path)
    assert is_curator_artifact(out_path)
    loaded = CuratorRuleBank.load(out_path)
    assert len(loaded.rules) == 1

    curator = Curator(loaded, alpha=0.3)
    cases = [
        RetrievedCase("a", "a.csv", 0.9, ["FamA_{1}"], [], {}),
        RetrievedCase("b", "b.csv", 0.8, ["FamB_{1}"], [], {}),
    ]
    unmatched_meta = {
        "time_steps": 50000,
        "seasonal": False,
        "stationary": True,
        "if_univariate": True,
        "dataset_name": "OTHER",
    }
    assert curator.stat_score(cases[0], [], []) == 0.0
    out = curator.rerank(cases, unmatched_meta)
    assert [c.dataset_id for c in out] == ["a", "b"]
    assert out[0].retrieval_score == 0.9


def test_default_configs_use_strict_curator_and_doctor_accepts_rule_bank(tmp_path: Path) -> None:
    import json
    from agentic_ts_model_selection.cli import initialize
    from agentic_ts_model_selection.config import build_arguments, load_config
    from agentic_ts_model_selection.doctor import preflight

    repo_root = Path(__file__).resolve().parents[1]
    uni_cfg = json.loads((repo_root / "configs/dual_encoder.json").read_text(encoding="utf-8"))
    mv_cfg = json.loads((repo_root / "configs/multivariate.json").read_text(encoding="utf-8"))
    assert uni_cfg["arguments"]["evolving_skillhub_load_path"].endswith("curator_rules_univariate.json")
    assert uni_cfg["arguments"]["use_skill_reranker"] is True
    assert uni_cfg["arguments"]["skill_reranker_alpha"] == 0.3
    assert mv_cfg["arguments"]["skillhub"].endswith("curator_rules_multivariate.json")
    assert mv_cfg["arguments"]["skill_alpha"] == 0.3

    # Verify mars-ts init templates stay in sync and doctor validates curator_rule_bank_v1
    initialize(tmp_path)
    init_uni = json.loads((tmp_path / "configs/dual_encoder.json").read_text(encoding="utf-8"))
    init_mv = json.loads((tmp_path / "configs/multivariate.json").read_text(encoding="utf-8"))
    assert init_uni == uni_cfg
    assert init_mv == mv_cfg

    bank = CuratorRuleBank(rules=[], total_memory=10)
    uni_bank_path = tmp_path / "assets/curator/curator_rules_univariate.json"
    mv_bank_path = tmp_path / "assets/curator/curator_rules_multivariate.json"
    bank.save(uni_bank_path)
    bank.save(mv_bank_path)

    _, _, uni_args = build_arguments(load_config(tmp_path / "configs/dual_encoder.json"))
    uni_report = preflight("dual-encoder", uni_args)
    curator_check = next(c for c in uni_report["checks"] if c["name"] == "curator")
    assert curator_check["ok"] is True
    assert curator_check["detail"]["artifact_kind"] == "curator_rule_bank_v1"

    _, _, mv_args = build_arguments(load_config(tmp_path / "configs/multivariate.json"))
    mv_report = preflight("multivariate", mv_args)
    mv_curator_check = next(c for c in mv_report["checks"] if c["name"] == "curator")
    assert mv_curator_check["ok"] is True
    assert mv_curator_check["detail"]["artifact_kind"] == "curator_rule_bank_v1"
