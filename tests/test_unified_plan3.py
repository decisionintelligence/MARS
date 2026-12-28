"""Tests for Plan 3 unified release fixes:
- v2 EvolvingSkillHub calibration, failure mining, subsignatures, and offline builder
- Default anomaly_rate usage with automatic anomaly_ratio_proxy fallback (univariate & multivariate)
- scripts/eval.py dual-gate + LoRA config loading
- Temporal backbones (TCN / PatchTST) and standalone triplet builder
- Unified mars-ts CLI multivariate mode, preflight, and zero hardcoded paths
"""

from __future__ import annotations

import importlib.util
import json
import sys
import math
from pathlib import Path

import pytest
import torch

from agentic_model_selection.data import BenchmarkDataset, CandidatePerformance
from agentic_model_selection.evolving_skillhub import EvolvingSkillHub
from agentic_model_selection.paths import dual_encoder_checkpoint
from agentic_model_selection.skillhub import dataset_signature as uni_signature
from agentic_ts_model_selection.cli import initialize
from agentic_ts_model_selection.config import build_arguments, load_config
from agentic_ts_model_selection.doctor import preflight, validate_dataset
from mars_multivariate.runtime.skills import dataset_signature as mv_signature
from mars_multivariate.training.artifacts import _profile as mv_profile
from selection_embed.data.features import format_text_description
from selection_embed.models.temporal_backbones import PatchTSTEncoder, TCNEncoder


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dataset(idx: int, top_model: str, bad_model: str, group: str = "YAHOO") -> BenchmarkDataset:
    cands = {
        f"{top_model}_{{}}": CandidatePerformance(
            candidate_id=f"{top_model}_{{}}",
            model_name=top_model,
            config={},
            metrics={"vus_pr": 0.85},
            local_rank=1,
        ),
        f"{bad_model}_{{}}": CandidatePerformance(
            candidate_id=f"{bad_model}_{{}}",
            model_name=bad_model,
            config={},
            metrics={"vus_pr": 0.15},
            local_rank=2,
        ),
    }
    return BenchmarkDataset(
        dataset_id=f"ds_{idx}",
        file_name=f"{group}_{idx}.csv",
        time_series=[0.1, 0.2, 0.3, 0.2],
        meta_features={
            "dataset_name": group,
            "time_steps": 2000,
            "seasonal": True,
            "stationary": False,
            "if_univariate": True,
            "anomaly_ratio_proxy": 0.005,
            "anomaly_rate": 0.25,
        },
        candidates=cands,
    )


def test_v2_evolving_skillhub_mines_calibrated_failure_and_subsignatures(tmp_path):
    hub = EvolvingSkillHub(
        min_support=5,
        enable_failure_patterns=True,
        enable_sensitive_features=True,
        enable_subsignature_mining=True,
        min_support_2feat=10,
        min_support_3feat=10,
        enable_base_rate_calibration=True,
        max_skills_for_actor=8,
    )
    for i in range(12):
        ds = _make_dataset(i, "TimesNet", "AutoEncoder", group="YAHOO")
        hub.add_oracle_experience(
            ds,
            oracle_top1="TimesNet_{}",
            oracle_vus_pr=0.85,
            all_candidate_regrets={"TimesNet_{}": 0.0, "AutoEncoder_{}": 0.70},
            failure_regret_threshold=0.3,
        )
    for i in range(12, 24):
        ds = _make_dataset(i, "KMeans", "TimesNet", group="ECG")
        hub.add_oracle_experience(
            ds,
            oracle_top1="KMeans_{}",
            oracle_vus_pr=0.75,
            all_candidate_regrets={"KMeans_{}": 0.0, "TimesNet_{}": 0.60},
            failure_regret_threshold=0.3,
        )
    hub._remine_skills()

    sel = [s for s in hub.skills if s.skill_type == "selection_pattern"]
    fail = [s for s in hub.skills if s.skill_type == "failure_pattern"]
    assert sel and fail
    assert any(s.signature_granularity in (2, 3) for s in sel)
    full_yahoo = next(
        s for s in sel if s.signature_granularity == 6 and s.signature.get("dataset_group") == "YAHOO"
    )
    assert full_yahoo.confidence_level == "strong"
    # top1_rate = 1.0, global_rate = 0.5 -> lift = 2.0 -> calibrated_strength = 1.0 * sqrt(2.0)
    assert math.isclose(full_yahoo.calibrated_strength, math.sqrt(2.0), rel_tol=1e-9)

    yahoo_fail = next(s for s in fail if s.signature.get("dataset_group") == "YAHOO")
    assert yahoo_fail.confidence_level == "avoid"
    assert yahoo_fail.avoided_models[0]["model"] == "AutoEncoder"

    saved = tmp_path / "hub.json"
    hub.save(saved)
    reloaded = EvolvingSkillHub.load(saved)
    assert len(reloaded.skills) == len(hub.skills)
    assert reloaded._global_total == 24


def test_anomaly_rate_used_by_default_with_proxy_fallback():
    meta_with_rate = {
        "time_steps": 2000,
        "anomaly_rate": 0.20,          # dense
        "anomaly_ratio_proxy": 0.002,  # sparse fallback
        "if_univariate": True,
    }
    meta_proxy_only = {
        "time_steps": 2000,
        "anomaly_ratio_proxy": 0.002,
        "if_univariate": True,
    }
    assert uni_signature(meta_with_rate)["anomaly_density_bucket"] == "dense"
    assert uni_signature(meta_proxy_only)["anomaly_density_bucket"] == "sparse"

    assert mv_signature(meta_with_rate)["anomaly_density_bucket"] == "dense"
    assert mv_signature(meta_proxy_only)["anomaly_density_bucket"] == "sparse"

    assert "Anomaly rate: 0.2" in format_text_description(meta_with_rate)
    assert "Anomaly rate" not in format_text_description(meta_proxy_only)

    rec_with_rate = {"time_series": [[0.0, 1.0], [2.0, 3.0]], "meta_features": meta_with_rate}
    rec_proxy_only = {"time_series": [[0.0, 1.0], [2.0, 3.0]], "meta_features": meta_proxy_only}
    assert mv_profile(rec_with_rate)[3] == pytest.approx(0.20)
    assert mv_profile(rec_proxy_only)[3] == pytest.approx(0.002)


def test_default_univariate_checkpoint_and_config_aligned_with_published_lambda0():
    assert dual_encoder_checkpoint().parent.name == "dual_gate_loss_lambda_0"
    cfg = json.loads((REPO_ROOT / "configs/dual_encoder.json").read_text(encoding="utf-8"))
    args = cfg["arguments"]
    assert "dual_gate_loss_lambda_0/" in args["checkpoint_path"]
    assert args["use_evolving_skillhub"] is True
    assert args["use_skill_reranker"] is True
    assert args["use_skill_prompt"] is True
    assert args["skill_reranker_alpha"] == 0.3


def test_scripts_eval_supports_dual_gate_and_lora_config(tmp_path):
    spec = importlib.util.spec_from_file_location("mars_eval_script", REPO_ROOT / "scripts/eval.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    ckpt_dir = tmp_path / "dual_gate_loss_lambda_0"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"fusion_mode": "gate", "use_lora": True, "lora_r": 16, "lora_alpha": 32, "text_model": "Qwen/Qwen3.5-0.8B-Base"}),
        encoding="utf-8",
    )
    args = mod.parse_args(["--data_dir", str(tmp_path), "--checkpoint", str(ckpt_dir / "checkpoint_best.pt")])
    cfg = mod.build_eval_config(args)
    assert cfg.fusion_mode == "gate"
    assert cfg.use_lora is True
    assert cfg.lora_r == 16
    assert cfg.text_model == "Qwen/Qwen3.5-0.8B-Base"


def test_temporal_backbones_tcn_and_patchtst_forward():
    x = torch.randn(2, 1, 128)
    tcn = TCNEncoder(in_channels=1, d_model=32, num_layers=2, embedding_dim=64)
    patch = PatchTSTEncoder(in_channels=1, d_model=32, d_ff=64, num_layers=2, embedding_dim=64, num_heads=4, max_seq_len=128)
    assert tcn(x).shape == (2, 64)
    assert patch(x).shape == (2, 64)


def test_standalone_build_triplets_script_works_without_chatts(tmp_path):
    spec = importlib.util.spec_from_file_location("mars_triplets_script", REPO_ROOT / "scripts/build_triplets.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    rows = []
    for i in range(6):
        good = "TimesNet_{}" if i < 3 else "KMeans_{}"
        bad = "KMeans_{}" if i < 3 else "TimesNet_{}"
        rows.append(
            {
                "sample_id": f"s{i}",
                "file_name": f"f{i}.csv",
                "time_series": [float(i), float(i + 1), float(i + 2), float(i + 3)],
                "meta_features": {"length": 4, "dimension": 1},
                "candidates": [good, bad],
                "candidate_ranks": {good: 1, bad: 2},
                "candidate_vus_pr": {good: 0.9, bad: 0.1},
            }
        )
    bench = tmp_path / "train.jsonl"
    bench.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    args = type(
        "Args",
        (),
        dict(
            benchmark=str(bench),
            output_dir=str(out_dir),
            mode="triplet",
            top_k=1,
            positives_per_query=2,
            negatives_per_positive=1,
            positive_threshold=0.25,
            negative_threshold=0.20,
            hard_negative_profile_threshold=0.45,
            candidate_pool_size=16,
            seed=42,
            similarity_mode="selection",
            transfer_metric="vus_pr",
        ),
    )()
    mod.build_selection_files(args)
    assert (out_dir / "datasets.jsonl").is_file()
    assert (out_dir / "triplets.jsonl").is_file()
    assert (out_dir / "case_memory.jsonl").is_file()


def test_mars_ts_multivariate_mode_config_and_preflight(tmp_path):
    initialize(tmp_path)
    mv_cfg_path = tmp_path / "configs/multivariate.json"
    assert mv_cfg_path.is_file()
    cfg = load_config(mv_cfg_path)
    module, argv, args = build_arguments(cfg)
    assert module == "mars_multivariate.cli.evaluate"
    assert "--skill-alpha" in argv

    # Validate 2D channel-major multivariate JSONL passes doctor with allow_multivariate=True
    mv_row = {
        "sample_id": "m0",
        "file_name": "M_SMD_0.csv",
        "time_series": [[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]],
        "meta_features": {"dataset_name": "M_SMD", "if_univariate": False},
        "candidates": ["A_{}", "B_{}"],
        "candidate_ranks": {"A_{}": 1, "B_{}": 2},
        "candidate_vus_pr": {"A_{}": 0.8, "B_{}": 0.2},
    }
    mv_file = tmp_path / "mv.jsonl"
    mv_file.write_text(json.dumps(mv_row) + "\n", encoding="utf-8")
    validated = validate_dataset(mv_file, allow_multivariate=True)
    assert validated["records"] == 1
    with pytest.raises(ValueError, match="univariate"):
        validate_dataset(mv_file, allow_multivariate=False)

    report = preflight("multivariate", args)
    assert report["mode"] == "multivariate"
    assert not report["ready"]  # placeholder assets absent
    assert next(c for c in report["checks"] if c["name"] == "multivariate_source")["ok"]


def test_no_hardcoded_internal_paths_in_src_or_core_scripts():
    targets = list((REPO_ROOT / "src").rglob("*.py")) + [
        REPO_ROOT / "scripts/build_offline_skillhub.py",
        REPO_ROOT / "scripts/build_triplets.py",
        REPO_ROOT / "scripts/eval.py",
    ]
    offenders = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        if "/mnt/hdfs/" in text or "/mlx/" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == []
