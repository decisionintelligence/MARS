import json

import pytest

from mars_multivariate.cli.build_skillhub import build_parser
from mars_multivariate.runtime.skillhub_builder import (
    M_EVALUATION_GROUPS,
    build_multivariate_skillhub,
    write_multivariate_skillhub,
)
from mars_multivariate.runtime.skills import OfflineSkillHub
from mars_multivariate.training.artifacts import VALIDATION_GROUPS


FAMILIES = [
    "AutoEncoder",
    "CATCH",
    "DCdetector",
    "DLinear",
    "DeepPointAnomalyDetector",
    "IsolationForest",
    "KMeans",
    "NLinear",
    "PatchTST",
    "Torsk",
    "hbosski",
    "iTransformer",
    "knnski",
    "lodaski",
    "lofski",
    "ocsvmski",
]
CANDIDATES = [
    f'{FAMILIES[index % len(FAMILIES)]}_{{"variant": {index}}}'
    for index in range(39)
]


def _record(index, group="TrainM"):
    ranked = CANDIDATES[index:] + CANDIDATES[:index]
    ranks = {candidate: rank for rank, candidate in enumerate(ranked, start=1)}
    return {
        "sample_id": f"{group}-{index}",
        "dataset_name": group,
        "file_name": f"{group}-{index}.csv",
        "time_series": [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], []],
        "meta_features": {
            "dataset_name": group,
            "if_univariate": False,
            "time_steps": 10000,
            "anomaly_rate": 0.02,
            "seasonal": float("nan"),
            "stationary": float("nan"),
        },
        "candidates": CANDIDATES,
        "candidate_ranks": ranks,
        "candidate_vus_pr": {
            candidate: (40 - rank) / 40 for candidate, rank in ranks.items()
        },
        "segment_info": {"start_idx": index * 3, "segment_length": 3},
    }


def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row, allow_nan=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_builder_cli_is_training_only():
    parser = build_parser()
    destinations = {action.dest for action in parser._actions}
    assert "training_data" in destinations
    assert "evaluation" not in destinations
    assert "evaluation_data" not in destinations
    assert "--validate-only" in parser.format_help()


def test_m_skillhub_has_train_only_provenance_and_full_family_coverage(tmp_path):
    source = tmp_path / "training_M.jsonl"
    validation_group = sorted(VALIDATION_GROUPS)[0]
    _write(source, [_record(0), _record(1), _record(2, validation_group)])

    artifact = build_multivariate_skillhub(source, min_support=2)

    assert artifact["provenance"]["source_role"] == "training_only"
    assert artifact["provenance"]["calibration_partition"] == "train"
    assert artifact["provenance"]["evaluation_inputs"] == []
    assert artifact["provenance"]["included_rows"] == 2
    assert artifact["provenance"]["excluded_validation_rows"] == 1
    assert validation_group not in artifact["provenance"]["included_group_counts"]
    compatibility = artifact["compatibility"]
    assert compatibility["benchmark_variant"] == "M"
    assert compatibility["modality"] == "multivariate"
    assert compatibility["production_ready"] is True
    assert compatibility["candidate_count"] == 39
    assert set(compatibility["candidate_catalog"]) == set(CANDIDATES)
    assert set(compatibility["candidate_families"]) == set(FAMILIES)
    assert compatibility["candidate_family_count"] == 16
    assert set(artifact["family_coverage"]) == set(FAMILIES)
    assert artifact["skills"]
    assert all(
        skill["signature"]["dimension_bucket"] == "multivariate"
        for skill in artifact["skills"]
    )
    assert all(validation_group not in skill["domains"] for skill in artifact["skills"])
    assert {skill["skill_type"] for skill in artifact["skills"]} == {
        "selection_pattern",
        "failure_pattern",
    }


def test_written_m_artifact_loads_only_under_matching_production_contract(tmp_path):
    source = tmp_path / "training_M.jsonl"
    _write(source, [_record(0), _record(1)])
    output = tmp_path / "skillhub_M.json"

    write_multivariate_skillhub(source, output, min_support=2)
    hub = OfflineSkillHub.load(
        output,
        expected_modality="multivariate",
        candidate_ids=CANDIDATES,
        require_production=True,
    )

    assert hub.skills
    assert hub.provenance["evaluation_inputs"] == []
    assert hub.compatibility["candidate_count"] == 39
    with pytest.raises(ValueError, match="modality"):
        hub.assert_compatible(expected_modality="univariate")
    with pytest.raises(ValueError, match="candidate catalog"):
        hub.assert_compatible(candidate_ids=CANDIDATES[:-1])


def test_legacy_univariate_artifact_cannot_be_mislabelled_as_m_production(tmp_path):
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "skills": [
                    {
                        "skill_id": "legacy",
                        "skill_type": "selection_pattern",
                        "signature": {"dimension_bucket": "univariate"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    assert OfflineSkillHub.load(legacy).skills
    with pytest.raises(ValueError, match="no modality compatibility marker"):
        OfflineSkillHub.load(
            legacy,
            expected_modality="multivariate",
            require_production=True,
        )


def test_builder_rejects_known_evaluation_groups(tmp_path):
    source = tmp_path / "evaluation_disguised_as_training.jsonl"
    evaluation_group = sorted(M_EVALUATION_GROUPS)[0]
    _write(source, [_record(0, evaluation_group)])

    with pytest.raises(ValueError, match="refusing leakage"):
        build_multivariate_skillhub(source, min_support=1)
