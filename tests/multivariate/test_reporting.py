import json

import pytest

from mars_multivariate.cli.score import main as score_main
from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.reporting import score_predictions


def _query(sample_id, dataset_name, scores=(0.9, 0.4), *, file_name=None):
    return record_to_dataset(
        {
            "sample_id": sample_id,
            "file_name": file_name or f"{sample_id}.csv",
            "time_series": [0.0, 1.0],
            "meta_features": {"dataset_name": dataset_name},
            "candidates": ["oracle", "other"],
            "candidate_ranks": {"oracle": 1, "other": 2},
            "candidate_vus_pr": {"oracle": scores[0], "other": scores[1]},
        }
    )


def _four_group_queries():
    return [
        _query("k1", "KDD21"),
        _query("k2", "KDD21"),
        _query("k3", "KDD21"),
        _query("m1", "NASA-MSL-new"),
        _query("p1", "NASA-SMAP-new"),
        _query("s1", "SMD"),
    ]


def test_scores_full_oracle_and_accepts_prediction_shapes_without_cached_metrics():
    queries = [
        _query("k", "KDD21"),
        _query("m", "NASA-MSL-new"),
        _query("p", "NASA-SMAP-new"),
        _query("s", "SMD"),
    ]
    predictions = [
        {
            "dataset_id": "k",
            "selected_id": "other",
            "visible_candidate_ids": ["other"],
            "metrics": {"oracle_vus_pr": 0.4, "top1_regret": 0.0},
        },
        {"sample_id": "m", "ranking": [{"candidate_id": "oracle"}]},
        {"query_index": 2, "predicted_top_k": ["other"]},
        {"file_name": "s.csv", "selection": {"selected_top_k": [{"candidate_id": "oracle"}]}},
    ]

    rows, report = score_predictions(queries, predictions)

    assert rows[0]["oracle_id"] == "oracle"
    assert rows[0]["oracle_vus_pr"] == pytest.approx(0.9)
    assert rows[0]["top1_regret"] == pytest.approx(0.5)
    assert rows[0]["full_candidate_count"] == 2
    assert [row["dataset"] for row in rows] == ["KDD21", "N-MSL", "N-SMP", "SMD"]
    assert report["datasets"]["KDD21"]["top1_regret"] == pytest.approx(0.5)
    assert report["oracle"] == "per-sample full candidate set"


def test_visible_candidate_subset_does_not_change_full_48_oracle():
    candidate_ids = [f"candidate-{index:02d}" for index in range(48)]
    scores = {candidate_id: index / 47 for index, candidate_id in enumerate(candidate_ids)}
    query = record_to_dataset(
        {
            "sample_id": "k",
            "file_name": "k.csv",
            "time_series": [0.0, 1.0],
            "meta_features": {"dataset_name": "KDD21"},
            "candidates": candidate_ids,
            "candidate_ranks": {
                candidate_id: 48 - index for index, candidate_id in enumerate(candidate_ids)
            },
            "candidate_vus_pr": scores,
        }
    )
    other_groups = [
        _query("m", "NASA-MSL-new"),
        _query("p", "NASA-SMAP-new"),
        _query("s", "SMD"),
    ]
    predictions = [
        {
            "dataset_id": "k",
            "selected_id": candidate_ids[9],
            "visible_candidate_ids": candidate_ids[:10],
        },
        *[
            {"dataset_id": item.dataset_id, "selected_id": "oracle"}
            for item in other_groups
        ],
    ]

    rows, _ = score_predictions([query, *other_groups], predictions)

    assert rows[0]["full_candidate_count"] == 48
    assert rows[0]["oracle_id"] == "candidate-47"
    assert rows[0]["oracle_vus_pr"] == pytest.approx(1.0)
    assert rows[0]["top1_vus_pr"] == pytest.approx(9 / 47)
    assert rows[0]["top1_regret"] == pytest.approx(1 - 9 / 47)


def test_macro_average_is_not_sample_weighted_average():
    queries = _four_group_queries()
    predictions = [
        {"dataset_id": query.dataset_id, "selected_id": "oracle" if query.dataset_id.startswith("k") else "other"}
        for query in queries
    ]

    _, report = score_predictions(queries, predictions)

    # KDD21 regret is 0; each of the other three groups has regret 0.5.
    assert report["macro_avg"]["top1_regret"] == pytest.approx(0.375)
    assert report["paper_table"]["top1_regret"] == {
        "KDD21": pytest.approx(0.0),
        "N-MSL": pytest.approx(0.5),
        "N-SMP": pytest.approx(0.5),
        "SMD": pytest.approx(0.5),
        "Avg.": pytest.approx(0.375),
    }
    assert report["weighted_overall_diagnostic"]["top1_regret"] == pytest.approx(0.25)
    assert report["macro_avg"]["top1_regret"] != report["weighted_overall_diagnostic"]["top1_regret"]
    assert report["datasets"]["KDD21"]["num_samples"] == 3


def test_missing_malformed_and_unknown_selections_are_explicitly_scored_as_zero():
    queries = [
        _query("k", "KDD21"),
        _query("m", "NASA-MSL-new"),
        _query("p", "NASA-SMAP-new"),
        _query("s", "SMD"),
    ]
    predictions = [
        {"dataset_id": "k"},
        {"dataset_id": "m", "selected_id": 42},
        {"dataset_id": "p", "selected_id": "not-a-candidate"},
    ]

    rows, report = score_predictions(queries, predictions)

    assert [row["selection_status"] for row in rows] == [
        "missing_selection",
        "malformed_selection",
        "unknown_candidate",
        "missing_prediction",
    ]
    assert all(row["top1_vus_pr"] == 0.0 for row in rows)
    assert all(row["top1_regret"] == pytest.approx(0.9) for row in rows)
    assert report["selection_status_counts"] == {
        "malformed_selection": 1,
        "missing_prediction": 1,
        "missing_selection": 1,
        "unknown_candidate": 1,
    }


@pytest.mark.parametrize(
    "prediction",
    [
        {"dataset_id": "k", "selected_id": "unknown"},
        {"dataset_id": "k"},
    ],
)
def test_invalid_selection_error_policy_fails_loudly(prediction):
    with pytest.raises(ValueError, match="invalid selection"):
        score_predictions(
            [
                _query("k", "KDD21"),
                _query("m", "NASA-MSL-new"),
                _query("p", "NASA-SMAP-new"),
                _query("s", "SMD"),
            ],
            [
                prediction,
                {"dataset_id": "m", "selected_id": "oracle"},
                {"dataset_id": "p", "selected_id": "oracle"},
                {"dataset_id": "s", "selected_id": "oracle"},
            ],
            invalid_selection="error",
        )


def test_join_rejects_duplicates_conflicts_unknown_and_ambiguous_file_names():
    queries = [
        _query("k", "KDD21", file_name="same.csv"),
        _query("m", "NASA-MSL-new", file_name="same.csv"),
        _query("p", "NASA-SMAP-new"),
        _query("s", "SMD"),
    ]
    with pytest.raises(ValueError, match="duplicate prediction"):
        score_predictions(
            queries,
            [
                {"dataset_id": "k", "selected_id": "oracle"},
                {"sample_id": "k", "selected_id": "oracle"},
            ],
        )
    with pytest.raises(ValueError, match="conflicting join keys"):
        score_predictions(queries, [{"dataset_id": "k", "query_index": 1, "selected_id": "oracle"}])
    with pytest.raises(ValueError, match="unknown dataset_id"):
        score_predictions(queries, [{"dataset_id": "absent", "selected_id": "oracle"}])
    with pytest.raises(ValueError, match="ambiguous file_name"):
        score_predictions(queries, [{"file_name": "same.csv", "selected_id": "oracle"}])

    rows, _ = score_predictions(
        queries,
        [{"dataset_id": "k", "file_name": "same.csv", "selected_id": "oracle"}],
    )
    assert rows[0]["selection_status"] == "ok"


def test_completeness_can_be_required():
    with pytest.raises(ValueError, match="missing predictions for 6"):
        score_predictions(_four_group_queries(), [], require_complete=True)


def test_cli_writes_report_and_canonical_rows(tmp_path):
    benchmark = tmp_path / "benchmark.jsonl"
    raw = []
    for sample_id, dataset in [
        ("k", "KDD21"),
        ("m", "NASA-MSL-new"),
        ("p", "NASA-SMAP-new"),
        ("s", "SMD"),
    ]:
        raw.append(
            {
                "sample_id": sample_id,
                "file_name": f"{sample_id}.csv",
                "time_series": [0, 1],
                "meta_features": {"dataset_name": dataset},
                "candidates": ["oracle", "other"],
                "candidate_ranks": {"oracle": 1, "other": 2},
                "candidate_vus_pr": {"oracle": 0.9, "other": 0.4},
            }
        )
    benchmark.write_text("".join(json.dumps(item) + "\n" for item in raw), encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(json.dumps({"dataset_id": item["sample_id"], "selected_top_k": ["other"]}) + "\n" for item in raw),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"
    rows_path = tmp_path / "rows.jsonl"

    score_main(
        [
            "--benchmark",
            str(benchmark),
            "--predictions",
            str(predictions),
            "--report",
            str(report_path),
            "--scored-records",
            str(rows_path),
            "--require-complete",
        ]
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    assert report["macro_avg"]["top1_regret"] == pytest.approx(0.5)
    assert len(rows) == 4
