import pytest

from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.reporting import score_predictions


M_GROUPS = ["CICIDS", "Creditcard", "GECCO", "MSL", "SMAP", "M_SMD", "SWAN"]
CANDIDATES = [f"candidate-{index:02d}" for index in range(39)]


def _query(group, index):
    return record_to_dataset(
        {
            "sample_id": f"{group}-{index}",
            "file_name": f"{group}.csv",
            "time_series": [[0.0, 1.0], [1.0, 0.0]],
            "meta_features": {"dataset_name": group, "if_univariate": False},
            "candidates": CANDIDATES,
            "candidate_ranks": {
                candidate: 39 - candidate_index
                for candidate_index, candidate in enumerate(CANDIDATES)
            },
            "candidate_vus_pr": {
                candidate: candidate_index / 38
                for candidate_index, candidate in enumerate(CANDIDATES)
            },
        }
    )


def _benchmark():
    return [_query(group, index) for group in M_GROUPS for index in range(3)]


def test_m_reporting_has_seven_nonempty_groups_macro_and_full_39_oracle():
    queries = _benchmark()
    predictions = [
        {"dataset_id": query.dataset_id, "selected_id": CANDIDATES[-1]}
        for query in queries
    ]

    rows, report = score_predictions(
        queries,
        predictions,
        invalid_selection="error",
        require_complete=True,
    )

    assert len(rows) == 21
    assert all(row["full_candidate_count"] == 39 for row in rows)
    assert all(row["oracle_id"] == CANDIDATES[-1] for row in rows)
    assert list(report["datasets"]) == M_GROUPS
    assert all(report["datasets"][group]["num_samples"] == 3 for group in M_GROUPS)
    assert report["macro_avg"] == {
        "top1_vus_pr": pytest.approx(1.0),
        "oracle_vus_pr": pytest.approx(1.0),
        "top1_regret": pytest.approx(0.0),
    }
    assert report["paper_table"]["top1_regret"] == {
        **{group: pytest.approx(0.0) for group in M_GROUPS},
        "Avg.": pytest.approx(0.0),
    }
    assert report["selection_status_counts"] == {"ok": 21}


def test_m_reporting_preserves_invalid_and_completeness_policies():
    queries = _benchmark()
    incomplete = [
        {"dataset_id": query.dataset_id, "selected_id": CANDIDATES[-1]}
        for query in queries[:-1]
    ]
    with pytest.raises(ValueError, match="missing predictions for 1"):
        score_predictions(queries, incomplete, require_complete=True)

    invalid = [
        {"dataset_id": query.dataset_id, "selected_id": CANDIDATES[-1]}
        for query in queries
    ]
    invalid[0]["selected_id"] = "unknown"
    rows, report = score_predictions(queries, invalid)
    assert rows[0]["selection_status"] == "unknown_candidate"
    assert rows[0]["top1_vus_pr"] == 0.0
    assert report["selection_status_counts"] == {"ok": 20, "unknown_candidate": 1}
    with pytest.raises(ValueError, match="invalid selection"):
        score_predictions(queries, invalid, invalid_selection="error")
