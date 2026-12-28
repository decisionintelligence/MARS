import json
import math

import numpy as np
import pytest
import torch

from mars_multivariate.data_contract import (
    DataContractError,
    audit_train_evaluation,
    canonicalize_time_series,
)
from mars_multivariate.training.data import (
    BenchmarkCase,
    prepare_channel_major_batch,
    prepare_temporal_batch,
)
from mars_multivariate.training.features import extract_statistical_features


def _candidates():
    return [f"candidate_{index:02d}_{{}}" for index in range(39)]


def _record(sample_id, dataset_name, file_name, time_series):
    candidates = _candidates()
    return {
        "sample_id": sample_id,
        "dataset_name": dataset_name,
        "file_name": file_name,
        "time_series": time_series,
        "meta_features": {
            "dataset_name": dataset_name,
            "if_univariate": not isinstance(time_series[0], list),
            "trend": float("nan"),
        },
        "candidates": candidates,
        "candidates_sorted_by_rank": candidates,
        "candidate_ranks": {candidate: index + 1 for index, candidate in enumerate(candidates)},
        "candidate_vus_pr": {
            candidate: 1.0 - index / 39 for index, candidate in enumerate(candidates)
        },
        "candidate_top_1": candidates[:1],
        "segment_info": {"start_idx": 0, "segment_length": 3},
    }


def test_channel_major_contract_preserves_slots_masks_and_inferred_ids():
    contract = canonicalize_time_series([[1.0, 2.0], [7.0, 7.0], []])

    assert contract.declared_channel_count == 3
    assert contract.active_channel_count == 2
    assert contract.sequence_length == 2
    assert contract.channel_ids == ("channel_000", "channel_001", "channel_002")
    assert contract.active_mask == (True, True, False)
    assert contract.empty_channel_indices == (2,)
    assert contract.channels[1].tolist() == [7.0, 7.0]


def test_contract_validates_optional_timestamp_identity_without_assuming_it_exists():
    regular = canonicalize_time_series([[1.0, 2.0, 3.0]], timestamps=[10, 20, 30])
    irregular = canonicalize_time_series([[1.0, 2.0, 3.0]], timestamps=[10, 20, 35])

    assert regular.summary()["timestamps_present"] is True
    assert regular.sampling_is_regular is True
    assert irregular.sampling_is_regular is False
    with pytest.raises(DataContractError, match="strictly increasing"):
        canonicalize_time_series([[1.0, 2.0]], timestamps=[2, 1])


def test_contract_scales_channel_ids_to_248_without_losing_identity():
    contract = canonicalize_time_series([[float(index), float(index + 1)] for index in range(248)])

    assert contract.declared_channel_count == 248
    assert contract.channel_ids[0] == "channel_000"
    assert contract.channel_ids[-1] == "channel_247"
    assert all(contract.active_mask)


@pytest.mark.parametrize(
    "series, message",
    [
        ([[1.0], [], [2.0]], "must be trailing"),
        ([[1.0, 2.0], [3.0]], "expected 2"),
        ([[1.0, float("nan")]], "not finite"),
        ([[]], "no active channels"),
    ],
)
def test_contract_rejects_lossy_or_invalid_multivariate_inputs(series, message):
    with pytest.raises(DataContractError, match=message):
        canonicalize_time_series(series)


def test_channel_major_batch_never_flattens_and_masks_padding():
    cases = [
        BenchmarkCase("multi", [[0.0, 1.0, 2.0], [100.0, 101.0, 102.0], []], {}),
        BenchmarkCase("uni", [5.0, 5.0], {}),
    ]

    batch = prepare_channel_major_batch(cases, max_length=3, device=torch.device("cpu"))

    assert batch.values.shape == (2, 2, 3)
    assert batch.channel_mask.tolist() == [[True, True], [True, False]]
    assert batch.time_mask.tolist() == [
        [[True, True, True], [True, True, True]],
        [[True, True, False], [False, False, False]],
    ]
    torch.testing.assert_close(batch.values[0, 0], batch.values[0, 1])
    assert batch.channel_ids[0] == ("channel_000", "channel_001")


def test_legacy_temporal_batch_preserves_univariate_behavior_and_rejects_mts():
    batch = prepare_temporal_batch(
        [BenchmarkCase("uni", [1.0, float("nan"), 3.0], {})],
        max_length=4,
        device=torch.device("cpu"),
    )
    assert batch.shape == (1, 1, 4)
    torch.testing.assert_close(batch[0, 0, :2], torch.tensor([-1.0, 1.0]))

    with pytest.raises(ValueError, match="never|channel-major|channel_major|legacy univariate"):
        prepare_temporal_batch(
            [BenchmarkCase("multi", [[1.0, 2.0], [3.0, 4.0]], {})],
            max_length=4,
            device=torch.device("cpu"),
        )


def test_multivariate_features_are_computed_per_channel_not_from_flattened_boundaries():
    univariate = extract_statistical_features([1.0, 2.0, 3.0])
    assert univariate["length"] == 3.0
    assert univariate["mean"] == 2.0
    assert univariate["std"] == pytest.approx(np.std([1.0, 2.0, 3.0]))

    multivariate = extract_statistical_features([[0.0, 0.0], [100.0, 100.0], []])
    assert multivariate["length"] == 2.0
    assert multivariate["mean"] == 50.0
    assert multivariate["std"] == 0.0
    assert multivariate["noise_ratio"] == 0.0


def test_streaming_audit_reports_shape_masks_constants_nan_and_overlap(tmp_path):
    train = tmp_path / "train.jsonl"
    evaluation = tmp_path / "evaluation.jsonl"
    train_rows = [
        _record("train-1", "Train", "train.csv", [[1.0, 2.0, 3.0], [4.0, 4.0, 4.0], []]),
        _record("train-2", "Train", "train-2.csv", [[3.0, 2.0, 1.0]]),
    ]
    evaluation_rows = [_record("eval-1", "Eval", "eval.csv", [[1.0, 1.0, 1.0]])]
    train.write_text("".join(json.dumps(row, allow_nan=True) + "\n" for row in train_rows))
    evaluation.write_text("".join(json.dumps(row, allow_nan=True) + "\n" for row in evaluation_rows))

    report = audit_train_evaluation(train, evaluation)

    assert report["train"]["row_count"] == 2
    assert report["evaluation"]["row_count"] == 1
    assert report["train"]["candidate_count_distribution"] == {"39": 2}
    assert report["train"]["declared_channel_count_distribution"] == {"1": 1, "3": 1}
    assert report["train"]["active_channel_count_distribution"] == {"1": 1, "2": 1}
    assert report["train"]["rows_with_empty_channels"] == 1
    assert report["train"]["empty_channel_count"] == 1
    assert report["train"]["constant_channel_count"] == 1
    assert report["train"]["metadata_nonfinite_counts"] == {"trend": 2}
    assert report["overlap"]["sample_ids"] == []
    assert report["overlap"]["file_names"] == []
    assert report["overlap"]["series_hash_count"] == 0
    assert report["overlap"]["candidate_catalog_overlap_count"] == 39
    assert math.isfinite(float(report["train"]["active_channel_count"]))
