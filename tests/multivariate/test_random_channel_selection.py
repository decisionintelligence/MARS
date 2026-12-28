from __future__ import annotations

import torch

from mars_multivariate.channel_selection import select_channel_indices
from mars_multivariate.data_contract import canonicalize_time_series
from mars_multivariate.runtime.chatts import select_chatts_channels
from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.prompts import build_chatts_critic_messages
from mars_multivariate.training.data import (
    BenchmarkCase,
    prepare_channel_major_batch,
)


def test_diverse_top16_is_deterministic_and_excludes_inactive_channels():
    contract = canonicalize_time_series(
        [[float(index), float(index + 1)] for index in range(72)] + [[]]
    )
    selected = select_channel_indices(contract, "sample")

    assert len(selected) == 16
    assert selected == select_channel_indices(contract, "another-sample")
    assert selected == tuple(sorted(selected))
    assert 72 not in selected


def test_encoder_and_reviewer_use_the_same_diverse_top16():
    series = [[float(index), float(index + 1)] for index in range(72)]
    contract = canonicalize_time_series(series)
    query = record_to_dataset(
        {
            "sample_id": "sample",
            "file_name": "MTS.csv",
            "time_series": series,
            "num_channels": 72,
            "meta_features": {"if_univariate": False},
        }
    )
    encoder_batch = prepare_channel_major_batch(
        [BenchmarkCase("sample", series, {}, contract)],
        max_length=256,
        device=torch.device("cpu"),
    )
    reviewer_channels = select_chatts_channels(query)
    messages = build_chatts_critic_messages(
        query,
        candidates=[],
        cases=[],
        proposal={"top_k": []},
        top_k=5,
        stop_confidence=0.7,
    )

    assert encoder_batch.values.shape == (1, 16, 2)
    assert encoder_batch.channel_ids[0] == reviewer_channels.channel_ids
    assert messages[-1]["content"].count("<ts><ts/>") == 16
    assert len(reviewer_channels.payload_items) == 16


def test_at_most_sixteen_active_channels_are_all_retained():
    contract = canonicalize_time_series([[1.0, 2.0], [3.0, 4.0], []])
    assert select_channel_indices(contract, "sample") == (0, 1)


def test_farthest_cosine_pair_is_selected_first():
    contract = canonicalize_time_series(
        [
            [-1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0],
            [-1.0, 0.1, 1.0],
        ]
    )
    assert select_channel_indices(contract, top_k=2) == (0, 1)


def test_random_selector_respects_seed_and_sample_id(monkeypatch):
    contract = canonicalize_time_series(
        [[float(index), float(index + 1)] for index in range(72)]
    )
    monkeypatch.setenv("MARS_CHANNEL_SELECTOR", "random")
    monkeypatch.setenv("MARS_CHANNEL_SELECTOR_SEED", "43")
    selected = select_channel_indices(contract, "sample")

    assert selected == select_channel_indices(contract, "sample")
    assert selected != select_channel_indices(contract, "another-sample")
    monkeypatch.setenv("MARS_CHANNEL_SELECTOR_SEED", "44")
    assert selected != select_channel_indices(contract, "sample")
