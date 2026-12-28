"""Tests for multivariate ChatTS channel selection and value-free actor prompts."""

from __future__ import annotations

from mars_multivariate.runtime.chatts import (
    MAX_CHATTS_TIMESERIES_PER_PROMPT,
    select_chatts_channels,
)
from mars_multivariate.runtime.data import record_to_dataset
from mars_multivariate.runtime.memory_types import compute_base_rates
from mars_multivariate.runtime.prompts import (
    build_actor_messages,
    build_chatts_critic_messages,
)


def _dataset(variable_count: int, *, empty_slots: int = 0):
    active_count = variable_count - empty_slots
    time_series = [
        [channel + 0.125, channel + 1.5, channel - 2.0]
        for channel in range(active_count)
    ] + [[] for _ in range(empty_slots)]
    candidates = [f"candidate_{index}_{{}}" for index in range(5)]
    record = {
        "sample_id": f"mts-{variable_count}-{empty_slots}",
        "file_name": "MTS.csv",
        "time_series": time_series,
        "num_channels": variable_count,
        "segment_length": 3,
        "meta_features": {"dataset_name": "MTS", "if_univariate": False},
        "candidates": candidates,
        "candidate_ranks": {cid: idx + 1 for idx, cid in enumerate(candidates)},
        "candidate_vus_pr": {cid: round(0.9 - 0.1 * idx, 3) for idx, cid in enumerate(candidates)},
    }
    return record_to_dataset(record)


def test_select_chatts_channels_bounds_to_max_and_skips_empty_slots():
    query = _dataset(24, empty_slots=2)
    selected = select_chatts_channels(query)
    assert len(selected.channel_ids) <= MAX_CHATTS_TIMESERIES_PER_PROMPT
    assert len(selected.channel_ids) == len(selected.payload_items)
    assert "Time-series channels (channel-major):" in selected.prompt_prefix
    assert selected.prompt_prefix.count("<ts><ts/>") == len(selected.channel_ids)


def test_univariate_chatts_channel_selection_preserves_single_tag():
    query = record_to_dataset(
        {
            "sample_id": "uni",
            "file_name": "uni.csv",
            "time_series": [0.25, 1.5, -2],
            "meta_features": {"length": 3, "dimension": 1},
            "candidates": ["A_{}"],
            "candidate_ranks": {"A_{}": 1},
            "candidate_vus_pr": {"A_{}": 0.9},
        }
    )
    selected = select_chatts_channels(query)
    assert selected.prompt_prefix == "Time series: <ts><ts/>"
    assert selected.payload_items == ([0.25, 1.5, -2.0],)


def test_text_only_actor_receives_no_raw_time_series_values():
    query = _dataset(9, empty_slots=1)
    query.meta_features.update(
        {
            "time_series": [[987654321.25]],
            "timestamps": [123456789.5],
            "labels": [1],
            "candidate_vus_pr": {"secret": 0.99},
        }
    )
    actor_messages = build_actor_messages(
        query,
        candidates=query.candidate_ids(),
        cases=[],
        top_k=5,
        critic_feedback=None,
        base_rates=compute_base_rates([query]),
    )
    critic_messages = build_chatts_critic_messages(
        query,
        candidates=query.candidate_ids(),
        cases=[],
        proposal={"top_k": query.candidate_ids()},
        top_k=5,
        stop_confidence=0.7,
    )
    actor_text = "\n".join(msg["content"] for msg in actor_messages)
    assert "987654321.25" not in actor_text
    assert "0.125" not in actor_text
    assert any("<ts><ts/>" in msg["content"] for msg in critic_messages)
