"""Deterministic diversity-based channel selection for multivariate runs."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np

from .data_contract import TimeSeriesContract


TOP_K = 16
SELECTOR_ID = "farthest_cosine_top16_v1"


def select_channel_indices(
    contract: TimeSeriesContract,
    sample_id: str | None = None,
    *,
    top_k: int = TOP_K,
) -> tuple[int, ...]:
    """Select a max-min diverse subset and return it in source order.

    Active non-constant channels are independently standardized. Selection
    starts from the pair with maximum cosine distance, then repeatedly adds the
    channel whose nearest selected neighbour is farthest away. Constant
    channels are used only when fewer than ``top_k`` non-constant channels are
    available. Setting ``MARS_CHANNEL_SELECTOR=random`` switches to a
    reproducible per-sample random subset controlled by
    ``MARS_CHANNEL_SELECTOR_SEED``.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    active = [index for index, enabled in enumerate(contract.active_mask) if enabled]
    if len(active) <= top_k:
        return tuple(active)
    selector = os.environ.get("MARS_CHANNEL_SELECTOR", "farthest_cosine")
    if selector == "random":
        seed_text = os.environ.get("MARS_CHANNEL_SELECTOR_SEED", "42")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(
                "MARS_CHANNEL_SELECTOR_SEED must be an integer"
            ) from exc
        digest = hashlib.sha256(
            f"{seed}:{sample_id or ''}".encode("utf-8")
        ).digest()
        generator = random.Random(int.from_bytes(digest[:8], "big"))
        return tuple(sorted(generator.sample(active, top_k)))
    if selector != "farthest_cosine":
        raise ValueError(
            "MARS_CHANNEL_SELECTOR must be 'farthest_cosine' or 'random'"
        )

    values = np.stack(
        [np.asarray(contract.channels[index], dtype=np.float64) for index in active]
    )
    centered = values - values.mean(axis=1, keepdims=True)
    scales = centered.std(axis=1)
    informative_positions = np.flatnonzero(scales > 1e-12)
    constant_positions = np.flatnonzero(scales <= 1e-12)

    if informative_positions.size <= top_k:
        selected_positions = list(informative_positions)
        selected_positions.extend(
            constant_positions[: top_k - len(selected_positions)]
        )
        return tuple(sorted(active[int(position)] for position in selected_positions))

    standardized = (
        centered[informative_positions]
        / scales[informative_positions, np.newaxis]
    )
    standardized /= np.linalg.norm(standardized, axis=1, keepdims=True)
    similarities = np.clip(standardized @ standardized.T, -1.0, 1.0)
    distances = 1.0 - similarities

    upper_rows, upper_columns = np.triu_indices(len(informative_positions), k=1)
    pair_position = int(np.argmax(distances[upper_rows, upper_columns]))
    selected = [
        int(upper_rows[pair_position]),
        int(upper_columns[pair_position]),
    ]
    while len(selected) < top_k:
        nearest_distance = distances[:, selected].min(axis=1)
        nearest_distance[selected] = -np.inf
        selected.append(int(np.argmax(nearest_distance)))

    source_positions = informative_positions[np.asarray(selected, dtype=np.int64)]
    return tuple(sorted(active[int(position)] for position in source_positions))
