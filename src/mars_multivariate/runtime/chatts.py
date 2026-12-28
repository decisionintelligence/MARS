"""Shared ChatTS channel selection and multimodal payload preparation."""

from __future__ import annotations

from dataclasses import dataclass

from ..channel_selection import TOP_K, select_channel_indices
from .data import BenchmarkDataset, time_series_contract


MAX_CHATTS_TIMESERIES_PER_PROMPT = TOP_K


@dataclass(frozen=True)
class ChatTSChannels:
    channel_ids: tuple[str, ...]
    payload_items: tuple[list[float], ...]

    @property
    def prompt_prefix(self) -> str:
        if len(self.channel_ids) == 1:
            return "Time series: <ts><ts/>"
        lines = ["Time-series channels (channel-major):"]
        lines.extend(f"{channel_id}: <ts><ts/>" for channel_id in self.channel_ids)
        return "\n".join(lines)


def select_chatts_channels(query: BenchmarkDataset) -> ChatTSChannels:
    """Build one 1-D ChatTS item per diversity-selected active channel."""

    contract = time_series_contract(query)
    indices = select_channel_indices(contract, query.dataset_id)
    if not indices:
        raise ValueError(f"Dataset {query.dataset_id!r} has no active time-series channel")
    return ChatTSChannels(
        channel_ids=tuple(contract.channel_ids[index] for index in indices),
        payload_items=tuple(
            [float(value) for value in contract.channels[index]]
            for index in indices
        ),
    )
