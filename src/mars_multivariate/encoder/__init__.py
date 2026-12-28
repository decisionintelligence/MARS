"""Dual-Gate encoder components."""

from .dual_gate import DualGateEncoder, DualGateOutput
from .temporal import MaskedChannelAggregator, TemporalEncoder, TimesBlock, detect_top_k_periods
from .text import TextEncoder

__all__ = [
    "DualGateEncoder",
    "DualGateOutput",
    "MaskedChannelAggregator",
    "TemporalEncoder",
    "TextEncoder",
    "TimesBlock",
    "detect_top_k_periods",
]
