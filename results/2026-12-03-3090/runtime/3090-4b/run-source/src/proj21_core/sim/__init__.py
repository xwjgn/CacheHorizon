"""Discrete-event simulation for the P1 research decision (research plan 2.2).

Results from here are *simulation* results: every bandwidth and service time
is an assumption until P0 microbenchmarks calibrate it, and they must be
reported apart from logical replay and hardware measurements
(DEVELOPMENT.md section 6.2).
"""

from __future__ import annotations

from .engine import RequestRecord, SimResult, Simulator, simulate
from .metrics import percentile, summarize, weighted_percentile
from .model import GiB, HardwareProfile, SimRequest, SloSpec

__all__ = [
    "GiB", "HardwareProfile", "SloSpec", "SimRequest", "RequestRecord", "SimResult",
    "Simulator", "simulate", "summarize", "percentile", "weighted_percentile",
]
