"""Fixed look-ahead window: a port of PCR's queue-guided SSD prefetch.

PCR (TACO, "A Prefetch-Enhanced Cache Reuse System for Low-Latency RAG
Serving", section 4.3 and Algorithm 1) inspects a configurable number of
requests at the front of the waiting queue and submits SSD-to-host loads for
their SSD-resident prefix chunks; dispatched requests take the ordinary
on-demand path. Only that mechanism is ported here; PCR's prefix tree,
look-ahead LRU protection and layer-wise H2D overlap are not, so this is a
mechanism port, not a reproduction of PCR.

Order: demand loads of dispatched requests first (dispatch order), then
prefetch for the first ``window`` queued requests (queue order). H2D is
first come, first served among dispatched requests.
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import Link, RecoveryScheduler, RecoveryView
from .demand_first import fifo_key

__all__ = ["FixedWindowScheduler"]


class FixedWindowScheduler(RecoveryScheduler):
    name = "fixed_window"

    def __init__(self, window: int = 4, writes: str = "reads_first") -> None:
        super().__init__(writes)
        if isinstance(window, bool) or not isinstance(window, int) or window < 0:
            raise ValueError("window must be a non-negative int")
        self.window = window

    def pick(self, link: Link, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        demand = [v for v in candidates if v.dispatched]
        if demand:
            return min(demand, key=fifo_key)
        if link is not Link.SSD_READ:
            return None
        ahead = [v for v in candidates if v.queue_position is not None and v.queue_position < self.window]
        return min(ahead, key=lambda v: (v.queue_position, v.rid)) if ahead else None

    def describe(self) -> dict:
        return {**super().describe(), "window": self.window}
