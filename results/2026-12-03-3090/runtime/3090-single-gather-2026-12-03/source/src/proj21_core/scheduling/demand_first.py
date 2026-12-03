"""Demand first: load only for dispatched requests, in dispatch order.

The naive on-demand path: nothing moves before the GPU scheduler admits a
request, and admitted requests are served first come, first served on both
links. Baseline for "no prefetch, no deadline".
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import Link, RecoveryScheduler, RecoveryView

__all__ = ["DemandFirstScheduler"]


def fifo_key(view: RecoveryView) -> tuple:
    return (view.dispatch_time, view.rid)


class DemandFirstScheduler(RecoveryScheduler):
    name = "demand_first"

    def pick(self, link: Link, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        demand = [v for v in candidates if v.dispatched]
        return min(demand, key=fifo_key) if demand else None
