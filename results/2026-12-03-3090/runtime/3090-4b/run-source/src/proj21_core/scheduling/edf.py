"""Earliest deadline first over every pending recovery.

Each request's deadline is its first-token due time. EDF orders both links
by due time alone: no cost estimate, no distinction between dispatched
(stalled) requests and queued ones (prefetch), no demotion of requests that
can no longer make their deadline. It is the "uses a deadline" baseline the
main scheduler must beat, so that using deadlines by itself is not counted
as the contribution (research plan section 2.1).
"""

from __future__ import annotations

from collections.abc import Sequence

from .base import Link, RecoveryScheduler, RecoveryView

__all__ = ["EDFScheduler"]


class EDFScheduler(RecoveryScheduler):
    name = "edf"

    def pick(self, link: Link, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        return min(candidates, key=lambda v: (v.due, v.rid))
