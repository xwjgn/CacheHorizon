"""Deadline and bandwidth-budget aware recovery (main research line, P1 round 2).

Research plan section 2.1 asks that the recovery decision account for the
shared SSD (read and write queues, buffer availability) and that prediction-
driven prefetch never exhaust demand I/O or staging. The first P1 round
(``deadline``) only ordered reads; the split between reads and write-back was
a fixed rule shared by every scheduler. ``deadline_bw`` keeps the
``deadline`` order among reads and adds the SSD bandwidth budget:

1. *Write-back yields to demand reads* (dispatched requests, which hold GPU
   blocks and stall), except when the write-back buffer is about to
   overflow: the backlog plus the write-back that dispatched requests will
   add when their prefill ends (the blocks their admission demoted, known at
   dispatch) reaches ``write_guard`` of the buffer. Then a demand read whose
   slack covers one write operation lets that write go first, because an
   overflow makes every scheduler write ahead of every read until the
   backlog is back under the limit.
2. *Prefetch only uses bandwidth the others leave*: once the backlog reaches
   ``prefetch_yield`` of the buffer, write-back goes before prefetch reads of
   queued requests.
3. *Prefetch budget*: a prefetch read starts only while staged prefetch data
   is below ``prefetch_budget`` of the caller's hard prefetch share (so the
   budget can be exceeded by at most one chunk), and requests predicted to
   dispatch later than ``horizon_s`` are not prefetched yet (as in round 1).

Only decision-time information is used: ``RecoveryView``, the SSD state the
caller reports and observed dispatch times. The hard limits (staging, the
prefetch share, the write-back buffer) stay in the caller and are the same
for every scheduler.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from .base import WRITE, RecoveryView, SsdChoice, SsdState
from .deadline import DeadlineScheduler

__all__ = ["BandwidthBudgetScheduler"]


def _finite_or_none(value: float) -> float | None:
    return None if math.isinf(value) else value


class BandwidthBudgetScheduler(DeadlineScheduler):
    name = "deadline_bw"

    def __init__(self, hopeless_s: float = 0.0, horizon_s: float = math.inf, rate_halflife: int = 32,
                 write_guard: float = 1.0, prefetch_yield: float = 1.0, prefetch_budget: float = 1.0,
                 writes: str = "reads_first") -> None:
        if writes != "reads_first":
            raise ValueError("deadline_bw arbitrates write-back itself (write_guard, prefetch_yield); "
                             "the static write policies are for the baselines")
        super().__init__(hopeless_s, horizon_s, rate_halflife)
        if not write_guard > 0:
            raise ValueError("write_guard must be > 0 (inf turns the guard off)")
        if not 0 < prefetch_yield <= 1 or not 0 < prefetch_budget <= 1:
            raise ValueError("prefetch_yield and prefetch_budget must be in (0, 1]")
        self.write_guard = write_guard
        self.prefetch_yield = prefetch_yield
        self.prefetch_budget = prefetch_budget

    def write_op_s(self, ssd: SsdState) -> float:
        est = self.bound_estimates
        bandwidth = est.ssd_write_bytes_per_s or est.ssd_read_bytes_per_s
        return est.ssd_op_latency_s + ssd.write_op_bytes / bandwidth

    def choose_ssd(self, candidates: Sequence[RecoveryView], ssd: SsdState, now: float) -> SsdChoice:
        backlog = ssd.write_backlog_bytes
        buffer = ssd.write_buffer_bytes
        demand = [v for v in candidates if v.dispatched]
        if demand:
            first = min(demand, key=lambda v: self.demand_key(v, now))
            overflow_ahead = backlog + ssd.write_inflow_bytes >= self.write_guard * buffer
            if backlog and overflow_ahead and self.demand_slack(first, now) > self.write_op_s(ssd):
                return WRITE
            return first
        if backlog and backlog >= self.prefetch_yield * buffer:
            return WRITE
        if ssd.prefetch_staged_bytes < self.prefetch_budget * ssd.prefetch_limit_bytes:
            chosen = self.pick_prefetch(candidates, now)
            if chosen is not None:
                return chosen
        return WRITE if backlog else None

    def describe(self) -> dict:
        return {**super().describe(), "write_guard": _finite_or_none(self.write_guard),
                "prefetch_yield": self.prefetch_yield, "prefetch_budget": self.prefetch_budget}
