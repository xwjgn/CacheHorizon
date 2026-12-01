"""Deadline and bandwidth-budget aware recovery (main research line, P1 minimal).

Research plan section 2.1, minimal version for the P1 simulation. It uses
only decision-time information (``RecoveryView`` plus observed dispatch
times), never output lengths or future arrivals.

1. Dispatched requests first. They hold GPU blocks and are stalled until
   their KV arrives, so prefetch never takes a link from them (prefetch may
   not exhaust demand I/O; the staging share for prefetch is a hard limit
   enforced by the caller).
2. Dispatched requests: least slack first, where
   ``slack = due - now - remaining_recovery - prefill`` and the remaining
   recovery time is estimated from the bytes still to move and the link
   throughput estimates. Requests whose slack is below ``-hopeless_s`` can no
   longer meet their deadline; they go after every request that still can
   (avoids EDF's domino effect) but keep their order among themselves, so
   they are not starved.
3. Queued requests (SSD prefetch only): their KV is consumed when they are
   dispatched, so the deadline that matters is the predicted dispatch time,
   ``now + queue_position / dispatch_rate``, with the dispatch rate an
   exponentially weighted estimate of past dispatches (queue order until
   there is an estimate). Least prefetch slack
   first (predicted dispatch minus remaining SSD time), so a large request
   further back can start before a small one in front. Requests whose
   predicted dispatch is more than ``horizon_s`` away are not prefetched yet
   (their data would only occupy staging memory).

Not in this minimal version (later P1/P3 steps): recomputing instead of
loading, partial-prefix loads, per-link in-flight budgets on a real queue
depth, and GPU-side retention. Placement stays fixed in the first round.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from .base import Link, RecoveryScheduler, RecoveryView

__all__ = ["DeadlineScheduler"]


class DeadlineScheduler(RecoveryScheduler):
    name = "deadline"

    def __init__(self, hopeless_s: float = 0.0, horizon_s: float = math.inf,
                 rate_halflife: int = 32, writes: str = "reads_first") -> None:
        super().__init__(writes)
        if hopeless_s < 0 or horizon_s <= 0 or rate_halflife <= 0:
            raise ValueError("hopeless_s >= 0, horizon_s > 0 and rate_halflife > 0 required")
        self.hopeless_s = hopeless_s
        self.horizon_s = horizon_s
        self._alpha = 1 - 0.5 ** (1 / rate_halflife)
        self._last_dispatch: float | None = None
        self._gap: float | None = None  # EWMA of the time between dispatches

    def on_dispatch(self, view: RecoveryView, now: float) -> None:
        if self._last_dispatch is not None:
            gap = now - self._last_dispatch
            self._gap = gap if self._gap is None else self._gap + self._alpha * (gap - self._gap)
        self._last_dispatch = now

    def _recovery_s(self, view: RecoveryView) -> float:
        est = self.bound_estimates
        return (view.ssd_unread_bytes / est.ssd_read_bytes_per_s
                + view.not_on_gpu_bytes / est.h2d_bytes_per_s)

    def demand_slack(self, view: RecoveryView, now: float) -> float:
        prefill = view.prefill_tokens / self.bound_estimates.prefill_tokens_per_s
        return view.due - now - self._recovery_s(view) - prefill

    def predicted_dispatch(self, view: RecoveryView, now: float) -> float | None:
        """``None`` until two dispatches have given a rate estimate, and
        for a request that is no longer queued."""
        if self._gap is None or view.queue_position is None:
            return None
        return now + view.queue_position * self._gap

    def demand_key(self, view: RecoveryView, now: float) -> tuple:
        """Order of dispatched requests: least slack first, hopeless last."""
        slack = self.demand_slack(view, now)
        hopeless = slack < -self.hopeless_s
        # Hopeless requests keep FIFO order among themselves.
        return (hopeless, view.dispatch_time if hopeless else slack, view.rid)

    def pick(self, link: Link, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        demand = [v for v in candidates if v.dispatched]
        if demand:
            return min(demand, key=lambda v: self.demand_key(v, now))
        if link is not Link.SSD_READ:
            return None
        return self.pick_prefetch(candidates, now)

    def pick_prefetch(self, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        """Queued candidates only: least prefetch slack within the horizon."""
        if self._gap is None:
            # No dispatch rate yet: prefetch in queue order.
            return min(candidates, key=lambda v: (v.queue_position, v.rid))
        best: RecoveryView | None = None
        best_key: tuple[float, int] | None = None
        ssd_bw = self.bound_estimates.ssd_read_bytes_per_s
        for v in candidates:
            eta = self.predicted_dispatch(v, now)
            if eta is None or eta - now > self.horizon_s:
                continue
            key = (eta - now - v.ssd_unread_bytes / ssd_bw, v.rid)
            if best_key is None or key < best_key:
                best, best_key = v, key
        return best

    def describe(self) -> dict:
        return {**super().describe(), "hopeless_s": self.hopeless_s,
                "horizon_s": None if math.isinf(self.horizon_s) else self.horizon_s}
