"""Summary metrics of one simulation run (result class: simulation).

Definitions (DEVELOPMENT.md 7.1, research plan 2.2), all over the requests
that arrive inside the measurement window:

* recovery wait -- ``ready - dispatch`` of requests with CPU/SSD-resident
  reused blocks; the P1 gate uses its P99.
* TTFT -- ``first_token - arrival``.
* active decode latency -- inter-token time of every decode token produced
  inside the window (each iteration weighted by the tokens that saw it); the
  gate uses its P95.
* SLO goodput -- requests per second meeting both the TTFT target and the
  mean TPOT target, and that count as a share of measured requests.
* prefetch bytes -- SSD bytes read before the owning request was dispatched.
* output throughput -- output tokens produced inside the window (by any
  request) per second. ``arrived_output_tokens_per_s`` is the offered load
  instead: the output tokens of the requests that arrived in the window,
  whenever they were produced.
* KV space -- peak, overruns and recompute preemptions over the whole run
  (lead-in and drain included), from the simulator's counters.

Percentiles use the nearest-rank definition. These helpers are kept beside
the simulator for P1; ``proj21_core.metrics`` will take them over when the
shared metrics module exists, so replay, simulation and hardware runs use
one implementation (docs/ARCHITECTURE.md section 6).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math

from .engine import SimResult
from .model import SloSpec

__all__ = ["percentile", "weighted_percentile", "summarize"]


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile, ``q`` in [0, 100]; ``None`` for no values."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def weighted_percentile(samples: Iterable[tuple[float, int]], q: float) -> float | None:
    pairs = sorted((v, w) for v, w in samples if w > 0)
    total = sum(w for _, w in pairs)
    if total == 0:
        return None
    need = max(1, math.ceil(q / 100 * total))
    seen = 0
    for value, weight in pairs:
        seen += weight
        if seen >= need:
            return value
    return pairs[-1][0]


def _dist(values: Sequence[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(values),
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": max(values),
    }


def summarize(result: SimResult, slo: SloSpec, measure_from: float, measure_to: float,
              kv_capacity: int | None = None) -> dict:
    """Metrics over requests arriving in ``[measure_from, measure_to)``.

    Inter-token samples are not tagged by request; those of decode
    iterations that end inside the same window are used, so the lead-in and
    the drain after the last arrival do not count.
    """
    if measure_to <= measure_from:
        raise ValueError("empty measurement window")
    recs = [r for r in result.records if measure_from <= r.arrival < measure_to]
    recovering = [r for r in recs if r.needs_recovery]
    met = 0
    for r in recs:
        ttft_ok = r.ttft <= r.ttft_target
        tpot_ok = r.tpot_mean is None or r.tpot_mean <= slo.tpot_s
        met += ttft_ok and tpot_ok
    span = measure_to - measure_from
    c = result.counters
    tpot = [(duration, count) for end, duration, count in result.tpot_samples
            if measure_from <= end < measure_to]
    makespan = result.end_time or 1.0
    tokens = sum(r.output_tokens for r in recs)
    # Each token is either a first token or counted in one inter-token sample.
    produced = (sum(count for _, count in tpot)
                + sum(1 for r in result.records if measure_from <= r.first_token < measure_to))
    return {
        "requests": len(recs),
        "requests_with_recovery": len(recovering),
        "recovery_wait_s": _dist([r.recovery_wait for r in recovering]),
        "recovery_wait_ssd_s": _dist([r.recovery_wait for r in recovering if r.ssd_bytes]),
        # What ordering alone cannot remove (no prefetch), and what is left.
        "recovery_floor_s": _dist([r.recovery_floor for r in recovering]),
        "recovery_wait_over_floor_s": _dist([r.recovery_wait - r.recovery_floor for r in recovering]),
        "queue_wait_s": _dist([r.dispatch - r.arrival for r in recs]),
        "ttft_s": _dist([r.ttft for r in recs]),
        "tpot_token_p50_s": weighted_percentile(tpot, 50),
        "tpot_token_p95_s": weighted_percentile(tpot, 95),
        "tpot_token_p99_s": weighted_percentile(tpot, 99),
        "slo_met": met,
        "slo_attainment": met / len(recs) if recs else None,
        "slo_goodput_rps": met / span,
        "arrived_output_tokens_per_s": tokens / span,
        "output_throughput_tokens_per_s": produced / span,
        "e2e_s": _dist([r.finish - r.arrival for r in recs]),
        "recovered_bytes": sum(r.cpu_bytes + r.ssd_bytes for r in recs),
        "ssd_recovered_bytes": sum(r.ssd_bytes for r in recs),
        "prefetched_bytes": sum(r.prefetched_bytes for r in recs),
        # Busy shares over the whole run. "gpu" counts any iteration, even a
        # one-request decode, so "kv_occupancy" (time-weighted KV tokens held
        # by dispatched requests / capacity, over GPU-busy time) and the mean
        # decode batch say more about saturation.
        "utilization": {
            "ssd_read": c["ssd_read_busy_s"] / makespan,
            "ssd_write": c["ssd_write_busy_s"] / makespan,
            "h2d": c["h2d_busy_s"] / makespan,
            "gpu": c["gpu_busy_s"] / makespan,
            "kv_occupancy": (c["kv_token_seconds"] / c["gpu_busy_s"] / kv_capacity
                             if c["gpu_busy_s"] and kv_capacity else None),
            "mean_decode_batch": c["decode_tokens"] / c["iterations"] if c["iterations"] else None,
        },
        "kv": {
            "capacity_tokens": kv_capacity,
            "peak_tokens": c.get("kv_peak_tokens"),
            "overrun_episodes": c.get("kv_overrun_episodes"),
            "overrun_s": c.get("kv_overrun_s"),
            "overrun_mean_excess_tokens": (c["kv_overrun_token_s"] / c["kv_overrun_s"]
                                           if c.get("kv_overrun_s") else 0.0),
            "oversize_requests": c.get("oversize_requests"),
            "preemptions": c.get("preemptions"),
            # Requests of the window.
            "preempted_requests": sum(1 for r in recs if r.preemptions),
            "readmit_recovery_s": sum(r.readmit_recovery_s for r in recs),
        },
        "scheduler_us_per_call": (1e6 * c["scheduler_seconds"] / c["scheduler_calls"]
                                  if c["scheduler_calls"] else 0.0),
        "counters": c,
    }
