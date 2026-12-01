#!/usr/bin/env python3
"""Where the P99 recovery wait comes from (P1 round 2; tune segment by default).

For one scheduler configuration and every gate point, simulate the segment
and split each recovery's ``[dispatch, ready]`` by what the SSD was doing:
reading this request, reading for other dispatched requests, prefetching for
queued ones, or writing back. Two groups of requests are reported:

* ``band`` -- recovery wait between the P98.5 and P99.5 values: the requests
  that set the P99 itself;
* ``tail`` -- at or above the P99 value: the extreme tail, which can be
  dominated by a few outliers (e.g. requests queued for minutes).

Also reports two what-ifs that no recovery order can reach:

* hybrid recompute (Cake-style): the GPU recomputes part of the SSD-resident
  prefix while the SSD loads the rest; with both links to itself a request's
  SSD part takes ``l / (l + c)`` of its load time (``l`` SSD tokens/s, ``c``
  prefill tokens/s);
* CPU placement: every reused block in host memory, H2D only.

    python scripts/p1_tail_analysis.py --config configs/sim_p1_r2.toml --output results/.../tail_tune.json
"""

import argparse
import bisect
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from proj21_core.scheduling import make_scheduler  # noqa: E402
from proj21_core.sim import SloSpec, percentile  # noqa: E402
from proj21_core.sim import engine  # noqa: E402
import run_sim  # noqa: E402


class TracedSimulator(engine.Simulator):
    """Records every SSD operation: (start, end, kind, rid, for a dispatched request)."""

    def run(self):
        self.ops = []
        return super().run()

    def _push(self, when, kind, data=None):
        if kind == engine._SSD_DONE:
            if data is None:
                self.ops.append((self.now, when, "write", -1, False))
            else:
                state, _ = data
                self.ops.append((self.now, when, "read", state.req.rid, state.view.dispatched))
        super()._push(when, kind, data)


def describe_group(group, ops, starts):
    """Means over ``group`` and its SSD time split (seconds per request)."""
    split = defaultdict(float)
    for r in group:
        i = max(0, bisect.bisect_left(starts, r.dispatch) - 1)
        while i < len(ops) and ops[i][0] < r.ready:
            s, e, kind, rid, demand = ops[i]
            overlap = min(e, r.ready) - max(s, r.dispatch)
            if overlap > 0:
                key = ("write" if kind == "write" else "own_read" if rid == r.rid
                       else "other_demand_read" if demand else "other_prefetch_read")
                split[key] += overlap
            i += 1
    n = len(group)
    wait = sum(r.recovery_wait for r in group)
    queue = [r.dispatch - r.arrival for r in group]
    ssd_bytes = sum(r.ssd_bytes for r in group)
    return {
        "requests": n,
        "mean_recovery_wait_s": wait / n,
        "mean_queue_wait_s": sum(queue) / n,
        "median_queue_wait_s": percentile(queue, 50),
        "queued_share": sum(q > 0 for q in queue) / n,
        "mean_ssd_bytes": ssd_bytes / n,
        "mean_cpu_bytes": sum(r.cpu_bytes for r in group) / n,
        "prefetched_share": sum(r.prefetched_bytes for r in group) / ssd_bytes if ssd_bytes else 0.0,
        # Seconds of each request's recovery during which the SSD did X, and
        # the shares of the recovery wait.
        "ssd_seconds_mean": {k: v / n for k, v in sorted(split.items())},
        "ssd_idle_or_h2d_seconds_mean": (wait - sum(split.values())) / n,
        "wait_share": {k: v / wait for k, v in sorted(split.items())} if wait else {},
    }


def analyse(point, config, rows, segment, sched):
    hw = run_sim.hardware_for(config, point)
    slo = SloSpec(**config["slo"])
    start, end = config["segments"][segment]
    requests, m_from, m_to = run_sim.window_requests(rows, start, end, config["segments"]["lead_in_s"],
                                                     point["rate_factor"])
    sim = TracedSimulator(requests, make_scheduler(sched["name"], **sched.get("params", {})), hw, slo)
    result = sim.run()
    ops = sorted(sim.ops)
    starts = [o[0] for o in ops]
    recs = [r for r in result.records if m_from <= r.arrival < m_to and r.needs_recovery]
    row = {"working_point": point["name"], "segment": segment, "scheduler": sched.get("label", sched["name"]),
           "requests_with_recovery": len(recs)}
    if not recs:
        return {**row, "p99_recovery_wait_s": None, "tail": None, "what_if": None}
    waits = [r.recovery_wait for r in recs]
    p99 = percentile(waits, 99)
    low, high = percentile(waits, 98.5), percentile(waits, 99.5)
    tail = [r for r in recs if r.recovery_wait >= p99]
    band = [r for r in recs if low <= r.recovery_wait <= high]
    load_tokens_s = hw.ssd_read_bytes_per_s / hw.kv_bytes_per_token
    hybrid = load_tokens_s / (load_tokens_s + hw.prefill_tokens_per_s)
    chunk_bytes = hw.chunk_blocks * hw.block_bytes
    return {
        **row, "p99_recovery_wait_s": p99,
        "p99_recovery_floor_s": percentile([r.recovery_floor for r in recs], 99),
        "band_p98_5_to_p99_5_s": [low, high],
        "band": describe_group(band, ops, starts),
        "tail": describe_group(tail, ops, starts),
        "what_if": {
            "hybrid_recompute_ssd_time_factor": hybrid,
            # Every reused block in host memory: one H2D operation per chunk
            # (a lower bound on the engine's count, which also splits chunks
            # where the prefix changes tier), at the H2D bandwidth.
            "cpu_placement_p99_s": percentile(
                [math.ceil((r.cpu_bytes + r.ssd_bytes) / chunk_bytes) * hw.h2d_op_latency_s
                 + (r.cpu_bytes + r.ssd_bytes) / hw.h2d_bytes_per_s for r in recs], 99),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_p1_r2.toml")
    parser.add_argument("--segment", choices=["tune", "test"], default="tune")
    parser.add_argument("--scheduler", default="edf")
    parser.add_argument("--params", default="{}", help="JSON scheduler parameters")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    sched = {"name": args.scheduler, "params": json.loads(args.params)}
    out = []
    for trace in ("A", "B"):
        rows, _ = run_sim.build_placement(trace, config)
        for point in config["working_points"]:
            if point["trace"] == trace and point.get("gate"):
                row = analyse(point, config, rows, args.segment, sched)
                out.append(row)
                if row["tail"] is None:
                    print(f"{row['working_point']:<9} no request needed recovery in this segment", flush=True)
                    continue
                print(f"{row['working_point']:<9} p99={row['p99_recovery_wait_s']:.3f} "
                      f"floor_p99={row['p99_recovery_floor_s']:.3f} "
                      f"hybrid_x={row['what_if']['hybrid_recompute_ssd_time_factor']:.2f} "
                      f"cpu_p99={row['what_if']['cpu_placement_p99_s']:.3f}", flush=True)
                for group in ("band", "tail"):
                    t = row[group]
                    print(f"  {group:<4} n={t['requests']} wait={t['mean_recovery_wait_s']:.3f}s "
                          f"queue mean={t['mean_queue_wait_s']:.2f}s median={t['median_queue_wait_s']:.2f}s "
                          f"queued={t['queued_share']:.0%} ssd={t['mean_ssd_bytes'] / 1e9:.2f}GB "
                          f"prefetched={t['prefetched_share']:.0%} "
                          f"share={ {k: round(v, 3) for k, v in t['wait_share'].items()} }", flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "configs", "scripts"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "result_class": "discrete-event simulation (assumed hardware)",
        "segment": args.segment, "scheduler": sched, "points": out,
        "manifest": {"commit": commit, "worktree_dirty": dirty,
                     "config": run_sim.repo_path(args.config),
                     "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:])},
    }, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
