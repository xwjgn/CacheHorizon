#!/usr/bin/env python3
"""Where the P99 recovery wait comes from (P1 round 2; tune segment by default).

For one scheduler configuration and every gate point, simulate the segment,
take the requests at or above the P99 recovery wait and split each one's
``[dispatch, ready]`` by what the SSD was doing: reading this request, reading
for other dispatched requests, prefetching for queued ones, or writing back.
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
    p99 = percentile([r.recovery_wait for r in recs], 99)
    tail = [r for r in recs if r.recovery_wait >= p99]
    split = defaultdict(float)
    for r in tail:
        i = max(0, bisect.bisect_left(starts, r.dispatch) - 1)
        while i < len(ops) and ops[i][0] < r.ready:
            s, e, kind, rid, demand = ops[i]
            overlap = min(e, r.ready) - max(s, r.dispatch)
            if overlap > 0:
                key = ("write" if kind == "write" else "own_read" if rid == r.rid
                       else "other_demand_read" if demand else "other_prefetch_read")
                split[key] += overlap
            i += 1
    n = len(tail)
    load_tokens_s = hw.ssd_read_bytes_per_s / hw.kv_bytes_per_token
    hybrid = load_tokens_s / (load_tokens_s + hw.prefill_tokens_per_s)
    wait = sum(r.recovery_wait for r in tail)
    ssd_busy = sum(split.values())
    chunk_bytes = hw.chunk_blocks * hw.block_bytes
    return {
        **row, "p99_recovery_wait_s": p99,
        "p99_recovery_floor_s": percentile([r.recovery_floor for r in recs], 99),
        "tail": {
            "requests": n,
            "mean_recovery_wait_s": wait / n,
            "mean_queue_wait_s": sum(r.dispatch - r.arrival for r in tail) / n,
            "mean_ssd_bytes": sum(r.ssd_bytes for r in tail) / n,
            "mean_cpu_bytes": sum(r.cpu_bytes for r in tail) / n,
            "prefetched_share": (sum(r.prefetched_bytes for r in tail) / s) if (s := sum(r.ssd_bytes for r in tail)) else 0.0,
            # Seconds of each tail request's recovery during which the SSD did X.
            "ssd_seconds_mean": {k: v / n for k, v in sorted(split.items())},
            "ssd_idle_or_h2d_seconds_mean": (wait - ssd_busy) / n,
        },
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
                t = row["tail"]
                if t is None:
                    print(f"{row['working_point']:<9} no request needed recovery in this segment", flush=True)
                    continue
                print(f"{row['working_point']:<9} p99={row['p99_recovery_wait_s']:.3f} floor_p99={row['p99_recovery_floor_s']:.3f} "
                      f"tail n={t['requests']} wait={t['mean_recovery_wait_s']:.3f}s queue={t['mean_queue_wait_s']:.2f}s "
                      f"ssd={t['mean_ssd_bytes'] / 1e9:.2f}GB prefetched={t['prefetched_share']:.0%} "
                      f"ssd_s={ {k: round(v, 3) for k, v in t['ssd_seconds_mean'].items()} } "
                      f"hybrid_x={row['what_if']['hybrid_recompute_ssd_time_factor']:.2f} "
                      f"cpu_p99={row['what_if']['cpu_placement_p99_s']:.3f}", flush=True)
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
