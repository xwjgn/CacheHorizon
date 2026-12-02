#!/usr/bin/env python3
"""P1 discrete-event simulation: fixed placement, swap only the recovery scheduler.

Steps for one trace:

1. Logical replay of the whole trace with the placement policy and
   capacities of configs/sim_p1.toml (LRU by default). For every request it
   records where each reused prefix block was (GPU/CPU/SSD) at its arrival
   and how many blocks its admission wrote to the SSD tier. That placement is
   fixed for every scheduler.
2. Cut a time window (tune or test segment, plus a warm-up lead-in whose
   requests are simulated but not measured), scale arrivals by the working
   point's rate factor, and simulate each scheduler on it.

Modes:
  explore  -- demand_first only, over a list of rate factors (load finding)
  tune     -- every scheduler configuration of the tuning grid, tune segment
  test     -- the frozen scheduler configurations, test segment

The first round uses configs/sim_p1.toml, the second (SSD bandwidth budget)
configs/sim_p1_r2.toml; pass it with --config.

    python scripts/run_sim.py tune --trace A --output results/local/sim_tune_A.json
"""

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from proj21_core.scheduling import make_scheduler  # noqa: E402
from proj21_core.sim import HardwareProfile, SimRequest, SloSpec, simulate, summarize  # noqa: E402
from proj21_core.trace import intern_prefix_keys, iter_workload, replay_tiers  # noqa: E402


def runs_of(tiers: list[int]) -> tuple[tuple[int, int], ...]:
    out: list[list[int]] = []
    for tier in tiers:
        if out and out[-1][0] == tier:
            out[-1][1] += 1
        else:
            out.append([tier, 1])
    return tuple((t, n) for t, n in out)


def build_placement(trace: str, config: dict) -> tuple[list[dict], dict]:
    """Run the fixed-placement replay once; cached under results/local/."""
    spec = tomllib.loads((ROOT / "configs" / "traces.toml").read_text(encoding="utf-8"))["traces"][trace]
    placement = config["placement"]
    namespace = placement["namespace"].format(trace=trace)
    # The key covers the data, the placement config and the replay code, so a
    # change to trace.py, identity.py or a policy rebuilds the placement.
    code = hashlib.sha256()
    core = ROOT / "src" / "proj21_core"
    for source in [core / "trace.py", core / "identity.py", *sorted((core / "policy").glob("*.py"))]:
        code.update(source.read_bytes())
    fingerprint = [spec["sha256"], spec["block_tokens"], placement, code.hexdigest()]
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[:16]
    cache = ROOT / "results" / "local" / f"placement_{trace}_{key}.json"
    if cache.exists():
        data = json.loads(cache.read_text(encoding="utf-8"))
        return data["rows"], data["meta"]
    path = ROOT / "data" / "traces" / spec["path"]
    pairs = list(iter_workload(path, spec["block_tokens"]))
    requests = [r for r, _ in pairs]
    keys = intern_prefix_keys(requests, namespace)
    rows: list[dict] = []

    def hook(index, request, hit_tiers, ssd_writes):
        rows.append({
            "ts": request.timestamp, "input": request.input_length, "output": pairs[index][1],
            "category": request.category, "segments": runs_of(hit_tiers), "ssd_writes": ssd_writes,
        })

    result = replay_tiers(requests, tuple(placement["capacities"]), placement["policy"], namespace,
                          keys=keys, admit_order=placement["admit_order"], on_request=hook)
    meta = {"trace": trace, "trace_sha256": spec["sha256"], "placement": placement,
            "replay_code_sha256": code.hexdigest(),
            "replay_prefix_reuse_ratio": result["prefix_reuse_ratio"],
            "replay_hit_sources": result["prefix_hit_sources"]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"meta": meta, "rows": rows}), encoding="utf-8")
    return rows, meta


def window_requests(rows: list[dict], start: float, end: float, lead_in: float,
                    rate_factor: float) -> tuple[list[SimRequest], float, float]:
    """Requests of [start - lead_in, end) with arrivals divided by rate_factor."""
    origin = start - lead_in
    out = []
    for rid, row in enumerate(rows):
        ts = row["ts"]
        if ts < origin or ts >= end:
            continue
        out.append(SimRequest(
            rid=rid, arrival=(ts - origin) / rate_factor, input_tokens=max(1, row["input"]),
            output_tokens=row["output"], segments=tuple(tuple(s) for s in row["segments"]),
            ssd_write_blocks=row["ssd_writes"], category=row["category"]))
    return out, lead_in / rate_factor, (end - origin) / rate_factor


def hardware_for(config: dict, point: dict) -> HardwareProfile:
    params = dict(config.get("hardware", {}))
    params.update(point.get("hardware", {}))
    return HardwareProfile().with_overrides(**params)


def run_point(rows, point, config, segment, schedulers, rate_factor=None, verbose=True):
    hw = hardware_for(config, point)
    slo = SloSpec(**config.get("slo", {}))
    start, end = config["segments"][segment]
    factor = rate_factor if rate_factor is not None else point["rate_factor"]
    requests, m_from, m_to = window_requests(rows, start, end, config["segments"]["lead_in_s"], factor)
    out = []
    for sched in schedulers:
        scheduler = make_scheduler(sched["name"], **sched.get("params", {}))
        run_hw = hw
        if "hardware" in sched:
            # Bounds such as "instant I/O": the same point with links overridden.
            run_hw = hw.with_overrides(**sched["hardware"])
        started = time.perf_counter()
        result = simulate(requests, scheduler, run_hw, slo)
        metrics = summarize(result, slo, m_from, m_to, run_hw.kv_capacity_tokens)
        wall = time.perf_counter() - started
        row = {"working_point": point["name"], "segment": segment, "rate_factor": factor,
               "scheduler": scheduler.describe(), "label": sched.get("label", sched["name"]),
               "metrics": metrics, "wall_seconds": round(wall, 1)}
        out.append(row)
        if verbose:
            rw = metrics["recovery_wait_s"]
            print(f"{point['name']:<8} {segment:<5} rf={factor:<5} {row['label']:<22} "
                  f"rw_p99={rw['p99'] if rw['p99'] is None else round(rw['p99'], 4)} "
                  f"rw_mean={rw['mean'] if rw['mean'] is None else round(rw['mean'], 4)} "
                  f"ttft_p99={metrics['ttft_s']['p99']:.3f} slo={metrics['slo_attainment']:.4f} "
                  f"tpot95={metrics['tpot_token_p95_s']:.4f} kv={metrics['utilization']['kv_occupancy']:.2f} "
                  f"dbatch={metrics['utilization']['mean_decode_batch']:.1f} "
                  f"ssd_r={metrics['utilization']['ssd_read']:.2f} ssd_w={metrics['utilization']['ssd_write']:.2f} "
                  f"({wall:.0f}s)", flush=True)
    return out, {"hardware": hw.as_dict(), "slo": slo.as_dict(), "requests_simulated": len(requests),
                 "measure_window_sim_s": [m_from, m_to]}


def expand_grid(entries: list[dict]) -> list[dict]:
    """One configuration per point of each entry's grid (cartesian product).

    Labels name the grid values in grid order, e.g. ``fixed_window[window=4]``
    or ``edf[writes=share:0.5]``; fixed ``params`` are not repeated. An
    explicit ``label`` takes the name's place in front of the brackets, so a
    ``bound:``/``ablation:`` prefix survives (``ablation:x[write_guard=0.5]``).
    """
    out = []
    for entry in entries:
        grid = entry.get("grid")
        if not grid:
            out.append(entry)
            continue
        names = list(grid)
        for values in itertools.product(*(grid[n] for n in names)):
            item = copy.deepcopy(entry)
            item.pop("grid")
            item.setdefault("params", {}).update(zip(names, values))
            item["label"] = (f"{entry.get('label', entry['name'])}"
                             f"[{','.join(f'{n}={v}' for n, v in zip(names, values))}]")
            out.append(item)
    return out


def repo_path(path: Path) -> str:
    """``path`` relative to the repository when it lies inside (with forward
    slashes on every OS, so manifests compare across machines), else absolute."""
    path = path.resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["explore", "tune", "test"])
    parser.add_argument("--trace", choices=["A", "B"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "sim_p1.toml")
    parser.add_argument("--points", nargs="*", help="working point names (default: all for the trace)")
    parser.add_argument("--rate-factors", type=float, nargs="*", help="explore mode")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_name = repo_path(args.config)  # for the manifest; computed before hours of simulation
    config_bytes = args.config.read_bytes()
    config = tomllib.loads(config_bytes.decode("utf-8"))
    rows, meta = build_placement(args.trace, config)
    points = [p for p in config["working_points"] if p["trace"] == args.trace
              and (not args.points or p["name"] in args.points)]
    results, contexts = [], {}
    for point in points:
        if args.mode == "explore":
            for factor in args.rate_factors or [point["rate_factor"]]:
                res, ctx = run_point(rows, point, config, "tune", [{"name": "demand_first"}], factor)
                results += res
                contexts[f"{point['name']}@{factor}"] = ctx
        else:
            segment = "tune" if args.mode == "tune" else "test"
            entries = config["tune"]["schedulers"] if args.mode == "tune" else config["test"]["schedulers"]
            res, ctx = run_point(rows, point, config, segment, expand_grid(entries))
            results += res
            contexts[point["name"]] = ctx
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "configs", "scripts"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    output = {
        "result_class": "discrete-event simulation with assumed hardware parameters (not hardware measurement)",
        "mode": args.mode,
        "trace": args.trace,
        "placement": meta,
        "contexts": contexts,
        "hardware_sources": HardwareProfile.SOURCES,
        "results": results,
        "manifest": {
            "commit": commit, "worktree_dirty": dirty,
            "config": config_name,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "python": platform.python_version(), "platform": platform.platform(),
            "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
            "seed": "none (deterministic, no random draws)",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
