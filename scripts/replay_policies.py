#!/usr/bin/env python3
"""Full trace A/B logical replay under LRU, LFU and ARC (P1, DEVELOPMENT.md 6.4).

Serialized logical replay only: hit ratios are logical prefix-block reuse, not
GPU demand-ready hits, latency or bytes moved (section 6.2). The trace is
split by time into warmup / tune / test segments (configs/replay_policies.toml);
ratios are reported per segment, and the cache state carries over from one
segment to the next.

    python scripts/replay_policies.py --trace A --output results/local/replay_A.json
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from proj21_core.trace import TIER_NAMES, intern_prefix_keys, iter_trace, replay_tiers  # noqa: E402


def segment_of(timestamp: float, bounds: list[float]) -> int:
    for index, bound in enumerate(bounds):
        if timestamp < bound:
            return index
    return len(bounds)


def run(requests, keys, segment_index, segment_names, capacities, policy, admit_order, namespace):
    per = [dict(requests=0, blocks=0, reused=0, any_reuse=0, ssd_writes=0,
                **{name: 0 for name in TIER_NAMES}) for _ in segment_names]

    def hook(index, request, hit_tiers, ssd_writes):
        row = per[segment_index[index]]
        row["requests"] += 1
        row["blocks"] += len(keys[index])
        row["reused"] += len(hit_tiers)
        row["any_reuse"] += bool(hit_tiers)
        row["ssd_writes"] += ssd_writes
        for tier in hit_tiers:
            row[TIER_NAMES[tier]] += 1

    started = time.perf_counter()
    result = replay_tiers(requests, capacities, policy, namespace, keys=keys,
                          admit_order=admit_order, on_request=hook)
    elapsed = time.perf_counter() - started
    segments = {}
    for name, row in zip(segment_names, per):
        blocks = row["blocks"] or 1
        segments[name] = {
            **row,
            "prefix_reuse_ratio": row["reused"] / blocks,
            "request_reuse_ratio": row["any_reuse"] / (row["requests"] or 1),
            "tier_share_of_blocks": {t: row[t] / blocks for t in TIER_NAMES},
        }
    return {
        "policy": policy,
        "admit_order": admit_order,
        "capacities_in_logical_blocks": dict(zip(TIER_NAMES, capacities)),
        "segments": segments,
        "logical_cache_operations": result["logical_cache_operations"],
        "by_category_all_segments": result["by_category"],
        "by_turn_all_segments": result["by_turn"],
        "wall_seconds": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", choices=["A", "B"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "replay_policies.toml")
    parser.add_argument("--traces", type=Path, default=ROOT / "configs" / "traces.toml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    spec = tomllib.loads(args.traces.read_text(encoding="utf-8"))["traces"][args.trace]
    path = ROOT / "data" / "traces" / spec["path"]
    namespace = config["namespace"].format(trace=args.trace)

    requests = list(iter_trace(path, spec["block_tokens"]))
    bounds = config["segments"]["bounds_seconds"]
    names = config["segments"]["names"]
    segment_index = [segment_of(r.timestamp, bounds) for r in requests]
    started = time.perf_counter()
    keys = intern_prefix_keys(requests, namespace)
    intern_seconds = time.perf_counter() - started
    unique = 1 + max((max(k) for k in keys if len(k)), default=-1)

    runs = []
    for case in config["cases"]:
        for policy in case["policies"]:
            for capacities in case["capacities"]:
                for admit_order in case.get("admit_orders", ["prefix"]):
                    row = run(requests, keys, segment_index, names, tuple(capacities),
                              policy, admit_order, namespace)
                    row["case"] = case["name"]
                    runs.append(row)
                    test = row["segments"][names[-1]]
                    print(f"{args.trace} {case['name']:<12} {policy:<4} {admit_order:<12} {capacities} "
                          f"test reuse {test['prefix_reuse_ratio']:.4f} ({row['wall_seconds']}s)", flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    output = {
        "result_class": "logical replay (not simulation, not hardware measurement)",
        "trace": args.trace,
        "trace_file": spec["path"],
        "trace_sha256": spec["sha256"],
        "namespace": namespace,
        "requests": len(requests),
        "unique_prefix_chain_blocks": unique,
        "eligible_complete_input_blocks": sum(len(k) for k in keys),
        "segments": {"names": names, "bounds_seconds": bounds,
                     "requests": {n: segment_index.count(i) for i, n in enumerate(names)}},
        "intern_seconds": round(intern_seconds, 2),
        "runs": runs,
        "manifest": {
            "commit": commit,
            "config": str(args.config.relative_to(ROOT)),
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "command": " ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
