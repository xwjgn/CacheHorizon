#!/usr/bin/env python3
"""Run a cache-only replay. No framework or third-party package is required."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from proj21_core.trace import load_trace, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacities", type=int, nargs=3, default=[256, 1024, 4096],
                        metavar=("GPU_MODEL", "CPU_MODEL", "SSD_MODEL"))
    parser.add_argument("--namespace", default="qwen-traceA-layout-unverified")
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=Path)
    args = parser.parse_args()
    requests = load_trace(args.trace, args.block_tokens)
    if args.events:
        args.events.parent.mkdir(parents=True, exist_ok=True)
        with args.events.open("w", encoding="utf-8") as events:
            result = replay(requests, tuple(args.capacities), args.namespace,
                            args.block_tokens, args.warmup, events)
    else:
        result = replay(requests, tuple(args.capacities), args.namespace,
                        args.block_tokens, args.warmup)
    result["trace_file"] = args.trace.name
    result["trace_sha256"] = hashlib.sha256(args.trace.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "scope", "measured_requests", "eligible_complete_input_blocks",
        "reused_prefix_blocks", "prefix_reuse_ratio", "final_occupancy")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

