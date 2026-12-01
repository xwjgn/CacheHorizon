#!/usr/bin/env python3
"""Mode B measurements for docs/B3_JOINT_OPTIMIZATION.md (environment B or
any CUDA machine with torch and Transformers; nothing is downloaded).

Commands:
  env       versions and device
  link      pinned H2D / D2H / duplex copy bandwidth
  point     one configuration, in this process (prints or writes one JSON)
  sweep     every point of a phase of a TOML config, each in its own process
  capacity  largest prompt length that completes, per method of a phase

Every result line carries a manifest (commit, dirty worktree, config hash,
command). Results go to results/local/ (not in Git) unless told otherwise.

    python scripts/b3_bench.py env
    python scripts/b3_bench.py link --output results/local/b3_link.json
    python scripts/b3_bench.py point --method B3 --model qwen3-0.6b --prompt 4096 --new 8 \\
        --chunk 1024 --resident spread:7
    python scripts/b3_bench.py sweep --config configs/b3_bench.toml --phase smoke \\
        --output results/local/b3_smoke.jsonl
    python scripts/b3_bench.py capacity --config configs/b3_bench.toml --phase capacity \\
        --output results/local/b3_capacity.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

GIB = 1 << 30


def manifest(config_path: Path | None) -> dict[str, Any]:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    info = dict(commit=git("rev-parse", "HEAD") or "unknown",
                worktree_dirty=bool(git("status", "--porcelain", "src", "scripts", "configs")),
                command=" ".join([Path(sys.argv[0]).name] + sys.argv[1:]),
                time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if config_path is not None:
        info.update(config=str(config_path), config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())
    return info


def point_from(entry: dict[str, Any]) -> Any:
    from proj21_hf.bench import Point

    fields = {f.name for f in dataclasses.fields(Point)}
    values = {k: v for k, v in entry.items() if k in fields}
    if "budget_gib" in entry and entry["budget_gib"] is not None:
        values["budget_bytes"] = int(float(entry["budget_gib"]) * GIB)
    return Point(**values)


def expand(phase: dict[str, Any], defaults: dict[str, Any]) -> list[dict[str, Any]]:
    """Cartesian product of list-valued fields of each ``[[phase.points]]``."""
    entries = []
    for block in phase["points"]:
        merged = {**defaults, **{k: v for k, v in phase.items() if k != "points"}, **block}
        keys = [k for k, v in merged.items() if isinstance(v, list)]
        for combo in itertools.product(*(merged[k] for k in keys)):
            entries.append({**merged, **dict(zip(keys, combo))})
    return entries


def run_child(point: Any, timeout: float | None) -> dict[str, Any]:
    """Run one point in a fresh process; its OOM or crash stays there."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "result.json"
        command = [sys.executable, str(Path(__file__).resolve()), "point",
                   "--point-json", json.dumps(dataclasses.asdict(point)), "--output", str(out)]
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return dict(point=dataclasses.asdict(point), outcome="timeout", runs=[])
        if out.exists():
            return json.loads(out.read_text(encoding="utf-8"))
        return dict(point=dataclasses.asdict(point), outcome="crash", runs=[], returncode=done.returncode,
                    stderr=done.stderr[-4000:])


def append(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def summary(row: dict[str, Any]) -> str:
    p = row["point"]
    head = f"{p['method']:>9} {p['model']} T={p['prompt']} D={p['new']} C={p['chunk']} R={p['resident'] or '-'}"
    if row.get("outcome") != "ok":
        return f"{head}: {row.get('outcome')} {row.get('error', '')[:120]}"
    run = row["runs"][-1]
    peak = run.get("peak_allocated_bytes")
    peak_text = f" peak {peak / GIB:.2f} GiB" if peak else ""
    tpot = run["tpot_seconds"]
    return (f"{head}: TTFT {run['ttft_seconds']:.3f} s, TPOT {tpot * 1e3 if tpot else float('nan'):.1f} ms,"
            f" e2e {run['e2e_seconds']:.3f} s{peak_text}")


def load_phase(path: Path, name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    return config.get("defaults", {}), config["phases"][name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env")
    link = sub.add_parser("link")
    link.add_argument("--output", type=Path)
    one = sub.add_parser("point")
    one.add_argument("--point-json", help="a whole Point as JSON (used by sweep and capacity)")
    one.add_argument("--method")
    one.add_argument("--model", default="qwen3-0.6b")
    one.add_argument("--prompt", type=int)
    one.add_argument("--new", type=int, default=32)
    one.add_argument("--chunk", type=int)
    one.add_argument("--resident", default="")
    one.add_argument("--block-tokens", type=int, default=1024)
    one.add_argument("--budget-gib", type=float)
    one.add_argument("--device", default="cuda")
    one.add_argument("--repeats", type=int, default=1)
    one.add_argument("--layer-events", action="store_true")
    one.add_argument("--output", type=Path)
    for name in ("sweep", "capacity"):
        many = sub.add_parser(name)
        many.add_argument("--config", type=Path, default=ROOT / "configs" / "b3_bench.toml")
        many.add_argument("--phase", required=True)
        many.add_argument("--output", type=Path, required=True)
        many.add_argument("--timeout", type=float, default=3600.0, help="seconds per point")
    args = parser.parse_args()

    if args.command == "env":
        from proj21_hf.bench import environment

        print(json.dumps(environment(), indent=1))
    elif args.command == "link":
        from proj21_hf.bench import environment, link_bandwidth

        row = dict(env=environment(), link=link_bandwidth(), manifest=manifest(None))
        text = json.dumps(row, indent=1)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.command == "point":
        from proj21_hf.bench import Point, run_point

        if args.point_json:
            point = Point(**json.loads(args.point_json))
        else:
            point = point_from(dict(method=args.method, model=args.model, prompt=args.prompt, new=args.new,
                                    chunk=args.chunk, resident=args.resident, block_tokens=args.block_tokens,
                                    budget_gib=args.budget_gib, device=args.device, repeats=args.repeats,
                                    layer_events=args.layer_events))
        row = run_point(point)
        text = json.dumps(row)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
    elif args.command == "sweep":
        defaults, phase = load_phase(args.config, args.phase)
        info = manifest(args.config)
        for entry in expand(phase, defaults):
            row = run_child(point_from(entry), args.timeout)
            row.update(phase=args.phase, manifest=info)
            append(args.output, row)
            print(summary(row), flush=True)
    else:  # capacity
        from proj21_hf.bench import search_capacity

        defaults, phase = load_phase(args.config, args.phase)
        info = manifest(args.config)
        ladder_keys = ("start", "step", "limit", "refine")
        for entry in expand(phase, defaults):
            settings = {k: entry.pop(k) for k in ladder_keys if k in entry}
            entry["prompt"] = settings["start"]

            def probe(length: int, entry: dict[str, Any] = entry) -> str:
                row = run_child(point_from({**entry, "prompt": length, "repeats": 1}), args.timeout)
                row.update(phase=args.phase, manifest=info, probe=True)
                append(args.output, row)
                print(summary(row), flush=True)
                return str(row.get("outcome"))

            ladder = search_capacity(probe, settings["start"], settings["step"], settings["limit"],
                                     settings.get("refine"))
            capacity: dict[str, Any] = dict(point=dataclasses.asdict(point_from(entry)), verified=ladder.verified,
                                            failed=ladder.failed, probes=ladder.probes)
            capacity.update(settings)
            row = dict(phase=args.phase, manifest=info, capacity=capacity)
            append(args.output, row)
            print(f"capacity {entry['method']} C={entry.get('chunk')} R={entry.get('resident') or '-'}: "
                  f"verified {ladder.verified}, first failure {ladder.failed}", flush=True)


if __name__ == "__main__":
    main()
