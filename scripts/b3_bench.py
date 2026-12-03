#!/usr/bin/env python3
"""Mode B measurements for docs/B3_JOINT_OPTIMIZATION.md (environment B or
any CUDA machine with torch and Transformers; nothing is downloaded).

Commands:
  env       versions and device
  link      pinned H2D / D2H / duplex copy bandwidth
  point     one configuration, in this process (prints or writes one JSON)
  sweep     every point of a phase of a TOML config, each in its own process
  capacity  largest prompt length that completes, per method of a phase
  fit       fit the planner's models to calibration results and a link file
  plan      the adaptive choice for prompts and budgets, and the evaluation
            points (written as a TOML phase to measure with sweep)
  check     predicted vs measured time and peak memory for B2/B3 results
  cost      per decode step copies, copy size, events, host and stall time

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
    python scripts/b3_bench.py fit --results results/local/b3_calibration.jsonl \\
        --link results/local/b3_link.json --output results/local/b3_fit.json
    python scripts/b3_bench.py plan --fit results/local/b3_fit.json --budget-gib 12 \\
        --prompt 65536 131072 --emit results/local/b3_evaluation.toml
    python scripts/b3_bench.py check --fit results/local/b3_fit.json --results results/local/b3_baseline.jsonl
    python scripts/b3_bench.py cost --results results/local/b3_granularity.jsonl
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
    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                                  timeout=30, check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "src", "scripts", "configs") if commit else None
    info = dict(commit=commit or "unknown", worktree_dirty=bool(status) if status is not None else None,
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
            done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout)  # not the locale: GBK on Chinese Windows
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


def read_rows(paths: list[Path]) -> list[dict[str, Any]]:
    """Result rows of ``paths``, with compact-relay layouts expanded
    (``planner.expand_rows``)."""
    from proj21_hf.planner import expand_rows

    rows = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if "point" in row:  # skip capacity summaries
                    rows.append(row)
    return expand_rows(rows)


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(str(value), ensure_ascii=False)


def fit_command(args: argparse.Namespace) -> None:
    from proj21_hf.planner import calibrate, link_from

    rows = read_rows(args.results)
    link_data = json.loads(args.link.read_text(encoding="utf-8"))
    link_rows = link_data["link"]
    first = next(r for r in rows if r.get("outcome") == "ok" and r["runs"] and "layout" in r["runs"][0]
                 and r["runs"][0]["layout"].get("block_bytes"))
    duplex = dict(auto=None, full=True, half=False)[args.duplex]
    link_env = link_data.get("env") or {}
    for field in ("gpu", "torch", "cuda"):
        observed = (first.get("env") or {}).get(field)
        if observed and link_env.get(field) and observed != link_env[field]:
            raise ValueError(f"link and calibration disagree on {field}")
    calibration = calibrate(rows, link_from(link_rows, first["runs"][0]["layout"]["block_bytes"], duplex=duplex),
                            fragmentation=args.fragmentation)
    data = calibration.to_dict()
    data["manifest"] = manifest(None)
    data["inputs"] = [str(p) for p in args.results] + [str(args.link)]
    text = json.dumps(data, indent=1)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


def load_fit(path: Path) -> Any:
    from proj21_hf.planner import Calibration

    return Calibration.from_dict(json.loads(path.read_text(encoding="utf-8")))


def plan_command(args: argparse.Namespace) -> None:
    from proj21_hf.planner import decide, evaluation_points

    calibration = load_fit(args.fit)
    blocks = []
    for budget_gib in args.budget_gib:
        budget = int(budget_gib * GIB)
        for prompt in args.prompt:
            try:
                best, candidates = decide(calibration.geometry, prompt, args.new, calibration.memory(budget),
                                          calibration.workspace, calibration.compute, calibration.link,
                                          objective=args.objective, last_token_apart=calibration.last_token_apart)
            except ValueError as error:
                print(f"T={prompt} D={args.new} M={budget_gib} GiB: {error}")
                continue
            print(f"T={prompt} D={args.new} M={budget_gib} GiB: choose C={best.chunk} "
                  f"r={len(best.resident)} {list(best.resident)}")
            for c in candidates:
                t = c.timeline
                print(f"   C={c.chunk!s:>6} r={len(c.resident):>2} gpu {c.gpu_bytes / GIB:6.2f} GiB  "
                      f"TTFT {t.ttft:8.2f} s  TPOT {(t.tpot or 0) * 1e3:8.1f} ms  E2E {t.e2e:8.2f} s  "
                      f"wait {t.wait_prefill + t.wait_decode:8.2f} s")
            blocks += evaluation_points(calibration, prompt, args.new, budget, objective=args.objective)
    if args.emit:
        lines = ["# Generated by scripts/b3_bench.py plan from " + str(args.fit), "", "[defaults]"]
        # the measurement conditions of the calibration (dtype, SDPA kernel, device...) from --config,
        # then what the fit fixes; the budget comes with every point
        defaults = tomllib.loads(args.config.read_text(encoding="utf-8")).get("defaults", {})
        # TOML omits chunk for whole-prompt prefill; a calibration default would change that plan.
        defaults = {k: v for k, v in defaults.items() if k not in ("budget_gib", "budget_bytes", "new", "chunk", "single_gather")}
        defaults.update(model=args.model, block_tokens=calibration.geometry.block_tokens, repeats=args.repeats)
        lines += [f"{k} = {toml_value(v)}" for k, v in defaults.items()]
        lines += ["", "[phases.evaluation]", ""]
        for point in blocks:
            lines.append("[[phases.evaluation.points]]")
            lines += [f"{k} = {toml_value(v)}" for k, v in point.items() if v is not None]
            lines.append("")
        args.emit.parent.mkdir(parents=True, exist_ok=True)
        args.emit.write_text("\n".join(lines), encoding="utf-8")
        print(f"{len(blocks)} evaluation points written to {args.emit}")


def check_command(args: argparse.Namespace) -> None:
    from proj21_hf.planner import evaluate, spilled
    from proj21_hf.residency import Geometry

    calibration = load_fit(args.fit)
    errors: dict[str, list[float]] = {"ttft": [], "tpot": [], "e2e": [], "peak": []}
    for row in read_rows(args.results):
        point = row["point"]
        if row.get("outcome") != "ok" or point["method"] not in ("B2", "B3") or spilled(row):
            continue
        for run in row["runs"]:
            if spilled(run):
                continue
            info = run["layout"]
            if point.get("single_gather", False) != calibration.geometry.single_gather:
                raise ValueError("result and calibration use different gather modes")
            geometry = Geometry(calibration.geometry.layers, info["bytes_per_token"], point["block_tokens"],
                                single_gather=calibration.geometry.single_gather)
            memory = calibration.memory(point.get("budget_bytes") or 0)
            choice = evaluate(geometry, point["prompt"], point["new"], point["chunk"], info["resident"], memory,
                              calibration.workspace, calibration.compute, calibration.link,
                              last_token_apart=calibration.last_token_apart)
            t = choice.timeline
            pairs = dict(ttft=(t.ttft, run["ttft_seconds"]), tpot=(t.tpot, run["tpot_seconds"]),
                         e2e=(t.e2e, run["e2e_seconds"]),
                         peak=(choice.gpu_bytes, run.get("peak_allocated_bytes")))
            text = []
            for name, (predicted, measured) in pairs.items():
                if predicted and measured:
                    errors[name].append(predicted / measured - 1)
                    text.append(f"{name} {predicted / measured - 1:+6.1%}")
            print(f"{point['method']} T={point['prompt']} C={point['chunk']} r={len(info['resident'])}: "
                  + ", ".join(text))
    for name, values in errors.items():
        if values:
            worst = max(values, key=abs)
            mean = sum(abs(v) for v in values) / len(values)
            print(f"{name}: {len(values)} runs, mean |error| {mean:.1%}, worst {worst:+.1%}")


def cost_command(args: argparse.Namespace) -> None:
    """Per decode step cost of the tiered methods (bench.transfer_cost),
    median over a point's runs: is the time in the link or in the copies?"""
    import statistics

    names = ["copies", "mean_copy_bytes", "events", "host_seconds", "blocked_seconds", "submit_seconds",
             "stall_seconds", "tpot_seconds"]
    print("method model T C block r | copies/step mean_copy_MiB events/step host_ms blocked_ms submit_ms "
          "stall_ms tpot_ms")
    for row in read_rows(args.results):
        point = row["point"]
        runs = [r for r in row.get("runs", []) if r.get("decode_step")]
        if row.get("outcome") != "ok" or not runs:
            continue
        values = {}
        for name in names:
            got = [(r["tpot_seconds"] if name == "tpot_seconds" else r["decode_step"][name]) for r in runs]
            got = [g for g in got if g is not None]
            values[name] = statistics.median(got) if got else float("nan")
        print(f"{point['method']} {point['model']} {point['prompt']} {point['chunk']} {point['block_tokens']} "
              f"{len(runs[0]['layout']['resident'])} | {values['copies']:.0f} "
              f"{values['mean_copy_bytes'] / 2**20:.3f} {values['events']:.0f} "
              + " ".join(f"{values[n] * 1e3:.2f}" for n in names[3:])
              + (" SPILLED" if row.get("shared_usage_bytes_peak", 0) and row["shared_usage_bytes_peak"] > 2**28 else ""))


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
    one.add_argument("--checkpoint", help="local model snapshot directory named for its full revision")
    one.add_argument("--revision", help="40-character Git commit of the model and tokenizer")
    one.add_argument("--prompt-file", help="UTF-8 corpus for checkpoint mode (must contain at least --prompt tokens)")
    one.add_argument("--dtype", default="bfloat16")
    one.add_argument("--attn", default="sdpa")
    one.add_argument("--sdpa-backend", default="auto")
    one.add_argument("--seed", type=int, default=0)
    one.add_argument("--prompt", type=int)
    one.add_argument("--new", type=int, default=32)
    one.add_argument("--chunk", type=int)
    one.add_argument("--resident", default="")
    one.add_argument("--block-tokens", type=int, default=1024)
    one.add_argument("--budget-gib", type=float)
    one.add_argument("--device", default="cuda")
    one.add_argument("--repeats", type=int, default=1)
    one.add_argument("--layer-events", action="store_true")
    one.add_argument("--single-gather", action="store_true", help="gather directly into the final K and V on B0-B3")
    one.add_argument("--coalesce-h2d", action="store_true", help="group adjacent full-block copies on B2/B3")
    one.add_argument("--profile", action="store_true", help="compute stream stalls of the tiered cache")
    one.add_argument("--output", type=Path)
    for name in ("sweep", "capacity"):
        many = sub.add_parser(name)
        many.add_argument("--config", type=Path, default=ROOT / "configs" / "b3_bench.toml")
        many.add_argument("--phase", required=True)
        many.add_argument("--output", type=Path, required=True)
        many.add_argument("--timeout", type=float, default=3600.0, help="seconds per point")
    fit = sub.add_parser("fit")
    fit.add_argument("--results", type=Path, nargs="+", required=True, help="calibration JSONL files")
    fit.add_argument("--link", type=Path, required=True)
    fit.add_argument("--output", type=Path)
    fit.add_argument("--fragmentation", type=float, help="extra mask headroom factor from this device")
    fit.add_argument("--duplex", choices=["auto", "full", "half"], default="auto",
                     help="link model: auto decides from the link file's concurrent measurement")
    plan = sub.add_parser("plan")
    plan.add_argument("--fit", type=Path, required=True)
    plan.add_argument("--budget-gib", type=float, nargs="+", required=True)
    plan.add_argument("--prompt", type=int, nargs="+", required=True)
    plan.add_argument("--new", type=int, default=32)
    plan.add_argument("--objective", choices=["e2e", "ttft"], default="e2e")
    plan.add_argument("--model", default="qwen3-4b-2507", help="for the emitted points")
    plan.add_argument("--repeats", type=int, default=1, help="for the emitted points")
    plan.add_argument("--emit", type=Path, help="write the evaluation points as a TOML phase")
    plan.add_argument("--config", type=Path, default=ROOT / "configs" / "b3_bench.toml",
                      help="whose [defaults] the emitted points inherit (SDPA kernel, dtype, ...)")
    check = sub.add_parser("check")
    check.add_argument("--fit", type=Path, required=True)
    check.add_argument("--results", type=Path, nargs="+", required=True)
    cost = sub.add_parser("cost")
    cost.add_argument("--results", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    if args.command in ("fit", "plan", "check", "cost"):
        dict(fit=fit_command, plan=plan_command, check=check_command, cost=cost_command)[args.command](args)
        return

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
            point = point_from(dict(method=args.method, model=args.model, checkpoint=args.checkpoint,
                                    revision=args.revision, prompt_file=args.prompt_file,
                                    prompt=args.prompt, new=args.new, dtype=args.dtype, attn=args.attn,
                                    sdpa_backend=args.sdpa_backend, seed=args.seed,
                                    chunk=args.chunk, resident=args.resident, block_tokens=args.block_tokens,
                                    budget_gib=args.budget_gib, device=args.device, repeats=args.repeats,
                                    layer_events=args.layer_events, profile=args.profile, coalesce_h2d=args.coalesce_h2d,
                                    single_gather=args.single_gather))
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
