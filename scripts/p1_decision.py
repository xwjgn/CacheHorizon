#!/usr/bin/env python3
"""Parameter selection (tune segment) and the P1 gate check (test segment).

    python scripts/p1_decision.py select results/.../tune_A.json results/.../tune_B.json
    python scripts/p1_decision.py gate results/.../test_A.json results/.../test_B.json --output gate.json

Selection rule (configs/sim_p1.toml, fixed before tuning): each scheduler
keeps one parameter value for every working point, the one with the lowest
mean over gate points of P99 recovery wait relative to demand_first; ties go
to higher mean SLO attainment.

Gate (research plan 2.2, internal screening threshold, not an official
score): on at least two pre-specified gate points with recovery pressure,
``deadline`` lowers P99 recovery wait by >= 10 % against the strongest
baseline at that point, while neither SLO goodput nor active-decode P95
latency is more than 5 % worse. Prefetch bytes and the other points are
reported alongside.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("demand_first", "fixed_window", "edf")


def load(paths):
    rows = []
    for path in paths:
        rows += json.loads(Path(path).read_text(encoding="utf-8"))["results"]
    return rows


def gate_points(config_path):
    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    return {p["name"] for p in config["working_points"] if p.get("gate")}


def select(args):
    rows = load(args.files)
    gates = gate_points(args.config)
    base = {r["working_point"]: r["metrics"]["recovery_wait_s"]["p99"]
            for r in rows if r["label"] == "demand_first"}
    pressure = {wp: p99 for wp, p99 in base.items() if wp in gates}
    for wp, p99 in sorted(pressure.items()):
        flag = "OK" if p99 is not None and p99 >= 0.1 else "NO RECOVERY PRESSURE"
        print(f"gate point {wp}: demand_first P99 recovery wait {p99:.4f} s  {flag}")
    by_label = defaultdict(list)
    for r in rows:
        if r["working_point"] in gates and not r["label"].startswith("bound:"):
            rel = r["metrics"]["recovery_wait_s"]["p99"] / base[r["working_point"]]
            by_label[r["label"]].append((rel, r["metrics"]["slo_attainment"], r["scheduler"]))
    families = defaultdict(list)
    for label, values in by_label.items():
        rel = sum(v[0] for v in values) / len(values)
        slo = sum(v[1] for v in values) / len(values)
        families[values[0][2]["name"]].append((rel, -slo, label, values[0][2]))
    chosen = {}
    for family, options in sorted(families.items()):
        options.sort(key=lambda o: (o[0], o[1]))
        for rel, neg_slo, label, desc in options:
            print(f"  {family:<13} {label:<28} mean rel P99 {rel:.4f}  mean SLO {-neg_slo:.4f}")
        chosen[family] = options[0][3]
        print(f"-> {family}: {options[0][2]}")
    print(json.dumps(chosen, indent=1))


def pct(new, old):
    return None if old in (None, 0) or new is None else 100.0 * (new - old) / old


def gate(args):
    rows = load(args.files)
    gates = gate_points(args.config)
    by_point = defaultdict(dict)
    bounds = defaultdict(dict)
    for r in rows:
        if r["label"].startswith("bound:"):
            bounds[r["working_point"]][r["label"]] = r["metrics"]
        else:
            by_point[r["working_point"]][r["label"]] = r
    report = {"points": {}, "rule": __doc__.split("Gate")[1].strip()}
    passed = 0
    for wp, runs in sorted(by_point.items()):
        ours_label, = [label for label, r in runs.items() if r["scheduler"]["name"] == "deadline"]
        ours = runs[ours_label]["metrics"]
        baselines = [label for label, r in runs.items() if r["scheduler"]["name"] in BASELINES]
        entry = {"gate": wp in gates, "deadline_label": ours_label, "versus": {},
                 "metrics": {label: r["metrics"] for label, r in runs.items()}}
        strongest = min(baselines, key=lambda b: runs[b]["metrics"]["recovery_wait_s"]["p99"])
        for b in baselines:
            m = runs[b]["metrics"]
            entry["versus"][b] = {
                "recovery_wait_p99_change_pct": pct(ours["recovery_wait_s"]["p99"], m["recovery_wait_s"]["p99"]),
                "recovery_wait_mean_change_pct": pct(ours["recovery_wait_s"]["mean"], m["recovery_wait_s"]["mean"]),
                "slo_goodput_change_pct": pct(ours["slo_goodput_rps"], m["slo_goodput_rps"]),
                "tpot_p95_change_pct": pct(ours["tpot_token_p95_s"], m["tpot_token_p95_s"]),
                "ttft_p99_change_pct": pct(ours["ttft_s"]["p99"], m["ttft_s"]["p99"]),
            }
        v = entry["versus"][strongest]
        ok = (v["recovery_wait_p99_change_pct"] <= -10.0
              and v["slo_goodput_change_pct"] >= -5.0 and v["tpot_p95_change_pct"] <= 5.0)
        entry["strongest_baseline"] = strongest
        entry["passes"] = ok
        entry["bounds"] = bounds.get(wp, {})
        passed += ok and wp in gates
        report["points"][wp] = entry
        print(f"{wp:<9} gate={wp in gates!s:<5} strongest={strongest:<24} "
              f"P99 rw {v['recovery_wait_p99_change_pct']:+.1f}%  goodput {v['slo_goodput_change_pct']:+.2f}%  "
              f"TPOT95 {v['tpot_p95_change_pct']:+.2f}%  -> {'pass' if ok else 'fail'}")
    report["gate_points_passed"] = passed
    report["decision_rule_met"] = passed >= 2
    print(f"gate points passed: {passed} (need >= 2) -> {'GO' if passed >= 2 else 'NO-GO'}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["select", "gate"])
    parser.add_argument("files", nargs="+")
    parser.add_argument("--config", default=str(ROOT / "configs" / "sim_p1.toml"))
    parser.add_argument("--output")
    args = parser.parse_args()
    (select if args.mode == "select" else gate)(args)


if __name__ == "__main__":
    main()
