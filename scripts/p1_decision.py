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
the method lowers P99 recovery wait by >= 10 % against the strongest
baseline at that point, while neither SLO goodput nor active-decode P95
latency is more than 5 % worse. Prefetch bytes and the other points are
reported alongside.

The method is the config's ``[gate] method`` scheduler (``deadline`` in the
first round, ``deadline_bw`` in the second). Every run of a baseline family
(any parameters, any write policy) competes for "strongest baseline"; runs
of other schedulers (e.g. the first-round ``deadline`` kept as a reference),
``bound:`` rows and ``ablation:`` rows (the method with one mechanism
changed) are reported only.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ("demand_first", "fixed_window", "edf")


def load(paths):
    rows = []
    for path in paths:
        rows += json.loads(Path(path).read_text(encoding="utf-8"))["results"]
    return rows


def load_config(config_path):
    return tomllib.loads(Path(config_path).read_text(encoding="utf-8"))


def gate_points(config_path):
    return {p["name"] for p in load_config(config_path)["working_points"] if p.get("gate")}


def gate_method(config_path):
    return load_config(config_path).get("gate", {}).get("method", "deadline")


def select(args):
    rows = load(args.files)
    gates = gate_points(args.config)
    base = {r["working_point"]: r["metrics"]["recovery_wait_s"]["p99"]
            for r in rows if r["label"] == "demand_first"}
    pressure = {wp: p99 for wp, p99 in base.items() if wp in gates}
    for wp, p99 in sorted(pressure.items()):
        flag = "OK" if p99 is not None and p99 >= 0.1 else "NO RECOVERY PRESSURE"
        shown = "n/a" if p99 is None else f"{p99:.4f} s"
        print(f"gate point {wp}: demand_first P99 recovery wait {shown}  {flag}")
    by_label = defaultdict(list)
    for r in rows:
        wp = r["working_point"]
        if wp not in gates or r["label"].startswith("bound:"):
            continue
        p99 = r["metrics"]["recovery_wait_s"]["p99"]
        if not base.get(wp) or p99 is None:
            continue  # no recovery at this point: nothing to compare
        by_label[r["label"]].append((p99 / base[wp], r["metrics"]["slo_attainment"] or 0.0, r["scheduler"]))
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
    method = gate_method(args.config)
    by_point = defaultdict(dict)
    bounds = defaultdict(dict)
    ablations = defaultdict(dict)
    for r in rows:
        if r["label"].startswith("bound:"):
            bounds[r["working_point"]][r["label"]] = r["metrics"]
        elif r["label"].startswith("ablation:"):
            ablations[r["working_point"]][r["label"]] = r["metrics"]
        else:
            by_point[r["working_point"]][r["label"]] = r
    report = {"points": {}, "method": method, "rule": __doc__.split("Gate")[1].strip()}
    passed = 0
    for wp, runs in sorted(by_point.items()):
        ours_label, = [label for label, r in runs.items() if r["scheduler"]["name"] == method]
        ours = runs[ours_label]["metrics"]
        baselines = [label for label, r in runs.items() if r["scheduler"]["name"] in BASELINES]
        entry = {"gate": wp in gates, "method_label": ours_label, "versus": {},
                 "metrics": {label: r["metrics"] for label, r in runs.items()}}
        def p99_of(label):
            value = runs[label]["metrics"]["recovery_wait_s"]["p99"]
            return math.inf if value is None else value

        strongest = min(baselines, key=p99_of)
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
        # A comparison that cannot be computed (no recovering requests, zero
        # goodput) is a failed point, never a pass.
        ok = (v["recovery_wait_p99_change_pct"] is not None and v["recovery_wait_p99_change_pct"] <= -10.0
              and v["slo_goodput_change_pct"] is not None and v["slo_goodput_change_pct"] >= -5.0
              and v["tpot_p95_change_pct"] is not None and v["tpot_p95_change_pct"] <= 5.0)
        entry["strongest_baseline"] = strongest
        entry["passes"] = ok
        entry["bounds"] = bounds.get(wp, {})
        entry["ablations"] = ablations.get(wp, {})
        best = runs[strongest]["metrics"]["recovery_wait_s"]["p99"]
        entry["references_p99_change_pct"] = {
            label: pct(m["recovery_wait_s"]["p99"], best)
            for label, m in {**entry["bounds"], **entry["ablations"]}.items()}
        passed += ok and wp in gates
        report["points"][wp] = entry
        def show(value, digits):
            return "n/a" if value is None else f"{value:+.{digits}f}%"

        print(f"{wp:<9} gate={wp in gates!s:<5} strongest={strongest:<24} "
              f"P99 rw {show(v['recovery_wait_p99_change_pct'], 1)}  "
              f"goodput {show(v['slo_goodput_change_pct'], 2)}  "
              f"TPOT95 {show(v['tpot_p95_change_pct'], 2)}  -> {'pass' if ok else 'fail'}")
        for label, change in entry["references_p99_change_pct"].items():
            print(f"{'':<9} {label:<48} P99 rw vs strongest {show(change, 1)}")
    report["gate_points_passed"] = passed
    report["decision_rule_met"] = passed >= 2
    print(f"method {method}: gate points passed: {passed} (need >= 2) -> {'GO' if passed >= 2 else 'NO-GO'}")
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
