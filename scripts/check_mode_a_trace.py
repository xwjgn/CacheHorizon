"""Validate matched HTTP trace trials and summarize application-observed streaming metrics."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def percentile(values, p):
    return sorted(values)[math.ceil(p * len(values)) - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "builtin", "tiered", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--require-match", action="store_true", help="return failure after reporting any mismatches"
    )
    args = parser.parse_args()
    reference = None
    workload_digest = None
    engine_conditions = None
    result = {}
    mismatches = {}
    unstable = {}
    for mode, root in (("native", args.native), ("builtin", args.builtin), ("tiered", args.tiered)):
        config = json.loads((root / "config.json").read_text())
        # Only the listen port and the offload plugin configuration may differ.
        argv = list(config["args"])
        for flag in ("--port", "--kv-transfer-config"):
            if flag in argv:
                offset = argv.index(flag)
                del argv[offset : offset + 2]
        conditions = (argv, config["speedup"], config["trace_sha256"], config.get("batch_invariant", False))
        if engine_conditions is None:
            engine_conditions = conditions
        assert conditions == engine_conditions, "model, engine, trace, or arrival conditions differ"
        actual_digest = hashlib.sha256((root / "workload.json").read_bytes()).hexdigest()
        assert config["workload_sha256"] == actual_digest
        if workload_digest is None:
            workload_digest = actual_digest
        assert actual_digest == workload_digest
        workload = json.loads((root / "workload.json").read_text())
        by_id = {w["row"]: w for w in workload}
        assert len({tuple(w["private"][:16]) for w in workload}) == len(workload)
        assert all(w["private"][16:] == w["shared"][16:] for w in workload)
        rows = read_rows(root / "requests.jsonl")
        assert len(rows) == 6 * len(workload)
        output = {}
        for row in rows:
            case, rep, idx = row["case"], row["repeat"], row["row"]
            w = by_id[idx]
            assert len(row["tokens"]) == w["output"]
            assert row["input_hash"] == hashlib.sha256(json.dumps(w[case]).encode()).hexdigest()
            output[(case, rep, idx)] = (row["input_hash"], row["tokens"])
        assert len(output) == len(rows)
        if reference is None:
            reference = output
        assert reference.keys() == output.keys()
        mismatches[mode] = []
        unstable[mode] = []
        for key, (prompt_hash, tokens) in output.items():
            expected_hash, expected_tokens = reference[key]
            assert expected_hash == prompt_hash
            if tokens != expected_tokens:
                first = next(i for i, (a, b) in enumerate(zip(tokens, expected_tokens)) if a != b)
                native_others = [reference[key[0], rep, key[2]][1] for rep in range(3)]
                mismatches[mode].append(
                    dict(
                        case=key[0],
                        repeat=key[1],
                        row=key[2],
                        first_different_generated_index=first,
                        reference_token=expected_tokens[first],
                        actual_token=tokens[first],
                        seen_in_another_native_repeat=(tokens in native_others),
                    )
                )
        for case in ("private", "shared"):
            for row_id in by_id:
                hashes = {tuple(output[case, rep, row_id][1]) for rep in range(3)}
                if len(hashes) > 1:
                    unstable[mode].append(dict(case=case, row=row_id, distinct_generations=len(hashes)))
        trials = json.loads((root / "summary.json").read_text())
        summary = {}
        for case in ("private", "shared"):
            group = [r for r in rows if r["case"] == case]
            observations = [r for r in trials if r["case"] == case]
            assert len(observations) == 3 and len(group) == len(workload) * 3
            predicted = [r["generated"] / r["elapsed_s"] for r in observations]
            assert all(math.isclose(s, r["out_tokens_per_s"]) for s, r in zip(predicted, observations))
            cached = sum(r["cached"] for r in group)
            if case == "private":
                assert cached == 0
            else:
                assert cached > 0
            concurrency = max(
                sum(
                    other["sent"] <= r["sent"] < other["received"]
                    for other in group
                    if other["repeat"] == r["repeat"]
                )
                for r in group
            )
            summary[case] = dict(
                requests=len(group),
                output_tokens=sum(len(r["tokens"]) for r in group),
                input_tokens=sum(r["input"] for r in group),
                cached_tokens=cached,
                cached_input_fraction=cached / sum(r["input"] for r in group),
                throughput_median=statistics.median(predicted),
                throughput_runs=predicted,
                ttft_p50_s=statistics.median(r["ttft"] for r in group),
                ttft_p95_s=percentile([r["ttft"] for r in group], 0.95),
                ttft_p99_s=percentile([r["ttft"] for r in group], 0.99),
                tpot_p50_s=statistics.median(r["tpot"] for r in group),
                tpot_p95_s=percentile([r["tpot"] for r in group], 0.95),
                tpot_p99_s=percentile([r["tpot"] for r in group], 0.99),
                max_outstanding=concurrency,
                maximum_dispatch_lag_s=max(r["dispatch_lag"] for r in group),
            )
            sensitivity = []
            for ttft_limit, tpot_limit in ((0.050, 0.020), (0.075, 0.025), (0.100, 0.030)):
                per_run = []
                for obs in observations:
                    accepted = [
                        r
                        for r in group
                        if r["repeat"] == obs["repeat"]
                        and r["ttft"] <= ttft_limit
                        and r["tpot"] <= tpot_limit
                    ]
                    elapsed = obs["elapsed_s"]
                    tokens = sum(len(r["tokens"]) for r in accepted)
                    per_run.append(
                        dict(
                            repeat=obs["repeat"],
                            elapsed_s=elapsed,
                            accepted=len(accepted),
                            tokens=tokens,
                            requests_per_s=len(accepted) / elapsed,
                            output_tokens_per_s=tokens / elapsed,
                        )
                    )
                sensitivity.append(
                    dict(
                        ttft_limit_s=ttft_limit,
                        tpot_limit_s=tpot_limit,
                        completed=len(group),
                        accepted=sum(r["accepted"] for r in per_run),
                        trials=per_run,
                        median_requests_per_s=statistics.median(r["requests_per_s"] for r in per_run),
                        median_output_tokens_per_s=statistics.median(
                            r["output_tokens_per_s"] for r in per_run
                        ),
                    )
                )
            summary[case]["posthoc_slo_sensitivity"] = sensitivity
        disk = root / "disk-events.jsonl"
        if disk.exists():
            jobs = read_rows(disk)
            assert all(r["error"] is None for r in jobs)
            for case in ("private", "shared"):
                ids = [r["response_id"] for r in rows if r["case"] == case and r.get("response_id")]
                hits = [r for r in jobs if r["op"] == "read" and any(r["request"].startswith(i) for i in ids)]
                summary[case]["disk_reads_by_request_id"] = len(hits)
                summary[case]["disk_read_bytes"] = sum(r["bytes"] for r in hits)
            summary["all_disk_jobs"] = dict(
                read_bytes=sum(r["bytes"] for r in jobs if r["op"] == "read"),
                write_bytes=sum(r["bytes"] for r in jobs if r["op"] == "write"),
            )
        result[mode] = summary
    for mode in ("builtin", "tiered"):
        for case in ("private", "shared"):
            result[mode][case]["throughput_change_vs_native_pct"] = 100 * (
                result[mode][case]["throughput_median"] / result["native"][case]["throughput_median"] - 1
            )
    ok = not any(mismatches.values())
    args.output.write_text(
        json.dumps(
            dict(
                workload_sha256=workload_digest,
                reference_match=ok,
                mismatches=mismatches,
                within_method_variability=unstable,
                modes=result,
            ),
            indent=2,
        )
        + "\n"
    )
    for mode, values in result.items():
        print(
            mode,
            [
                (
                    case,
                    round(values[case]["throughput_median"], 2),
                    round(values[case]["cached_input_fraction"], 4),
                )
                for case in ("private", "shared")
            ],
            "mismatches",
            len(mismatches[mode]),
        )
    if args.require_match and not ok:
        raise SystemExit("generated tokens differ from the matched native references")


if __name__ == "__main__":
    main()
