"""Compact b3_bench.py JSONL for relay as text (v2: keeps every field).

usage: python compact2.py [--parts PREFIX] RESULTS.jsonl

Line 1: {"schema": {...}}: for each dict-valued run field, its key order.
Then one line per row: the row without "env" (sent once in line 1) and
"manifest" (line 1), each run without token_seconds, layer_calls and the
derived throughputs (repeats after the first also without layout, prefill and
decode stats, counters and layer_forwards); a dict
whose keys match its schema becomes a list of values; layer_forwards becomes
rows [chunk, history, layers, seconds, min, max, first]; forwards is run-length
encoded. Floats keep 6 significant digits. Each line: "<json>\t<crc32>".
Then CHECKS and "END rows=N sha256=<of the lines above>".
"""

import hashlib
import json
import sys
import zlib

DROP_RUN = {"token_seconds", "layer_calls", "prefill_tokens_per_s", "decode_tokens_per_s",
            "generated_tokens_per_s"}
# repeats after the first keep their timings, peaks, totals and per-step cost only
DROP_REPEAT = {"layout", "stats_prefill", "stats_decode", "counters_prefill", "counters_total", "layer_forwards"}
LF = ("chunk", "history", "layers", "seconds", "min_seconds", "max_seconds", "first_seconds")


def r(x):
    if isinstance(x, float):
        return float(f"{x:.6g}")
    if isinstance(x, list):
        return [r(v) for v in x]
    if isinstance(x, dict):
        return {k: r(v) for k, v in x.items()}
    return x


def rle(values):
    out = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def flat(d):
    return isinstance(d, dict) and all(not isinstance(v, (dict, list)) for v in d.values())


def encode_run(run, schema, repeat=False):
    out = {}
    for key, value in run.items():
        if key in DROP_RUN or (repeat and key in DROP_REPEAT):
            continue
        if key == "layer_forwards" and isinstance(value, list):
            out[key] = [[f.get(k) for k in LF] for f in value]
        elif key == "layout" and isinstance(value, dict):
            lay = dict(value)
            if isinstance(lay.get("forwards"), list):
                lay["forwards"] = rle(lay["forwards"])
            for sub, item in list(lay.items()):
                if flat(item) and item:
                    keys = schema.setdefault("layout." + sub, list(item))
                    if list(item) == keys:
                        lay[sub] = [item[k] for k in keys]
            out[key] = lay
        elif flat(value) and value:
            keys = schema.setdefault(key, list(value))
            out[key] = [value[k] for k in keys] if list(value) == keys else value
        else:
            out[key] = value
    return out


def checks(rows):
    lines, groups = [], {}
    for row in rows:
        p = row.get("point", {})
        tag0 = f"{p.get('method')} T={p.get('prompt')} C={p.get('chunk')} R={p.get('resident') or '-'}" \
               f" bt={p.get('block_tokens')}"
        if row.get("outcome") != "ok":
            lines.append(f"NOT OK: {tag0}: {row.get('outcome')} {str(row.get('error', ''))[:200]}")
            continue
        key = (p.get("model"), p.get("prompt"), p.get("new"), p.get("chunk"))
        for i, run in enumerate(row["runs"]):
            groups.setdefault(key, {}).setdefault(run["tokens_sha256"][:16], []).append(
                f"{p['method']}{':' + p['resident'] if p.get('resident') else ''}/bt{p.get('block_tokens')}#{i}")
            flow, total = run.get("layout", {}).get("traffic"), run.get("stats_total")
            if flow is None or total is None or p["method"] == "B0":
                continue
            h2d = flow["h2d_prefill"] + flow["h2d_decode"]
            d2h = flow["d2h_prefill"] + flow["d2h_decode"]
            ok = total["load_bytes"] == h2d and total["writeback_bytes"] == d2h
            if not ok:
                lines.append(f"traffic MISMATCH {tag0} run {i}: load {total['load_bytes']}/{h2d} "
                             f"writeback {total['writeback_bytes']}/{d2h}")
    lines.append(f"traffic: {sum(1 for x in lines if 'MISMATCH' in x)} mismatches")
    for key, hashes in groups.items():
        if len(hashes) != 1:
            lines.append(f"tokens {key}: DIFFERENT {json.dumps(hashes)}")
    lines.append(f"tokens: {sum(1 for h in groups.values() if len(h) == 1)} of {len(groups)} groups identical")
    return lines


def main():
    args = sys.argv[1:]
    prefix = None
    if args[:1] == ["--parts"]:
        prefix, args = args[1], args[2:]
    rows = []
    for path in args:
        with open(path, encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    schema = {}
    body = []
    for row in rows:
        out = {k: v for k, v in row.items() if k not in ("env", "manifest", "runs")}
        out["runs"] = [encode_run(run, schema, i > 0) for i, run in enumerate(row.get("runs", []))]
        body.append(json.dumps(r(out), separators=(",", ":")))
    head = dict(schema=schema, layer_forwards=list(LF),
                env=rows[0].get("env") if rows else None, manifest=rows[0].get("manifest") if rows else None)
    printed = [json.dumps(head, separators=(",", ":"))] + body
    digest, out = hashlib.sha256(), []
    for text in printed:
        line = f"{text}\t{zlib.crc32(text.encode()):08x}"
        digest.update((line + "\n").encode())
        out.append(line)
    out.append("CHECKS")
    out.extend(checks(rows))
    out.append(f"END rows={len(rows)} sha256={digest.hexdigest()}")
    print("\n".join(out))
    if prefix:
        parts, size = [[]], 0
        for line in out:
            n = len(line.encode()) + 1
            if parts[-1] and size + n > 45000:
                parts.append([])
                size = 0
            parts[-1].append(line)
            size += n
        for i, part in enumerate(parts, 1):
            name = f"{prefix}.{i}.txt"
            with open(name, "w", encoding="utf-8", newline="\n") as handle:
                handle.write("\n".join(part) + "\n")
            print(f"PART {name} {sum(len(x.encode()) + 1 for x in part)} bytes", file=sys.stderr)


if __name__ == "__main__":
    main()
