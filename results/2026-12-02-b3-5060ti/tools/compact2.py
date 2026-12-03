"""Compact b3_bench.py JSONL for relay as text (v2: keeps every field).

usage: python compact2.py [--parts PREFIX] RESULTS.jsonl

Line 1: {"schema": {...}}: for each dict-valued run field, its key order.
Then one line per row: "env" and "manifest" inherit line 1 unless the row
overrides them. Each run is sent without token_seconds, layer_calls and the
derived throughputs (repeats after the first also without layout, prefill and
decode stats, counters and layer_forwards); a dict
whose keys match its schema becomes a list of values; layer_forwards becomes
rows [chunk, history, layers, seconds, min, max, first]; forwards is run-length
encoded. Floats keep 6 significant digits. Each line: "<json>\t<crc32>".
Then CHECKS and "END rows=N sha256=<of the lines above>".
"""

import hashlib
import json
import re
import sys
import zlib
from collections import Counter

DROP_RUN = {"token_seconds", "layer_calls", "prefill_tokens_per_s", "decode_tokens_per_s",
            "generated_tokens_per_s"}
# repeats after the first keep their timings, peaks, totals and per-step cost only
DROP_REPEAT = {"layout", "stats_prefill", "stats_decode", "counters_prefill", "counters_total", "layer_forwards"}
LF = ("chunk", "history", "layers", "seconds", "min_seconds", "max_seconds", "first_seconds")
# Defaults for optional numerical settings in historical b3_bench Point records.
POINT_DEFAULTS = {"seed": 0, "dtype": "bfloat16", "device": "cuda", "attn": "sdpa", "sdpa_backend": "auto"}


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


def token_status(hashes):
    """Classify full token hashes from successful runs of comparable configurations."""
    native = hashes.get("native", set())
    known_native = native - {None}
    variants = [values for name, values in hashes.items() if name != "native"]
    observed = set().union(*variants)
    if len(known_native) > 1:
        return "reference_conflict"
    if known_native:
        if observed - {None} - known_native:
            return "reference_mismatch"
        if None in native or None in observed:
            return "hash_unavailable"
        return "reference_match" if variants else "reference_only"
    if len(observed - {None}) > 1:
        return "variants_disagree"
    if len(variants) >= 2 and None not in observed:
        return "variants_agree"
    return "reference_missing"


def input_identity(row, point):
    """Only comparable inputs share a key; legacy random runs keep a separate group."""
    provenance = row.get("provenance")
    if provenance is None and not any(k in point for k in ("checkpoint", "revision", "prompt_file")):
        return ("legacy_random",)
    if not isinstance(provenance, dict):
        return None
    digest = provenance.get("input_ids_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return None
    source = provenance.get("weights")
    model_rev = provenance.get("model_revision")
    tokenizer_rev = provenance.get("tokenizer_revision")
    if source == "random" and not any((point.get("checkpoint"), point.get("revision"), model_rev, tokenizer_rev)):
        return (source, digest)
    if source == "checkpoint" and isinstance(point.get("checkpoint"), str):
        revision = point.get("revision")
        # The bench loads weights and tokenizer from the same pinned directory.
        snapshot = point["checkpoint"].replace(chr(92), "/").rstrip("/").rsplit("/", 1)[-1]
        if (isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision)
                and revision == snapshot == model_rev == tokenizer_rev):
            return (source, model_rev, tokenizer_rev, digest)
    return None


def checks(rows):
    lines, groups = [], {}
    for row in rows:
        p = row.get("point", {})
        if not p:  # capacity ladder summaries have no measurement point or runs
            continue
        tag0 = f"{p.get('method')} T={p.get('prompt')} C={p.get('chunk')} R={p.get('resident') or '-'}" \
               f" bt={p.get('block_tokens')}"
        # Seed determines both the random model weights and the prompt tokens.
        key = tuple(p.get(k) for k in ("model", "prompt", "new", "chunk"))
        key += tuple(p.get(k, default) for k, default in POINT_DEFAULTS.items())
        env = row.get("env") or {}
        key += tuple(env.get(k) for k in ("torch", "transformers", "cuda", "gpu"))
        manifest = row.get("manifest") or {}
        dirty = manifest.get("worktree_dirty")
        # A clean checkout is identified by its commit. Dirty/unknown checkouts
        # can contain different code even at the same commit in another sweep.
        commit = manifest.get("commit")
        identified_clean = bool(commit and commit != "unknown" and dirty is False)
        key += (commit, dirty, None if identified_clean else manifest.get("time_utc"))
        key += (input_identity(row, p),)
        hashes = groups.setdefault(key, {})
        if row.get("outcome") != "ok":
            lines.append(f"NOT OK: {tag0}: {row.get('outcome')} {str(row.get('error', ''))[:200]}")
            continue
        method = p["method"]
        variant = method if method in ("native", "offloaded") else (
            f"{method}:{p.get('resident') or '-'}/bt{p.get('block_tokens', 1024)}")
        for i, run in enumerate(row["runs"]):
            digest = run.get("tokens_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                lines.append(f"token hash unavailable: {tag0} run {i}")
                digest = None
            hashes.setdefault(variant, set()).add(digest.lower() if digest else None)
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
    counts = Counter()
    for key, hashes in groups.items():
        status = token_status(hashes) if key[-1] is not None else "provenance_unverified"
        counts[status] += 1
        detail = ""
        if status in ("reference_conflict", "reference_mismatch", "variants_disagree"):
            detail = " " + json.dumps({name: sorted(h or "unavailable" for h in values)
                                       for name, values in hashes.items()})
        lines.append(f"tokens {key}: {status}{detail}")
    lines.append(f"tokens: {len(groups)} groups {json.dumps(counts, sort_keys=True)}")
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
    shared = {key: rows[0].get(key) if rows else None for key in ("env", "manifest")}
    for row in rows:
        out = {k: v for k, v in row.items() if k not in ("env", "manifest", "runs")}
        out.update({key: row.get(key) for key in shared if row.get(key) != shared[key]})
        out["runs"] = [encode_run(run, schema, i > 0) for i, run in enumerate(row.get("runs", []))]
        body.append(json.dumps(r(out), separators=(",", ":")))
    head = dict(schema=schema, layer_forwards=list(LF), **shared)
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
