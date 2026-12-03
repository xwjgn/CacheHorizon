"""Check matched vLLM requests, private-prefix controls, actual disk I/O and scheduler events."""

import argparse
import hashlib
import json
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_tag(log, tag):
    return [json.loads(line.split(tag, 1)[1]) for line in log.read_text().splitlines() if tag in line]


def check_document(native, tiered, source, output):
    from transformers import AutoTokenizer

    configs = [json.loads((folder / "config.json").read_text()) for folder in (native, tiered)]
    reference, candidate = configs
    assert candidate["settings"] == reference["settings"]
    assert candidate["natural_input"] == reference["natural_input"]
    actual_source = hashlib.sha256(source.read_bytes()).hexdigest()
    assert reference["natural_input"]["sha256"] == actual_source
    snapshot = Path(reference["settings"]["model"])
    assert snapshot.name == reference["checkpoint_revision"] == candidate["checkpoint_revision"]
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = tokenizer.encode(source.read_text(encoding="utf-8"), add_special_tokens=False)
    offsets = reference["natural_input"]["token_offsets"]
    expected = [ids[lo:hi] for lo, hi in offsets]
    rows = [lines(folder / "requests.jsonl") for folder in (native, tiered)]
    for batch in rows:
        assert [r["input_ids"] for r in batch] == expected
        assert all(len(r["tokens"]) == 8 for r in batch)
    assert [r["tokens"] for r in rows[0]] == [r["tokens"] for r in rows[1]]
    result = dict(model=snapshot.parent.name, revision=snapshot.name, source_sha256=actual_source,
                  offsets=offsets, generated=[r["tokens"] for r in rows[0]], reference_match=True,
                  cached=[[r["cached_tokens"] for r in batch] for batch in rows])
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "tiered", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cpu", "cold", "natural-source"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.natural_source:
        check_document(args.native, args.tiered, args.natural_source, args.output)
        return
    if not args.cpu or not args.cold:
        parser.error("pressure verification requires --cpu and --cold")
    folders = [args.native, args.cpu, args.tiered, args.cold]
    runs = [lines(folder / "requests.jsonl") for folder in folders]
    configs = [json.loads((folder / "config.json").read_text()) for folder in folders]
    if not all(c["settings"] == configs[0]["settings"] for c in configs):
        raise ValueError("different model or engine settings")
    assert configs[1]["extra"]["cpu_bytes_to_use"] == configs[2]["extra"]["cpu_bytes_to_use"]
    assert configs[1]["extra"]["eviction_policy"] == configs[2]["extra"]["eviction_policy"]
    expected_labels = ["cold", "warm_shared", *(f"unique_{i}" for i in range(8)), "reused_after_pressure"]
    signatures = []
    for group in runs:
        assert [row["label"] for row in group] == expected_labels
        signatures.append([(row["input_ids"], row["tokens"]) for row in group])
        assert group[0]["cached_tokens"] == 0 and group[1]["cached_tokens"] == 80
        assert group[0]["input_ids"][:80] == group[1]["input_ids"][:80] == group[-1]["input_ids"][:80]
        assert all(len(row["tokens"]) == 4 for row in group)
        assert all(row["cached_tokens"] == 0 for row in group[2:-1])
    assert all(sig == signatures[0] for sig in signatures)
    last_hits = [group[-1]["cached_tokens"] for group in runs]
    assert last_hits == [0, 0, 80, 80], last_hits
    outcome = {}
    for folder, group in zip(folders[1:], runs[1:]):
        (pool,) = read_tag(folder.with_suffix(".log"), "CH_POOL ")
        assert pool["blocks"] == 18 and pool["custom_retention"] is False
        matches = read_tag(folder.with_suffix(".log"), "CH_MATCH ")
        # vLLM appends a scheduler-side nonce to the frontend's numeric request ID.
        request = group[-1]["req_id"]
        last = [item for item in matches if item["request"].partition("-")[0] == request]
        assert last and last[-1]["local"] == 0
        assert last[-1]["external"] == group[-1]["cached_tokens"]
        entry = dict(pool=pool, final_scheduler_matches=last)
        events = folder / "disk-events.jsonl"
        if events.exists():
            jobs = lines(events)
            assert all(x["error"] is None for x in jobs)
            reads = [x for x in jobs if x["op"] == "read" and x["request"] == last[-1]["request"]]
            writes = [x for x in jobs if x["op"] == "write"]
            written = {k for x in writes for k in x["keys"]}
            assert reads and all(set(x["keys"]) <= written for x in reads)
            assert sum(len(x["keys"]) for x in reads) == 5
            entry.update(
                read_bytes=sum(x["bytes"] for x in reads),
                write_bytes=sum(x["bytes"] for x in writes),
                jobs_read=reads,
                store_jobs=len(writes),
            )
            assert entry["read_bytes"] == 80 * 28 * 2 * 8 * 128 * 2
            if folder == args.cold:
                assert sum(x["kernel_read_bytes"] for x in reads) >= entry["read_bytes"]
        outcome[folder.name] = entry
    result = dict(
        checkpoint=configs[0]["checkpoint_revision"],
        framework=configs[0]["vllm"],
        gpu=configs[0]["device"],
        model="Qwen3-0.6B",
        requests_per_engine=len(expected_labels),
        matching_generated_ids=True,
        final_cached_tokens=last_hits,
        evidence=outcome,
        scope="single-request pressure experiment; page-cache and cold-read trials reported separately",
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(matching=True, last_hits=last_hits, output=str(args.output))))


if __name__ == "__main__":
    main()
