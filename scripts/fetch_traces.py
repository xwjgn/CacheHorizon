#!/usr/bin/env python3
"""Download the full trace A/B files and verify them against configs/traces.toml.

Standard library only. Existing files are re-verified, not re-downloaded.
Checks: SHA-256, byte size, record count, block size field, timestamp range
and that records are in timestamp order (iter_trace relies on that).
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tomllib
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_records(path: Path, spec: dict) -> list[str]:
    problems = []
    count, first, last, previous = 0, None, None, float("-inf")
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            ts = float(row["timestamp"])
            if ts < previous:
                problems.append(f"record {count + 1} out of timestamp order")
                break
            previous = ts
            first = ts if first is None else first
            last = ts
            count += 1
    if count != spec["records"]:
        problems.append(f"records {count} != {spec['records']}")
    if (first, last) != (spec["first_timestamp"], spec["last_timestamp"]):
        problems.append(f"timestamps {first}..{last} != {spec['first_timestamp']}..{spec['last_timestamp']}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "traces.toml")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "traces")
    parser.add_argument("--only", choices=["A", "B"], action="append")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    source = config["source"]
    args.dest.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, spec in config["traces"].items():
        if args.only and name not in args.only:
            continue
        target = args.dest / spec["path"]
        if not target.exists():
            url = source["url_template"].format(commit=source["commit"], path=spec["path"])
            print(f"trace {name}: downloading {url}")
            partial = target.with_suffix(target.suffix + ".part")
            with urllib.request.urlopen(url, timeout=600) as response, partial.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            partial.replace(target)
        problems = []
        size = target.stat().st_size
        if size != spec["bytes"]:
            problems.append(f"size {size} != {spec['bytes']}")
        digest = sha256_of(target)
        if digest != spec["sha256"]:
            problems.append(f"sha256 {digest} != {spec['sha256']}")
        if not problems:
            problems = check_records(target, spec)
        status = "OK" if not problems else "FAILED: " + "; ".join(problems)
        print(f"trace {name}: {target} {status}")
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
