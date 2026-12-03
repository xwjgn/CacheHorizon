"""Matched 4B 8K cache ablations and development-checkpoint length coverage."""
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

out = Path(__file__).resolve().parent
root = out.parents[1]
repo = root / 'runtime/3090-4b/run-source'
plan = json.loads((root / 'runtime/3090-planner/protocol.json').read_text())
large = plan['model']
small_manifest = json.loads((root / 'runtime/3090-baseline/model/checkpoint-manifest.json').read_text())
small = dict(large, model="qwen3-0.6b", checkpoint=small_manifest["path"], revision=small_manifest["revision"])
points = [(large, 8192, method, 3) for method in ("native", "offloaded", "B0", "B1", "B2", "B3")]
points += [(small, length, method, 1) for length in (8192, 16384) for method in ("native", "B3")]
protocol = []
for model, length, method, repeats in points:
    config = dict(model, method=method, prompt=length, new=32, repeats=repeats, chunk=2048,
                  budget_bytes=20 * 2**30, resident=("spread:9" if model is large else "spread:7") if method == "B3" else "")
    protocol.append(config)
protocol_file = out / "protocol.json"
if protocol_file.exists() and json.loads(protocol_file.read_text()) != protocol:
    raise ValueError("cannot resume a different ablation protocol")
protocol_file.write_text(json.dumps(protocol, indent=2) + "\n")
for config in protocol:
    tag = f"{config['model']}-{config['prompt']}-{config['method']}"
    dest = out / (tag + ".json")
    if dest.exists():
        continue
    temp = dest.with_suffix(".partial")
    with open('/tmp/cachehorizon-project-gpu.lock','a') as lock, (out / (tag + '.log')).open('w') as log:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = subprocess.run([sys.executable, repo / 'scripts/b3_bench.py', 'point', '--point-json',
                                 json.dumps(config), '--output', temp], cwd=repo, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ,'PYTHONPATH':str(repo/'src'),'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1'},
                                timeout=1800)
    if not temp.is_file():
        raise RuntimeError(f"{tag} child exit {result.returncode}; see log")
    row = json.loads(temp.read_text())
    if row.get("point") is None or not row.get('outcome'):
        raise ValueError(f"missing outcome: {tag}")
    row['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
    temp.write_text(json.dumps(row)+'\n')
    temp.replace(dest)
    print(tag, row['outcome'], flush=True)
    time.sleep(1)
