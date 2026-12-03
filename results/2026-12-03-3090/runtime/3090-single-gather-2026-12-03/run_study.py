"""Run isolated points from an immutable local source snapshot on the 3090."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

study = Path(__file__).resolve().parent
project = study.parents[1]
repo = project / "repo"
snapshot = study / "source"
archival = project / "runtime/literature-review-2026-12-03/control-protocol.json"
base = json.loads(archival.read_text())["reference"]
cases = {
    "direct-2048": {"chunk": 2048, "single_gather": True},
    "legacy-1024": {"chunk": 1024, "single_gather": False},
    "direct-1024": {"chunk": 1024, "single_gather": True},
    "legacy-2048": {"chunk": 2048, "single_gather": False},
    "legacy-2048-20g": {"chunk": 2048, "single_gather": False, "budget_bytes": 20 << 30},
    "direct-2048-r1": {"chunk": 2048, "single_gather": True, "resident":"spread:1"},
    "direct-128k-512": {"chunk": 512, "single_gather": True, "prompt": 131072},
}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def freeze():
    paths = [*sorted((repo/"src").rglob("*.py")), repo/"scripts/b3_bench.py", repo/"scripts/check_hf_checkpoint.py"]
    snapshot.mkdir(exist_ok=False)
    hashes = {}
    for path in paths:
        rel = path.relative_to(repo)
        (snapshot/rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(path,snapshot/rel)
        hashes[str(rel)] = digest(snapshot/rel)
    (snapshot/"manifest.json").write_text(json.dumps(hashes,indent=2)+"\n")

def validate_source():
    for rel, sha in json.loads((snapshot/"manifest.json").read_text()).items():
        if digest(snapshot/rel) != sha:
            raise RuntimeError(f"changed source {rel}")
    return digest(snapshot/"manifest.json")

def run(case, label=None):
    source_hash = validate_source()
    config = {**base, **cases[case]}
    dst = study/"raw"/(label or case)
    result = dst.with_suffix(".json")
    temp = dst.with_suffix(".partial")
    if result.exists() or temp.exists() or dst.with_suffix(".log").exists():
        raise FileExistsError(str(dst))
    env = {**os.environ, "PYTHONPATH":str(snapshot/"src"), "HF_HUB_OFFLINE":"1",
           "OMP_NUM_THREADS":"1", "TOKENIZERS_PARALLELISM":"false", "PYTHONDONTWRITEBYTECODE":"1"}
    with open("/tmp/cachehorizon-project-gpu.lock","a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        started = datetime.now(timezone.utc).isoformat()
        print(started, case, "started", flush=True)
        with dst.with_suffix(".gpu").open("x") as samples, dst.with_suffix(".log").open("x") as log:
            monitor = subprocess.Popen(["nvidia-smi","--id=0","--query-gpu=memory.used",
                "--format=csv,noheader,nounits","--loop-ms=500"],stdout=samples,stderr=log)
            try:
                subprocess.run([sys.executable,snapshot/"scripts/b3_bench.py","point","--point-json",
                                json.dumps(config),"--output",temp],cwd=snapshot,env=env,stdout=log,
                               stderr=subprocess.STDOUT,check=True,timeout=2400)
            finally:
                monitor.terminate()
                monitor.wait(timeout=10)
        data = json.loads(temp.read_text())
        measured = [int(v) for v in dst.with_suffix(".gpu").read_text().splitlines() if v.strip().isdigit()]
        if not measured or validate_source()!=source_hash:
            raise RuntimeError("missing GPU samples or changed source")
        data.update(source_manifest_sha256=source_hash, started_utc=started,
                    finished_utc=datetime.now(timezone.utc).isoformat(),
                    card_sampled_peak_mib=max(measured), card_samples=len(measured),
                    allocator_conf={k:env.get(k) for k in ("PYTORCH_CUDA_ALLOC_CONF","PYTORCH_ALLOC_CONF")})
        temp.write_text(json.dumps(data)+"\n")
        temp.rename(result)
        print(case, data["outcome"], [round(v["e2e_seconds"],3) for v in data["runs"]],
              str(data.get("error",""))[:110], flush=True)
    time.sleep(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--label")
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if args.freeze:
        freeze()
        (study/"protocol.json").write_text(json.dumps({"baseline":base,"cases":cases,
             "primary":["legacy-1024","direct-1024","direct-2048","legacy-2048"],
             "timing":"Same GPU, sequential fresh processes, short warm-up, median of three requests. End at final token.",
             "equality":"Check all 32 greedy IDs, archival digest and independent same-chunk reference where available.",
             "budget":"10 GiB PyTorch caching allocator unless explicitly labelled otherwise; separately sample whole card every 500 ms."},indent=2)+"\n")
    if args.label and len(args.cases)!=1:
        parser.error("--label needs exactly one case")
    for case in args.cases:
        run(case,args.label)
