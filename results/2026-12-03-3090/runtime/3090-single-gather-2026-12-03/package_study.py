"""Make a server-side delta and a verified download containing the raw measurements."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import shutil
import zipfile

from run_study import digest, project, repo, snapshot, study, validate_source

modified = ["src/proj21_hf/bench.py","src/proj21_hf/cache.py","src/proj21_hf/residency.py",
            "src/proj21_hf/planner.py","scripts/b3_bench.py"]
new = ["src/proj21_hf/single_gather.py","tests/integration/hf/test_single_gather.py",
       "tests/gpu/test_single_gather_cuda.py","tests/unit/test_single_gather_planner.py","docs/3090_64K_SINGLE_GATHER.md"]

def write_delta():
    diff=[]
    identity=[]
    for rel in modified+new:
        old = study/"before"/rel
        current = repo/rel
        before = old.read_text().splitlines(keepends=True) if old.exists() else []
        after = current.read_text().splitlines(keepends=True)
        diff+=difflib.unified_diff(before,after,fromfile="a/"+rel if old.exists() else "/dev/null",tofile="b/"+rel)
        identity.append({"file":rel,"before_sha256":digest(old) if old.exists() else None,"after_sha256":digest(current)})
    (study/"changes.patch").write_text("".join(diff))
    with tempfile.TemporaryDirectory(prefix="cachehorizon-gather-patch-") as tmp:
        scratch=Path(tmp)
        for rel in modified:
            (scratch/rel).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(study/"before"/rel,scratch/rel)
        subprocess.run(["git","apply","--check",str(study/"changes.patch")],cwd=scratch,check=True)
        subprocess.run(["git","apply",str(study/"changes.patch")],cwd=scratch,check=True)
        for rel in modified+new:
            if digest(scratch/rel)!=digest(repo/rel):
                raise ValueError(f"delta replay differs for {rel}")
    manifest=json.loads((snapshot/"manifest.json").read_text())
    deltas={}
    for rel, sha in manifest.items():
        cur=repo/rel
        if digest(cur)!=sha:
            deltas[rel]=digest(cur)
    expected={"scripts/b3_bench.py","src/proj21_hf/bench.py"}
    if set(deltas)!=expected:
        raise ValueError(f"unexpected difference between timed and final sources: {deltas}")
    # Validate the *entire* contents of the two differing files.
    cli="scripts/b3_bench.py"
    expected_cli=(snapshot/cli).read_text().replace('("budget_gib", "budget_bytes", "new", "chunk")',
                                                      '("budget_gib", "budget_bytes", "new", "chunk", "single_gather")')
    bench="src/proj21_hf/bench.py"
    expected_bench=(snapshot/bench).read_text().replace("traceback=traceback.format_exc(limit=24)",
                                                          "traceback=traceback.format_exc(limit=-24)")
    if not ((repo/cli).read_text()==expected_cli and (repo/bench).read_text()==expected_bench):
        raise ValueError("final source differs in timed execution code")
    proof={"repo_head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
           "timed_manifest":validate_source(),"final_files":identity,"timed_to_final_differences":deltas,
           "timed_to_final_review":"Only emitted planner TOML defaults and the depth direction of OOM tracebacks changed. All success-path code and model math are identical.",
           "local_sync":False}
    (study/"source-review.json").write_text(json.dumps(proof,indent=2)+"\n")

def main():
    if not (study/"review.done").exists() or not (study/"verified.json").exists():
        raise RuntimeError("evidence or final tests incomplete")
    write_delta()
    paths=set()
    def add(path):
        if not path.is_file():
            raise FileNotFoundError(path)
        paths.add(path)
    for rel in modified+new:
        add(repo/rel)
    for p in study.rglob("*"):
        if p.is_file() and not any(v in p.parts for v in ("__pycache__", ".pytest_cache", ".ruff_cache")):
            if p.suffix in (".py",".json",".log",".sh",".gpu",".patch",".done",".txt",".toml"):
                add(p)
    refs=["runtime/3090-planner/point_evidence.py","runtime/3090-planner/innovation/65536-B3-1024-e3b0c442.json",
          "runtime/3090-4b/points/64k-offloaded.json","runtime/3090-4b/points/64k-B2.json","runtime/3090-4b/points/64k-native.json",
          "runtime/3090-4b/checkpoint-manifest.json","runtime/3090-4b/prompt-source.json","runtime/3090-4b/prompt-source.txt",
          "runtime/literature-review-2026-12-03/control-protocol.json","runtime/literature-review-2026-12-03/64k-10gib-original-r0-c2048.json"]
    for v in refs:
        add(project/v)
    index={str(p.relative_to(project)):digest(p) for p in sorted(paths)}
    dist=project/"runtime/CacheHorizon-3090-64k-single-gather.zip"
    if dist.exists():
        raise FileExistsError(dist)
    temp=dist.with_suffix(".zip.partial")
    with zipfile.ZipFile(temp,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(paths):
            z.write(p,str(p.relative_to(project)))
        z.writestr("SHA256SUMS", "".join(f"{sha}  {name}\n" for name,sha in index.items()))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC mismatch")
        for n,sha in index.items():
            if hashlib.sha256(z.read(n)).hexdigest()!=sha:
                raise ValueError(f"SHA-256 mismatch in archive: {n}")
    temp.rename(dist)
    sha=digest(dist)
    dist.with_suffix(".zip.sha256").write_text(f"{sha}  {dist.name}\n")
    print(f"{dist} {dist.stat().st_size} bytes, {len(index)} verified members plus SHA256SUMS, sha256 {sha}")

if __name__ == "__main__":
    main()
