"""Reproduce the original failure on the final checkout, keeping allocator state at its OOM."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import torch
from run_study import base, repo, study

sys.path.insert(0,str(repo/"src"))
from proj21_hf.bench import Point, run_point

def frames(src):
    return [f"{frame.get('filename')}:{frame.get('line')} {frame.get('name')}" for frame in src][:45]

def summarize():
    snapshot = torch.cuda.memory._snapshot()
    segs = [s for s in snapshot["segments"] if s["device"]==0]
    blocks = [b for seg in segs for b in seg["blocks"]]
    states = defaultdict(int)
    for block in blocks:
        states[block["state"]] += block["size"]
    active = [b for b in blocks if b["state"].startswith("active")]
    free = sorted((b["size"] for b in blocks if b["state"]=="inactive"),reverse=True)
    oom = [e for e in snapshot["device_traces"][0] if e["action"]=="oom"]
    return {"reserved_bytes":sum(s["total_size"] for s in segs),"bytes_by_state":dict(states),
            "largest_free_block_bytes":free[:12],
            "largest_active":[{"bytes":b["size"],"requested":b["requested_size"],
                               "frames":frames(b.get("frames",[]))[:16]} for b in sorted(active,key=lambda b:-b["size"])[:12]],
            "oom_events":[{"bytes":e["size"],"device_free_bytes":e.get("device_free"),"frames":frames(e.get("frames",[]))}
                          for e in oom]}

def main():
    records=[]
    def at_oom(*args):
        item = summarize()
        item["observer_args"] = list(map(int,args))
        records.append(item)
    torch.cuda.memory._record_memory_history(enabled="all",context="all",stacks="python",max_entries=4096)
    attach = getattr(torch._C,"_cuda_attach_out_of_memory_observer",None)
    if attach is not None:
        attach(at_oom)
    p=Point(**{**base, "chunk":2048, "single_gather":False})
    row=run_point(p)
    history=summarize()
    result={"point":row["point"],"outcome":row["outcome"],"error":row.get("error"),"traceback":row.get("traceback"),
            "provenance":row.get("provenance"),"env":row["env"],"initial_free":row["device_free_bytes_at_start"],
            "at_oom":records,"oom_events_after_unwind":history["oom_events"],
            "final_bench_sha256":hashlib.sha256((repo/"src/proj21_hf/bench.py").read_bytes()).hexdigest()}
    (study/"oom-diagnostic.json").write_text(json.dumps(result,indent=2)+"\n")
    if row["outcome"]!="oom" or not result["traceback"]:
        raise ValueError("original OOM not reproduced on diagnostic run")
    print(result["error"][:225], "observer calls",len(records))
    print("\n".join(result["traceback"].splitlines()[-9:-1]))
if __name__=="__main__":
    main()
