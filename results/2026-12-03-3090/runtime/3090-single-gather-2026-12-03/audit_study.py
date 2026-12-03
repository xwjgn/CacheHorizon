"""Recompute the input, output hashes, transfer totals, timings and budget from raw evidence."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

from run_study import base, cases, digest, project, repo, snapshot, study, validate_source

sys.path.insert(0,str(project/"runtime/3090-planner"))
from point_evidence import ENV, REV, _check_transfers, _oom_cause, input_digest

GIB, MIB = 1 << 30, 1 << 20

def check(condition, message):
    if not condition:
        raise ValueError(message)

def rel(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-7)

def audit_point(name, config, source):
    path = study/"raw"/f"{name}.json"
    data = json.loads(path.read_text())
    p = data["point"]
    check(p == {"coalesce_h2d":False, **base, **config}, f"{name}: execution parameters changed: {p}")
    check(all(data["env"].get(k)==v for k,v in ENV.items()), f"{name}: wrong GPU or software")
    check(data["source_manifest_sha256"]==source and all(v is None for v in data["allocator_conf"].values()),
          f"{name}: runner or allocator config changed")
    samples = [int(v) for v in path.with_suffix(".gpu").read_text().splitlines() if v.strip().isdigit()]
    check(len(samples)==data["card_samples"] and max(samples)==data["card_sampled_peak_mib"], f"{name}: GPU samples")
    prov = data["provenance"]
    check(prov["weights"]=="checkpoint" and prov["model_revision"]==prov["tokenizer_revision"]==REV and
          prov["input_source"]=="utf8_file" and prov["input_ids_sha256"]==input_digest(p["prompt"]),
          f"{name}: independent corpus/tokenizer check failed")
    check(data["device_free_bytes_at_start"]>=p["budget_bytes"], f"{name}: externally occupied GPU")
    common = dict(outcome=data["outcome"], input_sha256=prov["input_ids_sha256"],card_mib=max(samples),
                  completed_requests=len(data["runs"]),raw_sha256=digest(path))
    if data["outcome"]=="oom":
        check(_oom_cause(data["error"],p["budget_bytes"],data["device_free_bytes_at_start"]),
              f"{name}: OOM not attributable to allocator cap")
        return {**common, "error":data["error"], "traceback":data.get("traceback")}
    check(data["outcome"]=="ok" and len(data["runs"])==p["repeats"]==3, f"{name}: incomplete repeats")
    runs = data["runs"]
    first = runs[0]
    for i, a in enumerate(runs):
        ids, times = a["generated_token_ids"], a["token_seconds"]
        check(isinstance(ids,list) and len(ids)==p["new"] and all(type(t) is int and 0<=t<151936 for t in ids)
              and ids==first["generated_token_ids"] and hashlib.sha256(str(ids).encode()).hexdigest()==a["tokens_sha256"],
              f"{name} run {i}: generated IDs or checksum changed")
        check(len(times)==p["new"] and all(math.isfinite(t) and t>0 for t in times)
              and all(x<=y for x,y in zip(times,times[1:])) and rel(times[0],a["ttft_seconds"])
              and rel(times[-1],a["e2e_seconds"]) and rel(times[-1]-times[0],a["decode_seconds"])
              and rel((times[-1]-times[0])/(len(times)-1),a["tpot_seconds"]), f"{name}: invalid token timings")
        check(0<data["weights_bytes"]<=a["peak_allocated_bytes"]<=a["peak_reserved_bytes"]<=p["budget_bytes"],
              f"{name}: allocator budget exceeded")
        forwards = a["layout"]["forwards"]
        expected_pre = [min(p["chunk"],p["prompt"]-start) for start in range(0,p["prompt"],p["chunk"])]
        check(forwards==expected_pre+[1]*(p["new"]-1), f"{name}: unexpected chunks or decode calls")
        _check_transfers(a,SimpleNamespace(**p))
        check(a["layout"]["gather_bytes"] == (p["prompt"]+p["new"]-1)*4096*(1 if p["single_gather"] else 2),
              f"{name}: wrong gather budget")
    med = {k:statistics.median(a[k] for a in runs) for k in ("e2e_seconds","ttft_seconds","tpot_seconds")}
    return dict(**common,**med,e2e=[a["e2e_seconds"] for a in runs],
                alloc_gib=max(a["peak_allocated_bytes"] for a in runs)/GIB,
                reserved_gib=max(a["peak_reserved_bytes"] for a in runs)/GIB, gather_mib=first["layout"]["gather_bytes"]/MIB,
                prefill_useful_h2d_gib=first["layout"]["traffic"]["h2d_prefill"]/GIB,
                decode_useful_h2d_gib=first["layout"]["traffic"]["h2d_decode"]/GIB,
                decode_physical_h2d_copies_per_token=statistics.median(run["decode_step"]["copies_h2d"] for run in runs),
                token_ids=first["generated_token_ids"], output_sha256=first["tokens_sha256"])

def historical(name, path, method, chunk, budget, target):
    r = json.loads(path.read_text())
    check(r["point"]["method"]==method and r["point"]["chunk"]==chunk and r["point"]["budget_bytes"]==budget
          and r["point"]["prompt"]==base["prompt"] and r["point"]["new"]==base["new"]
          and r["point"]["checkpoint"]==base["checkpoint"] and r["point"]["attn"]==base["attn"]
          and r["point"]["sdpa_backend"]==base["sdpa_backend"] and r["point"]["dtype"]==base["dtype"],
          f"historical comparison conditions: {name}")
    check(r["outcome"]=="ok" and len(r["runs"])==3 and r["provenance"]["input_ids_sha256"]==target["input_sha256"]
          and r["provenance"]["model_revision"]==r["provenance"]["tokenizer_revision"]==REV,
          f"invalid historical comparison: {name}")
    hashes = [a["tokens_sha256"] for a in r["runs"]]
    return {"source":str(path.relative_to(project)), "file_sha256":digest(path), "hashes":hashes,
            "all_equal_direct_2048":all(v==target["output_sha256"] for v in hashes)}

def compare(before, after):
    left,right=before["token_ids"],after["token_ids"]
    check(before["input_sha256"]==after["input_sha256"] and len(left)==len(right),"incompatible inputs")
    return dict(speedup=before["e2e_seconds"]/after["e2e_seconds"],
                latency_change_fraction=after["e2e_seconds"]/before["e2e_seconds"]-1,
                seconds_saved=before["e2e_seconds"]-after["e2e_seconds"],
                ttft_change_fraction=after["ttft_seconds"]/before["ttft_seconds"]-1,
                tpot_change_fraction=after["tpot_seconds"]/before["tpot_seconds"]-1,
                equal_tokens=sum(x==y for x,y in zip(left,right,strict=True)),
                first_different_token_1based=next((i for i,(x,y) in enumerate(zip(left,right,strict=True),1) if x!=y),None))

def main():
    manifest=validate_source()
    configs = {n:cases[n] for n in ("legacy-1024","legacy-2048","direct-1024","direct-2048")}
    configs.update(json.loads((study/"follow-on-protocol.json").read_text()))
    rows={name:audit_point(name, cond, manifest) for name,cond in configs.items()}
    target=rows["direct-2048"]
    refs=[
        ("archived_B3_C1024", project/"runtime/3090-planner/innovation/65536-B3-1024-e3b0c442.json","B3",1024,10*GIB),
        ("HF_offloaded_C2048", project/"runtime/3090-4b/points/64k-offloaded.json","offloaded",2048,20*GIB),
        ("archived_B2_C2048",project/"runtime/3090-4b/points/64k-B2.json","B2",2048,20*GIB)]
    comparisons = {}
    for old,new in (("legacy-1024","direct-2048"),("legacy-1024","direct-1024"),
                    ("direct-1024","direct-2048"),("direct-1024","direct-1024-r1"),("direct-2048","direct-2048-r1"),
                    ("direct-2048","direct-2048-b4096"),("legacy-1024","legacy-1024-b4096"),
                    ("legacy-1024-b4096","direct-2048-b4096"),("legacy-2048-b4096","direct-2048-b4096"),
                    ("legacy-1024","direct-2048-b4096")):
        if rows[old]["outcome"]==rows[new]["outcome"]=="ok":
            comparisons[old+"__"+new]=compare(rows[old],rows[new])
    short=json.loads((study/"short-check.json").read_text())
    check(short["provenance"]["input_ids_sha256"]==input_digest(2053) and short["source_manifest_sha256"]==manifest,
          "wrong real short-check input or source")
    check(set(short["modes"])=={"native","native_repeat","legacy","direct"},"missing short controls")
    for name,v in short["modes"].items():
        p = v["point"]
        check(p["prompt"]==2053 and p["new"]==32 and p["chunk"]==2048 and p["repeats"]==1
              and p["budget_bytes"]==10*GIB and not p["warmup"] and p["single_gather"]==(name=="direct")
              and p["method"]==("native" if name.startswith("native") else "B3"),f"short config {name}")
        check(v["same_tokens"] and len(v["tokens"])==32 and v["same_kv"] and len(v["kv"])==36 and
              all(len(pair)==2 for pair in v["kv"]) and len(v["logits"]["steps"])==32 and v["logits"]["bit_exact"]
              and (name not in ("legacy","direct") or v["incoming_copy_exact"]),f"short reference mismatch {name}")
    micro=json.loads((study/"gather-probe.json").read_text())
    for n, modes in micro.items():
        for name, factor in (("legacy",2),("direct",1)):
            # Allocation granularity is runtime-dependent. The inspector confirms
            # measured peak delta lies within 3 MiB of planned tensor payload.
            data=modes[name]
            check(abs(data["peak_extra_bytes"]-int(n)*4096*factor) <= 3*MIB and len(data["samples_ms"])==15,
                  f"gather-only peak for {n} {name}")
    ref=short["modes"]["native"]
    for name,mode in short["modes"].items():
        check(mode["tokens"]==ref["tokens"] and all(step["bit_exact"] and step["max_abs"]==0
              and step["argmax_equal"] for step in mode["logits"]["steps"]),f"short logits or tokens {name}")
        for pair,original in zip(mode["kv"],ref["kv"],strict=True):
            for tensor,stock in zip(pair,original,strict=True):
                check(all(tensor[key]==stock[key] for key in ("shape","dtype","sha256"))
                      and tensor.get("copy_exact",True), f"short KV bytes {name}")
    diag=json.loads((study/"oom-diagnostic.json").read_text())
    check(diag["outcome"]=="oom" and diag["provenance"]["input_ids_sha256"]==target["input_sha256"]
          and diag["point"]==json.loads((study/"raw/legacy-2048.json").read_text())["point"]
          and _oom_cause(diag["error"],10*GIB,diag["initial_free"]) and diag["at_oom"]
          and diag["final_bench_sha256"]==digest(repo/"src/proj21_hf/bench.py")
          and "value = repeat_kv(value" in diag["traceback"],"wrong OOM diagnostic")
    at=diag["at_oom"][0]
    check(at["observer_args"][:3]==[0,480*MIB,10*GIB] and at["oom_events"][-1]["bytes"]==480*MIB
          and at["largest_free_block_bytes"][0]<480*MIB and at["bytes_by_state"]["inactive"]>480*MIB,
          "OOM observer did not capture fragmentation at failure")
    gqa=json.loads((study/"masked-gqa-probe.json").read_text())
    check(gqa["gpu"]==ENV["gpu"] and len(gqa["shapes"])==2 and all(r["expanded_reference"]=="ok"
          and r["direct_status"] in ("ok","kernel_error") for r in gqa["shapes"]),"invalid masked GQA probe")
    evidence = {"source_manifest_sha256":manifest,"points":rows,"comparisons":comparisons,
                "oom_request_mib":480,"oom_largest_free_block_mib":at["largest_free_block_bytes"][0]/MIB,
                "oom_inactive_total_mib":at["bytes_by_state"]["inactive"]/MIB,"masked_gqa_probe":gqa,
                "historical":{v[0]:historical(*v,target) for v in refs},"short_and_probe_verified":True}
    (study/"verified.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")
    print("independent input, hashes, timing, transfer counters, capacity, short reference and gather checks passed")
    for n,v in rows.items():
        print(n,v["outcome"],round(v.get("e2e_seconds",0),3),v.get("card_mib"))
if __name__=="__main__":
    main()
