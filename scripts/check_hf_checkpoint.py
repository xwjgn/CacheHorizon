"""Verify real Qwen3 checkpoint generations and bytewise KV on one CUDA device."""
import argparse
import contextlib
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import torch
from transformers import LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from proj21_hf import bench
from proj21_hf.cache import TieredCache


GIB = 1024 ** 3
PROTOCOL = {
    "prompt_tokens": 2053, "chunk_tokens": 512, "new_tokens": 32, "batch": 1,
    "dtype": "bfloat16", "allocator_limit_bytes": 20 * GIB, "block_tokens": 256,
    "candidate_backends": ["efficient", "math"], "backend_probe_prompt": 257,
    "backend_probe_chunk": 128, "backend_probe_new": 4,
    "same_path": "All raw logits and final KV bytes identical, full greedy token agreement; two native independent caches.",
    "copy_check": "Instrumented tiered updates retain exact input K/V, then compare each layer's complete readback after decode.",
    "cross_path": {"max_absolute_logit_difference": 0.5, "mean_absolute_logit_difference": 0.02},
    "memory": "Uninstrumented greedy generate; allocated and reserved are CUDA allocator high-water marks. Card used is sampled total minus free at 20 ms including initial/final samples.",
    "model_scope": "one official dense checkpoint, first 2053 tokenizer IDs from archived UTF-8 project prose, batch one",
}

def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def raw(t):
    return t.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()


def digest(t):
    return {"shape": list(t.shape), "dtype": str(t.dtype), "bytes": t.numel() * t.element_size(),
            "sha256": hashlib.sha256(raw(t)).hexdigest()}


def split_at(left, right):
    return next((i for i, (a,b) in enumerate(zip(left,right)) if a != b),
                min(len(left),len(right)) if len(left) != len(right) else None)


def comparisons(results, baseline):
    if len(results) != len(baseline) or not results:
        raise ValueError("raw logit sequence is empty or lengths differ")
    steps = []
    for a, b in zip(results, baseline):
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("logit shape change or non-finite value")
        delta = (a.float() - b.float()).abs()
        steps.append({"bit_exact": raw(a) == raw(b), "max_abs": delta.max().item(),
                      "mean_abs": delta.mean().item(),
                      "argmax_equal": a.argmax(-1).tolist() == b.argmax(-1).tolist()})
    return {"steps":steps, "bit_exact":all(s["bit_exact"] for s in steps),
            "max_abs":max(s["max_abs"] for s in steps), "mean_abs":sum(s["mean_abs"] for s in steps)/len(steps)}


class Force:
    def __init__(self, prefix_length, tokens):
        self.prefix = prefix_length
        self.tokens = tokens

    def __call__(self, input_ids, scores):
        index = input_ids.shape[-1] - self.prefix
        selected = torch.full_like(scores, -float("inf"))
        selected[:, self.tokens[index]] = 0
        return selected


@contextlib.contextmanager
def memory_scope():
    samples = []
    stopped = threading.Event()
    def sample():
        free, total = torch.cuda.mem_get_info(0)
        samples.append(total-free)
    def monitor():
        while not stopped.wait(0.02):
            sample()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(0)
    sample()
    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    result = {}
    started = time.monotonic()
    try:
        yield result
        torch.cuda.synchronize()
    finally:
        stopped.set()
        thread.join()
        sample()
        result.update(wall_seconds=time.monotonic()-started, cuda_allocated_peak=torch.cuda.max_memory_allocated(0),
                      cuda_reserved_peak=torch.cuda.max_memory_reserved(0), device_used_baseline=samples[0],
                      device_used_sampled_peak=max(samples), device_samples=len(samples))


def collect_source(cache):
    rows = [[] for _ in cache.layers]
    for index, layer in enumerate(cache.layers):
        previous = layer.update
        def tracked(k, v, *args, old=previous, slot=rows[index], **kwargs):
            slot.append((k.detach().clone(), v.detach().clone()))
            return old(k, v, *args, **kwargs)
        layer.update = tracked
    return rows


def kv_report(cache, recorded, sequence_length):
    if isinstance(cache,TieredCache):
        cache.flush()
    output = []
    for i, layer in enumerate(cache.layers):
        kv = layer.master() if isinstance(cache,TieredCache) else (layer.keys, layer.values)
        if any(t.shape[-2] != sequence_length for t in kv):
            raise ValueError(f"incorrect cache sequence dimension at layer {i}: {kv[0].shape}")
        tensors = [digest(t) for t in kv]
        if recorded is not None:
            if not recorded[i]:
                raise ValueError(f"no incoming KV captured in layer {i}")
            for j in (0,1):
                incoming = torch.cat([pair[j] for pair in recorded[i]],dim=-2)
                tensors[j]["copy_exact"] = digest(incoming) == tensors[j]
            recorded[i].clear()
        output.append(tensors)
    return output


def plain_kv(kv):
    return [[(t["shape"],t["dtype"],t["sha256"]) for t in layer] for layer in kv]


def generate(model, point, ids, cache, force=None, audit=False):
    kwargs = dict(cache=cache, attention_mask=torch.ones_like(ids), use_cache=True, disable_compile=True,
                  prefill_chunk_size=point.chunk, do_sample=False, num_beams=1,
                  min_new_tokens=point.new, max_new_tokens=point.new, eos_token_id=None, pad_token_id=0,
                  return_dict_in_generate=audit, output_logits=audit)
    if force is not None:
        kwargs["logits_processor"] = LogitsProcessorList([Force(ids.shape[-1],force)])
    with torch.inference_mode(), bench._sdpa_kernel(point):
        result = model.generate(input_ids=ids, **kwargs)
    seq = result.sequences if audit else result
    tokens = seq[0, ids.shape[-1]:].cpu().tolist()
    if len(tokens) != point.new or force is not None and tokens != force:
        raise ValueError("generate did not complete the requested fixed sequence")
    if audit and result.cache is not cache:
        raise ValueError("generate did not use supplied cache")
    return tokens, [x.detach().cpu() for x in result.logits] if audit else None


def plain(model, p, ids):
    with memory_scope() as stats:
        cache, _, _ = bench.make_kv_cache(p, model)
        try:
            tokens, _ = generate(model, p, ids, cache)
        finally:
            bench._release(cache)
    return tokens, stats


def audited(model, p, ids, force, reuse=False):
    cache, _, _ = bench.make_kv_cache(p, model)
    try:
        if reuse:
            warm_ids = ids[:, :57]
            generate(model, replace(p,prompt=57,chunk=16,new=3),warm_ids,cache)
            cache.release()
            cache.allocator.check_invariants()
            if len(cache.allocator.table) or any(layer.get_seq_length() for layer in cache.layers):
                raise ValueError("cache did not release pre-existing blocks")
        recorded = collect_source(cache) if isinstance(cache,TieredCache) else None
        calls = bench._Forwards(model)
        try:
            tokens, logits = generate(model, p, ids, cache, force=force, audit=True)
        finally:
            calls.close()
        return logits, kv_report(cache,recorded,p.prompt+p.new-1), calls.lengths
    finally:
        bench._release(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--model-preset", choices=("qwen3-0.6b", "qwen3-4b-2507"), default="qwen3-0.6b")
    ap.add_argument("--protocol-only",action="store_true")
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    save(out/"protocol.json", {**PROTOCOL, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), "prompt_file": str(args.prompt_file), "prompt_source_sha256": hashlib.sha256(args.prompt_file.read_bytes()).hexdigest()})
    if args.protocol_only:
        return
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(20*GIB/device.total_memory,0)
    config=bench.Point(method="native",model=args.model_preset,checkpoint=str(args.checkpoint),
                       revision=args.checkpoint.name,prompt_file=str(args.prompt_file),prompt=2053,new=32,chunk=512,block_tokens=256,
                       dtype="bfloat16",device="cuda",attn="sdpa",sdpa_backend="efficient",
                       repeats=1,warmup=False,budget_bytes=20*GIB)
    model=bench.build_model(config)
    ids, provenance=bench.prepare_inputs(config, model)
    if ids.shape != (1,2053):
        raise ValueError("unexpected tokenizer output shape")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False)
    source_tokens=tokenizer.encode(args.prompt_file.read_text(encoding="utf-8"),add_special_tokens=False)
    if source_tokens[:2053] != ids[0].cpu().tolist():
        raise ValueError("benchmark input differs from archived text prefix")
    provenance.update(source_path=str(args.prompt_file),source_sha256=hashlib.sha256(args.prompt_file.read_bytes()).hexdigest(),
                      total_file_tokens=len(source_tokens),selection="first 2053 tokens without special tokens")
    save(out/"input.json",dict(provenance=provenance,token_ids=ids[0].cpu().tolist()))
    results={"environment":bench.environment(),"point":asdict(config),"provenance":provenance,
             "probe":{},"methods":{}}
    def dump(): save(out/"verification.json",results)
    short=ids[:, :257]
    reference_tokens=None; probe_logits={}
    for backend in ("efficient","math"):
        pp=replace(config,prompt=257,new=4,chunk=128,sdpa_backend=backend)
        try:
            tokens, mem=plain(model,pp,short)
            if reference_tokens is None: reference_tokens=tokens
            logits, _, calls=audited(model,pp,short,reference_tokens)
            results["probe"][backend]=dict(ok=True,greedy=tokens,memory=mem,forwards=calls)
            probe_logits[backend]=logits
        except (RuntimeError,ValueError) as exc:
            results["probe"][backend]=dict(ok=False,error=f"{type(exc).__name__}: {exc}")
        dump()
    if not probe_logits: raise RuntimeError("neither pinned efficient nor pinned math completed real-model prefill/decode")
    if len(probe_logits)==2:
        results["probe_logit_efficient_vs_math"]=comparisons(probe_logits["efficient"],probe_logits["math"])
    backend=next(b for b in ("efficient","math") if b in probe_logits)
    config=replace(config,sdpa_backend=backend)
    results["chosen_kernel"]=backend
    dump()
    expected=None; std_logits=None; std_kv=None; std_calls=None; whole_logits=None; whole_greedy=None; whole_kv=None
    for name,method,resident,ch,reuse in [
        ("native_1","native","",512,False),("native_2","native","",512,False),
        ("B1","B1","",512,False),("B2","B2","",512,False),("B3","B3","spread:7",512,False),
        ("B2_reuse","B2","",512,True),("native_whole","native","",None,False),("native_whole_repeat","native","",None,False)]:
        p=replace(config,method=method,resident=resident,chunk=ch)
        tokens,mem=plain(model,p,ids)
        if expected is None: expected=tokens
        logits,kv,calls=audited(model,p,ids,expected,reuse)
        if len(logits)!=p.new or len(kv)!=model.config.num_hidden_layers:
            raise ValueError("incomplete logit or cache coverage")
        expected_calls = ([512,512,512,512,5] if ch else [p.prompt]) + [1]*(p.new-1)
        if calls != expected_calls: raise ValueError(f"requested chunking vs observed model calls: {calls}")
        if std_logits is None: std_logits, std_kv, std_calls=logits, plain_kv(kv), calls
        comp=comparisons(logits,std_logits)
        copied=all(t.get("copy_exact",True) for layer in kv for t in layer)
        row={"greedy":tokens,"first_greedy_divergence_zero_based":split_at(tokens,expected),
             "teacher_forced_tokens":expected,"memory":mem,"forwards":calls,"call_schedule_matches":calls==std_calls,
             "teacher_forced_logits":comp,"kv_matches_native":plain_kv(kv)==std_kv,
             "kv_bytes_checked":sum(t["bytes"] for layer in kv for t in layer),
             "kv_copy_exact":copied if method!="native" else None,"kv":kv,"released_then_reused":reuse}
        if ch is None:
            if whole_logits is None:
                whole_logits, whole_greedy, whole_kv = logits, tokens, plain_kv(kv)
            else:
                row["native_whole_reproducibility"] = {"logits":comparisons(logits,whole_logits),
                    "greedy_equal":tokens==whole_greedy,"kv_identical":plain_kv(kv)==whole_kv}
            row["passes_cross_path_threshold"]=(comp["max_abs"]<=PROTOCOL["cross_path"]["max_absolute_logit_difference"]
                                                and comp["mean_abs"]<=PROTOCOL["cross_path"]["mean_absolute_logit_difference"])
        else:
            row["passes_same_path"]=comp["bit_exact"] and tokens==expected and copied and row["kv_matches_native"] and calls==std_calls
        results["methods"][name]=row; dump()
        print(name,"strict",row.get("passes_same_path"),"cross",row.get("passes_cross_path_threshold"),
              "max",comp["max_abs"],"KV bytes",row["kv_bytes_checked"],flush=True)
    same = {"native_1", "native_2", "B1", "B2", "B3", "B2_reuse"}
    if set(results["methods"]) != same | {"native_whole", "native_whole_repeat"}:
        raise ValueError("incomplete checkpoint verification")
    results["passes_same_path"]=all(results["methods"][name]["passes_same_path"] for name in same)
    results["passes_whole_vs_chunk"]=results["methods"]["native_whole"]["passes_cross_path_threshold"]
    results["completed_utc"]=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
    dump()
    if not results["passes_same_path"] or not results["passes_whole_vs_chunk"]:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
