"""Check real GPT-Neo mixed local/global attention beyond its first window on CUDA."""
import argparse
import dataclasses
import hashlib
import json
import runpy
from pathlib import Path
import sys

import torch

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "src"))
from proj21_hf import bench

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    p = bench.Point(method="native", model="gpt-neo-125m", checkpoint=str(args.checkpoint),
                    revision=args.checkpoint.name, prompt_file=str(args.prompt_file), prompt=309, new=8, chunk=73,
                    block_tokens=32, device="cuda", dtype="bfloat16", attn="eager", warmup=False)
    api = runpy.run_path(str(repo / "scripts/check_hf_checkpoint.py"))
    model = bench.build_model(p)
    ids, provenance = bench.prepare_inputs(p, model)
    window = model.config.window_size
    types = model.config.attention_layers
    assert types == ["global", "local"] * 6 and window == 256 and p.prompt > window
    with torch.inference_mode():
        inspection = model(input_ids=ids, use_cache=False, output_attentions=True,
                           return_dict=True).attentions
    assert inspection is not None and len(inspection) == len(types)
    masked = []
    for kind, weights in zip(types, inspection):
        row = weights[0, :, -1, :]
        outside = row[:, :p.prompt-window]
        count = int(torch.count_nonzero(outside).item())
        inside = row[:, -window:]
        assert row.shape[-1] == p.prompt and inside.sum().item() > 0
        assert (count == 0) == (kind == "local"), (kind, count)
        masked.append(dict(type=kind, outside_window_entries=outside.numel(), outside_nonzero=count))
    del inspection
    methods = {}
    expected = None
    golden_logits = None
    golden_kv = None
    for method, resident in [("native",""),("B1",""),("B2",""),("B3","spread:3")]:
        point = dataclasses.replace(p, method=method, resident=resident)
        tokens, mem = api["plain"](model, point, ids)
        if expected is None: expected = tokens
        logits, kv, calls = api["audited"](model, point, ids, expected)
        if golden_logits is None:
            golden_logits, golden_kv = logits, api["plain_kv"](kv)
        comparison = api["comparisons"](logits, golden_logits)
        equal_kv = api["plain_kv"](kv) == golden_kv
        copy_ok = None if method=="native" else all(t["copy_exact"] for pair in kv for t in pair)
        methods[method] = dict(greedy=tokens, forward_lengths=calls, memory=mem,
                               logits=comparison, kv_equal_native=equal_kv, incoming_copy_exact=copy_ok,
                               stored_tokens_per_layer=[pair[0]["shape"][-2] for pair in kv],
                               pass_same_path=tokens==expected and comparison["bit_exact"] and equal_kv and copy_ok is not False)
    result = dict(preset=p.model,provenance=provenance,protocol=dataclasses.asdict(p),window=window,
                  masks=masked,methods=methods,passed=all(methods[m]["pass_same_path"] for m in ("native","B1","B2","B3")),
                  scope="Local masks enforced by the model; the measured KV representation retains full history in both native and tiered caches.")
    (args.out / "verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print("actual masked layers", sum(x["type"]=="local" for x in masked), "accepted", result["passed"],flush=True)
    if not result["passed"]: raise SystemExit(2)

if __name__ == "__main__":
    main()
