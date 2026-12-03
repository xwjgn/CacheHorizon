"""Independent 2,053-token same-chunk comparison against HF DynamicCache on the 3090."""
from dataclasses import asdict, replace
import hashlib
import json
import sys
from pathlib import Path
import torch

study = Path(__file__).resolve().parent
src = study / "source"
sys.path.insert(0, str(src / "scripts"))
import check_hf_checkpoint as audit
from proj21_hf import bench


def run():
    cfg = json.loads((study / "protocol.json").read_text())["baseline"]
    base = bench.Point(**{**cfg, "prompt":2053, "chunk":2048, "repeats":1, "warmup":False, "method":"native"})
    torch.cuda.set_per_process_memory_fraction(base.budget_bytes / torch.cuda.get_device_properties(0).total_memory, 0)
    model = bench.build_model(base)
    ids, provenance = bench.prepare_inputs(base, model)
    reference = None
    out = {"point":asdict(base),
           "provenance":provenance,"source_manifest_sha256":hashlib.sha256((src/"manifest.json").read_bytes()).hexdigest(),
           "modes":{}}
    for name, p in (("native",base), ("native_repeat",base), ("legacy",replace(base,method="B3")),
                    ("direct",replace(base,method="B3",single_gather=True))):
        torch.cuda.empty_cache()
        cache, _, _ = bench.make_kv_cache(p, model)
        try:
            recorded = audit.collect_source(cache) if p.method == "B3" else None
            tokens, logits = audit.generate(model,p,ids,cache,audit=True)
            kv = audit.kv_report(cache, recorded, p.prompt + p.new - 1)
            if len(kv) != 36 or len(tokens) != 32 or len(logits) != 32:
                raise ValueError("wrong number of layers or steps")
            if reference is None:
                reference = tokens, logits, audit.plain_kv(kv)
            report = audit.comparisons(logits, reference[1])
            layer_match = audit.plain_kv(kv) == reference[2]
            copy_exact = all(t["copy_exact"] for pair in kv for t in pair) if recorded is not None else None
            out["modes"][name] = {"point":asdict(p), "tokens":tokens, "same_tokens":tokens==reference[0], "logits":report,
                                   "kv":kv, "same_kv":layer_match, "incoming_copy_exact":copy_exact}
        finally:
            bench._release(cache)
            del cache
    audit.save(study/"short-check.json",out)
    for name, result in out["modes"].items():
        if not (result["same_tokens"] and result["same_kv"] and result["logits"]["bit_exact"]
                and result["incoming_copy_exact"] is not False):
            raise ValueError(f"native mismatch for {name}; see short-check.json")
    print("4B native repeat, legacy and direct: 32/32 raw logits, tokens and all 36 layers' K/V byte-exact")

if __name__ == "__main__":
    run()
