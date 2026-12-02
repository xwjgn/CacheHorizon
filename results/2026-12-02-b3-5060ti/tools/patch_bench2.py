"""Local fix to src/proj21_hf/bench.py for the B3 GPU runs (run from the repo root).

1. torch 2.8: set_per_process_memory_fraction needs a device index, not torch.device("cuda").
   Applied only while the branch still passes `device`.
2. Only on commits without their own handling (no "use_gqa_in_sdpa" in bench.py): with
   sdpa_backend="efficient", GQA goes through repeat_kv (Transformers 4.57.1 would pass
   enable_gqa=True, which the memory-efficient kernel refuses).
Prints what it changed; "nothing to patch" if the branch has both fixes.
"""
from pathlib import Path

path = Path("src/proj21_hf/bench.py")
text = path.read_text(encoding="utf-8")
done = []
old1 = "torch.cuda.set_per_process_memory_fraction(min(1.0, point.budget_bytes / total), device)"
new1 = ("torch.cuda.set_per_process_memory_fraction(min(1.0, point.budget_bytes / total),\n"
        "                                                     device.index if device.index is not None\n"
        "                                                     else torch.cuda.current_device())")
if text.count(old1) == 1:
    text = text.replace(old1, new1)
    done.append("device index")
old2 = "    from torch.nn.attention import SDPBackend, sdpa_kernel\n"
if "use_gqa_in_sdpa" not in text and text.count(old2) == 1:
    text = text.replace(old2, "    if point.sdpa_backend == \"efficient\":  # local fix: no enable_gqa\n"
                              "        import transformers.integrations.sdpa_attention as sdpa_module\n"
                              "        sdpa_module.use_gqa_in_sdpa = lambda *args, **kwargs: False\n" + old2)
    done.append("gqa")
path.write_text(text, encoding="utf-8")
print("patched: " + ", ".join(done) if done else "nothing to patch")
