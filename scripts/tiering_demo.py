"""Mode B with heat monitoring and cold blocks on the SSD: a small end-to-end run.

Builds a random-weight Qwen3 from its config (no download), generates with
stock ``DynamicCache`` and with ``TieredCache`` at the chosen level in three
variants, and reports:

* ``off``      -- no tiering hook (the overhead baseline);
* ``monitor``  -- heat monitoring only (no SSD tier);
* ``ssd``      -- monitoring plus cold blocks on an SSD file, with the CPU
  budget set to ``--cpu-fraction`` of the run's KV.

For each: bit-identity of tokens and logits against ``DynamicCache``, wall
time per generated token, transfer bytes, and for ``ssd`` the per-layer heat,
the last plan and the telemetry counters. On a machine without CUDA the GPU
slots are emulated on the CPU, so times say nothing about GPU performance;
use it for correctness and overhead, not speed.

    python scripts/tiering_demo.py --layers 8 --prompt 512 --new 64 --chunk 128

Writes ``results/local/tiering_demo.json`` (not committed) unless --out is given.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from proj21_core.telemetry import Telemetry  # noqa: E402
from proj21_core.tiers import Tier  # noqa: E402
from proj21_hf.cache import TieredCache, build_allocator  # noqa: E402
from proj21_hf.tiering import HotnessTiering, TieringConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def model(args: argparse.Namespace) -> Qwen3ForCausalLM:
    torch.manual_seed(args.seed)
    config = Qwen3Config(vocab_size=257, hidden_size=args.heads * args.head_dim, intermediate_size=128,
                         num_hidden_layers=args.layers, num_attention_heads=args.heads,
                         num_key_value_heads=args.kv_heads, head_dim=args.head_dim,
                         max_position_embeddings=args.prompt + args.new + 8, attention_dropout=0.0,
                         bos_token_id=1, pad_token_id=0, eos_token_id=None, use_cache=True,
                         use_sliding_window=False)
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config).eval()


def generate(net: Qwen3ForCausalLM, ids: torch.Tensor, cache, args: argparse.Namespace):
    start = time.perf_counter()
    with torch.inference_mode():
        out = net.generate(input_ids=ids, attention_mask=torch.ones_like(ids), cache=cache,
                           cache_implementation=None, prefill_chunk_size=args.chunk, disable_compile=True,
                           use_cache=True, do_sample=False, num_beams=1, max_new_tokens=args.new,
                           return_dict_in_generate=True, output_logits=True, eos_token_id=None, pad_token_id=0)
    return out, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--prompt", type=int, default=512)
    parser.add_argument("--new", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--level", default="B2", choices=["B1", "B2", "B3"])
    parser.add_argument("--cpu-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "local" / "tiering_demo.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    net = model(args)
    ids = torch.randint(3, 257, (1, args.prompt), generator=torch.Generator().manual_seed(args.seed + 1))
    native, native_seconds = generate(net, ids, DynamicCache(config=net.config), args)

    tokens = args.prompt + args.new
    per_token = 2 * args.kv_heads * args.head_dim * 4  # fp32 keys and values, one layer
    layer_bytes = -(-tokens // args.block) * args.block * per_token
    slot = 1 << (2 * layer_bytes - 1).bit_length()
    slots = 1 if args.level == "B1" else 2
    resident = (args.layers // 2,) if args.level == "B3" else ()
    kv_bytes = (args.layers - len(resident)) * layer_bytes
    slab = 64 * 1024
    cpu_bytes = -(-4 * kv_bytes // slab) * slab
    report = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "scope": "CPU run; GPU slots emulated on the CPU when CUDA is absent: correctness and "
                       "overhead only, not GPU performance",
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "transformers": transformers.__version__, "commit": _commit()},
              "streaming_kv_bytes": kv_bytes, "native_seconds": native_seconds, "variants": {}}
    for variant in ("off", "monitor", "ssd"):
        with tempfile.TemporaryDirectory() as directory:
            ssd = variant == "ssd"
            alloc = build_allocator(cpu_bytes=cpu_bytes, slot_bytes=slots * slot, device="cpu", slab_bytes=slab,
                                    slots=slots, resident_bytes=slot * len(resident), asynchronous=slots == 2,
                                    ssd_path=Path(directory) / "kv.bin" if ssd else None,
                                    ssd_bytes=4 * kv_bytes + (1 << 20))
            telemetry = Telemetry("benchmark")
            tiering = None
            if variant != "off":
                limit = int(args.cpu_fraction * kv_bytes) if ssd else None
                tiering = HotnessTiering(TieringConfig(cpu_limit=limit), telemetry=telemetry)
            cache = TieredCache(args.layers, alloc, level=args.level, block_tokens=args.block, tiering=tiering,
                                resident=resident)
            out, seconds = generate(net, ids, cache, args)
            same = torch.equal(out.sequences, native.sequences) and all(
                torch.equal(a, b) for a, b in zip(out.logits, native.logits))
            stats = cache.stats()
            row = {"bit_identical": same, "seconds": seconds, "seconds_per_new_token": seconds / args.new,
                   "load_bytes": stats.load_bytes, "writeback_bytes": stats.writeback_bytes,
                   "stage_bytes": stats.stage_bytes, "spill_bytes": stats.spill_bytes,
                   "promotion_bytes": stats.promotion_bytes,
                   "cpu_peak_hint_bytes": alloc.backend(Tier.CPU).usage().allocated_bytes}
            if tiering is not None:
                row["heat_by_layer"] = [{k: v for k, v in r.items() if k in (
                    "layer", "resident", "blocks", "cold_blocks", "reads", "writes", "mean_rate", "min_rate",
                    "max_rate", "wait_seconds")} for r in tiering.layer_report(cache)]
                row["counts"] = dict(tiering.counts)
                row["telemetry"] = telemetry.counters()["events"]
                if tiering.last_plan is not None:
                    row["last_plan"] = tiering.last_plan.summary()
                    some = sorted(tiering.cold)[:1]
                    if some:
                        row["example_reason"] = tiering.last_plan.explain(some[0])
                row["rank_layers"] = [r.reason for r in tiering.rank_layers(cache)[:3]]
            report["variants"][variant] = row
            cache.release()
            if ssd:
                alloc.backend(Tier.SSD).close()
            print(f"{variant:8s} bit-identical={same} {seconds / args.new * 1e3:8.2f} ms/token "
                  f"stage={stats.stage_bytes} spill={stats.spill_bytes}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    main()
