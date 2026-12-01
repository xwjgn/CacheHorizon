"""``generate`` with a real model architecture on CUDA (skipped without one).

The other GPU tests feed random KV straight into ``update``. These run
``model.generate`` end to end through ``proj21_hf.bench`` with Qwen3-0.6B's
architecture and random bf16 weights (nothing is downloaded):

* every tiered level generates the same tokens as ``DynamicCache`` with the
  same prefill chunk, at 4K and at a 16K context;
* the bytes moved equal ``residency.traffic_of`` for the forwards that ran;
* the copy counters, host times and compute stream stalls of a profiled
  long-context run are consistent (copies = loads + write-backs, events
  recorded, stalls within the decode time).

Run with ``python -m unittest tests.gpu.test_hf_generate_cuda -v``; it needs
about 3 GiB of device memory and a few minutes. Times printed here are for
orientation only: speed is measured by scripts/b3_bench.py, one process per
point.
"""

import importlib.util
import os
import unittest

HAS_CUDA = False
if all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers")):
    import torch

    try:
        from transformers.cache_utils import CacheLayerMixin  # noqa: F401
        HAS_CUDA = torch.cuda.is_available()
    except ImportError:
        pass

if HAS_CUDA:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from proj21_hf.bench import Point, build_model, measure_once


def point(method, prompt, **changes):
    values = dict(method=method, model="qwen3-0.6b", prompt=prompt, new=8, chunk=1024, block_tokens=1024)
    values.update(changes)
    return Point(**values)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device and Transformers with CacheLayerMixin")
class GenerateCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(point("native", 16384))
        generator = torch.Generator(device="cpu").manual_seed(1)
        cls.ids = torch.randint(3, cls.model.config.vocab_size, (1, 16384), generator=generator).to("cuda")

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.ids
        torch.cuda.empty_cache()

    def run_point(self, p):
        return measure_once(self.model, p, self.ids[:, :p.prompt])

    def check_bytes(self, run, method):
        flow, total = run["layout"]["traffic"], run["stats_total"]
        self.assertEqual(total["load_bytes"], flow["h2d_prefill"] + flow["h2d_decode"])
        written = flow["d2h_prefill"] + flow["d2h_decode"]
        if method == "B0":  # rewrites the whole layer every update: more than the new tokens
            self.assertGreater(total["writeback_bytes"], written)
        else:
            self.assertEqual(total["writeback_bytes"], written)

    def test_tokens_match_native(self):
        for prompt in (4096, 16384):
            native = self.run_point(point("native", prompt))
            cases = [("B0", ""), ("B1", ""), ("B2", ""), ("B3", "spread:7"), ("B3", "first:14")]
            if prompt > 4096:
                cases = [("B2", ""), ("B3", "spread:14")]  # B0/B1 are slow and covered at 4K
            for method, resident in cases:
                with self.subTest(prompt=prompt, method=method, resident=resident):
                    run = self.run_point(point(method, prompt, resident=resident))
                    self.assertEqual(run["tokens_sha256"], native["tokens_sha256"])
                    self.check_bytes(run, method)
                    print(f"\n{method} {resident or '-'} T={prompt}: ttft {run['ttft_seconds']:.3f} s, "
                          f"tpot {run['tpot_seconds'] * 1e3:.1f} ms (native {native['tpot_seconds'] * 1e3:.1f})")

    def test_profiled_copy_costs(self):
        run = self.run_point(point("B2", 16384, profile=True))
        self.check_bytes(run, "B2")
        stats, counters, step = run["stats_total"], run["counters_total"], run["decode_step"]
        self.assertEqual(counters["copies_h2d"], stats["loads"] + stats["wasted_prefetches"])
        self.assertEqual(counters["copies_d2h"], stats["writebacks"])
        self.assertGreaterEqual(counters["events"], counters["copies_h2d"] + counters["copies_d2h"])
        self.assertEqual(step["steps"], 7)
        blocks = -(-16384 // 1024)
        self.assertGreaterEqual(step["copies_h2d"], 28 * blocks)  # every streaming layer reloads its blocks
        self.assertGreaterEqual(step["host_seconds"], step["blocked_seconds"])
        self.assertGreaterEqual(step["stall_seconds"], 0)
        self.assertLessEqual(step["stall_seconds"], run["tpot_seconds"] + 1e-3)
        print(f"\nB2 T=16384 per decode step: {step['copies']:.0f} copies of "
              f"{step['mean_copy_bytes'] / 2**20:.2f} MiB, {step['events']:.0f} events, host "
              f"{step['host_seconds'] * 1e3:.1f} ms (blocked {step['blocked_seconds'] * 1e3:.1f}), "
              f"stall {step['stall_seconds'] * 1e3:.1f} ms, tpot {run['tpot_seconds'] * 1e3:.1f} ms")


if __name__ == "__main__":
    unittest.main()
