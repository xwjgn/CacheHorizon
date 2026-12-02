"""``TieredCache`` B0 to B3 on a real CUDA device (skipped without one).

Run on a CUDA machine with ``python -m unittest tests.gpu.test_hf_tiered_cuda -v``
(passed on the RTX 5060 Ti with torch 2.8 and Transformers 4.57.1, PR #12;
environment B on a GPU is still to do). These tests feed random KV straight
into ``update``; ``test_hf_generate_cuda`` runs a model's ``generate``. Each update
must return the exact concatenation of the KV given so far, the pinned CPU
master copy must match, B2's side-stream copies must keep the ordering rules
of layer_slots.py, and the four times of every transfer must be ordered.
"""

import gc
import importlib.util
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
    from proj21_core.tiers import Tier
    from tests.integration.hf.driver import MIB, check_master, check_released, drive, make_cache

DECODE = [([0, 1, 2, 3], 1)] * 24
SCHEDULE = [([0, 1, 2, 3], 300), ([0, 1, 2, 3], 37)] + DECODE
ANCHOR_SLACK = 1e-3  # seconds: CUDA event times are read against a host-clock anchor


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device and Transformers with CacheLayerMixin")
class TieredCuda(unittest.TestCase):
    def run_level(self, level, dtype, block, record=False):
        resident = (1, 3) if level == "B3" else ()
        cache = make_cache(level, layers=4, block=block, cpu_bytes=64 * MIB, slot_bytes=16 * MIB,
                           device="cuda", record=record, resident=resident,
                           resident_bytes=16 * MIB if resident else 0)
        self.assertTrue(cache.allocator.backend(Tier.CPU).pool.arena.pinned)  # the master copy is pinned
        history = drive(self, cache, SCHEDULE, heads=8, head_dim=128, dtype=dtype, device="cuda")
        return cache, history

    def test_levels_return_exact_kv(self):
        for level in ("B0", "B1", "B2", "B3"):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for block in (16, 7):
                    with self.subTest(level=level, dtype=str(dtype), block=block):
                        cache, history = self.run_level(level, dtype, block)
                        check_master(self, cache, history)
                        slots = cache.allocator.backend(Tier.GPU)
                        cache.flush()
                        self.assertEqual(slots.pending(), 0)
                        check_released(self, cache)

    def test_b2_transfer_times_are_ordered(self):
        """Every transfer's submit <= done <= ready. The printed counts are a
        diagnostic only, not performance evidence: ``drive`` checks every
        update against a concatenated reference with ``torch.equal``, which
        synchronizes and reorders execution (design doc section 4.9; speed is
        measured by scripts/b3_bench.py, whose timed region checks nothing)."""
        cache, _ = self.run_level("B2", torch.bfloat16, 16, record=True)
        cache.flush()
        torch.cuda.synchronize()
        loads = [r for r in cache.records if r.kind == "load" and r.demand is not None]
        self.assertTrue(loads and all(r.prefetched for r in loads))
        for r in cache.records:
            self.assertEqual(r.state, "PUBLISHED")
            self.assertLessEqual(r.submit, r.done + ANCHOR_SLACK)
            self.assertLessEqual(r.done, r.ready + ANCHOR_SLACK)
        early = sum(1 for r in loads if r.done < r.demand)
        stats = cache.stats()
        print(f"\nB2 bf16 (diagnostic, synchronized by the checks): {len(loads)} prefetched loads, {early} "
              f"done before their update asked; mean wait {stats.wait_seconds / stats.demands * 1e6:.1f} us; "
              f"wasted {stats.wasted_prefetch_bytes} B")
        check_released(self, cache)

    def test_b3_plan_bytes_on_cuda(self):
        """The planner's bytes are what the device moved (bf16, 4 layers)."""
        from proj21_hf.residency import Geometry, chunks, choose, gather_bytes, make_cache as plan_cache

        geometry = Geometry(layers=4, bytes_per_token=2 * 8 * 128 * 2, block_tokens=16)
        prompt, new = 300, 25
        layer = geometry.blocks(prompt + new - 1) * geometry.block_bytes
        gather = gather_bytes(geometry, prompt, new)
        plan = choose(geometry, prompt, new, {64: 3 * layer + gather, 128: 2 * layer + gather})
        cache = plan_cache(plan, geometry, device="cuda")
        schedule = [([0, 1, 2, 3], size) for size in chunks(prompt, plan.chunk)] + [([0, 1, 2, 3], 1)] * (new - 1)
        history = drive(self, cache, schedule, heads=8, head_dim=128, dtype=torch.bfloat16, device="cuda")
        check_master(self, cache, history)
        cache.flush()
        stats = cache.stats()
        self.assertEqual((stats.load_bytes, stats.writeback_bytes), (plan.traffic.h2d, plan.traffic.d2h))
        check_released(self, cache)

    def test_b3_gather_peak_on_cuda(self):
        """What one update adds to the allocated peak stays within the planner's
        gather_bytes (bf16, 3 layers, one of them resident, 1000-token history)."""
        from proj21_hf.residency import Geometry, cache_bytes, choose, gather_bytes, make_cache as plan_cache

        # Start from a cold allocator. Earlier tests' caches live in reference
        # cycles until collected, and their cached segments would hold this
        # cache's slot buffer; a gather tensor carved from the rest of such a
        # segment gets the whole free block when the remainder is under 1 MiB,
        # and memory_allocated counts the whole block (+385024 B after B2).
        gc.collect()
        torch.cuda.empty_cache()
        heads, head_dim = 8, 128
        geometry = Geometry(layers=3, bytes_per_token=2 * heads * head_dim * 2, block_tokens=16)
        prompt, new = 1000, 2
        layer = cache_bytes(geometry, prompt, new, 1)[1]
        plan = choose(geometry, prompt, new, {prompt: 3 * layer + gather_bytes(geometry, prompt, new)})
        self.assertEqual(plan.resident, (2,))
        cache = plan_cache(plan, geometry, device="cuda")
        generator = torch.Generator(device="cpu").manual_seed(0)

        def kv(tokens):
            return [torch.randn(1, heads, tokens, head_dim, generator=generator)
                    .to(dtype=torch.bfloat16, device="cuda") for _ in range(2)]

        for index in range(3):
            cache.layers[index].update(*kv(prompt))  # outputs dropped, as attention does
        for index in range(3):  # the decode update: the request's longest layer
            keys, values = kv(1)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # each update measured from the same cold state
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            out_k, out_v = cache.layers[index].update(keys, values)
            torch.cuda.synchronize()
            added = torch.cuda.max_memory_allocated() - base
            returned = out_k.nbytes + out_v.nbytes
            self.assertEqual(returned, plan.gather_bytes // 2)
            self.assertGreaterEqual(added, returned)
            self.assertLessEqual(added, plan.gather_bytes + 64 * 1024, f"layer {index}")  # 512 B rounding per tensor
            print(f"\nlayer {index} ({'resident' if index in plan.resident else 'streaming'}): update peak "
                  f"+{added} B, planner gather_bytes {plan.gather_bytes} B")
            del out_k, out_v
        check_released(self, cache)


if __name__ == "__main__":
    unittest.main()
