"""``TieredCache`` B0 to B2 on a real CUDA device (skipped without one).

Pending GPU acceptance (DEVELOPMENT.md section 7): run on the target machine
with ``python -m unittest tests.gpu.test_hf_tiered_cuda -v``. Each update
must return the exact concatenation of the KV given so far, the pinned CPU
master copy must match, B2's side-stream copies must keep the ordering rules
of layer_slots.py, and the four times of every transfer must be ordered.
"""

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
        cache = make_cache(level, layers=4, block=block, cpu_bytes=64 * MIB, slot_bytes=16 * MIB,
                           device="cuda", record=record)
        self.assertTrue(cache.allocator.backend(Tier.CPU).pool.arena.pinned)  # the master copy is pinned
        history = drive(self, cache, SCHEDULE, heads=8, head_dim=128, dtype=dtype, device="cuda")
        return cache, history

    def test_levels_return_exact_kv(self):
        for level in ("B0", "B1", "B2"):
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                for block in (16, 7):
                    with self.subTest(level=level, dtype=str(dtype), block=block):
                        cache, history = self.run_level(level, dtype, block)
                        check_master(self, cache, history)
                        slots = cache.allocator.backend(Tier.GPU)
                        cache.flush()
                        self.assertEqual(slots.pending(), 0)
                        check_released(self, cache)

    def test_b2_times_and_overlap(self):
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
        print(f"\nB2 bf16: {len(loads)} prefetched loads, {early} finished on the device before "
              f"their update asked; mean wait {stats.wait_seconds / stats.demands * 1e6:.1f} us; "
              f"wasted {stats.wasted_prefetch_bytes} B")
        check_released(self, cache)


if __name__ == "__main__":
    unittest.main()
