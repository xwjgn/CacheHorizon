"""Failed layer-slot copies in ``TieredCache`` (DEVELOPMENT.md section 5.3).

``LayerSlotBackend`` itself never fails, so the engine's failure path (a load
or write-back that ends ``FAILED``) was not exercised by the other tests. Here
a subclass reports chosen copies as failed. Whatever copy fails, at any level:
the update raises ``TieredCacheError`` instead of returning stale or partial
KV, nothing is left in flight, and ``release()`` frees every byte on both
tiers with the allocator's invariants intact. Every copy number of a clean run
is tried, so the last forward's wrap-around prefetch (waited for by
``flush()``) is covered too. Runs on the CPU (B2/B3 on the emulation of
asynchronous slots; B3 with layer 1 resident).
"""

from dataclasses import replace
import importlib.util
import unittest

HAS_HF = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
if HAS_HF:
    try:
        from transformers.cache_utils import CacheLayerMixin  # noqa: F401
    except ImportError:
        HAS_HF = False

if HAS_HF:
    import torch

    from proj21_core.allocator import Allocator
    from proj21_core.tiers import IoKind, IoStatus, Tier
    from proj21_hf.cache import TieredCache, TieredCacheError
    from proj21_hf.layer_slots import LayerSlotBackend
    from proj21_storage.cpu_backend import CpuPoolBackend

    class FaultySlots(LayerSlotBackend):
        """Reports the copies numbered in ``fail`` (counted per direction) as failed."""

        def __init__(self, *args, fail=(), **kwargs):
            super().__init__(*args, **kwargs)
            self.fail = set(fail)
            self.seen = {IoKind.WRITE: 0, IoKind.READ: 0}

        def poll_completions(self, max_items=None):
            out = []
            for completion in super().poll_completions(max_items):
                self.seen[completion.kind] += 1
                if (completion.kind, self.seen[completion.kind]) in self.fail:
                    completion = replace(completion, status=IoStatus.FAILED, error="injected")
                out.append(completion)
            return out

LAYERS = 3
STEPS = (9, 1, 1, 6, 1)
LEVELS = ("B0", "B1", "B2", "B3")
RESIDENT = {"B3": (1,)}


@unittest.skipUnless(HAS_HF, "needs torch and Transformers with CacheLayerMixin")
class TransferFailures(unittest.TestCase):
    def build(self, level, fail):
        slots = 2 if level in ("B2", "B3") else 1
        resident = RESIDENT.get(level, ())
        cpu = CpuPoolBackend.create(1 << 20, backend="torch", slab_bytes=1 << 16, min_class=256)
        gpu = FaultySlots(64 * 1024 * slots, device="cpu", slots=slots, asynchronous=slots == 2,
                          resident_bytes=64 * 1024 * len(resident), fail=fail)
        allocator = Allocator({Tier.CPU: cpu, Tier.GPU: gpu})
        cache = TieredCache(LAYERS, allocator, level=level, block_tokens=4, resident=resident)
        return cache, gpu

    def drive(self, cache):
        """Updates until one raises; every update that returns gives the exact history."""
        generator = torch.Generator().manual_seed(0)
        history = {}
        for tokens in STEPS:
            for layer in range(LAYERS):
                keys, values = (torch.randn(1, 2, tokens, 8, generator=generator) for _ in range(2))
                history.setdefault(layer, []).append((keys, values))
                out_k, out_v = cache.layers[layer].update(keys, values)
                self.assertTrue(torch.equal(out_k, torch.cat([k for k, _ in history[layer]], dim=2)))
                self.assertTrue(torch.equal(out_v, torch.cat([v for _, v in history[layer]], dim=2)))
        cache.flush()

    def copies(self, level):
        """How many copies of each direction a clean run makes."""
        cache, gpu = self.build(level, set())
        self.drive(cache)
        cache.release()
        return dict(gpu.seen)

    def test_any_failed_copy_raises_and_releases_cleanly(self):
        for level in LEVELS:
            copies = self.copies(level)
            for kind in (IoKind.WRITE, IoKind.READ):  # H2D load, D2H write-back
                for number in range(1, copies[kind] + 1):
                    with self.subTest(level=level, kind=kind.name, copy=number):
                        cache, gpu = self.build(level, {(kind, number)})
                        with self.assertRaises(TieredCacheError):
                            self.drive(cache)
                        self.assertEqual(cache.allocator.table.transfers(), [], "copies left in flight")
                        self.assertEqual(gpu.pending(), 0)
                        cache.release()
                        cache.allocator.check_invariants()
                        self.assertEqual(len(cache.allocator.table), 0)
                        for tier in (Tier.CPU, Tier.GPU):
                            self.assertEqual(cache.allocator.backend(tier).usage().allocated_bytes, 0)

    def test_no_failure_is_the_control(self):
        for level in LEVELS:
            with self.subTest(level=level):
                cache, gpu = self.build(level, set())
                self.drive(cache)
                self.assertGreater(gpu.seen[IoKind.WRITE], 14)
                self.assertGreater(gpu.seen[IoKind.READ], 14)
                cache.release()
                self.assertEqual(len(cache.allocator.table), 0)
                for tier in (Tier.CPU, Tier.GPU):
                    self.assertEqual(cache.allocator.backend(tier).usage().allocated_bytes, 0)


if __name__ == "__main__":
    unittest.main()
