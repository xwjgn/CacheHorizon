"""``TieredCache`` driven layer by layer with random KV, B0 to B2 (CPU).

No model, so any installed Transformers with ``CacheLayerMixin`` will do.
B2 runs on the CPU emulation of the asynchronous slots (layer_slots.py): a
copy runs only when it is waited for (or at the next poll with
``run_on_poll``), so a missing dependency returns stale bytes and fails the
bit-for-bit checks.
"""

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

    from proj21_core.tiers import Tier
    from proj21_hf.cache import TieredCache, TieredCacheError
    from proj21_hf.residency import Geometry, chunks, traffic
    from tests.integration.hf.driver import check_master, check_released, drive, make_cache

REGULAR = [([0, 1, 2], 9), ([0, 1, 2], 1), ([0, 1, 2], 1), ([0, 1, 2], 6), ([0, 1, 2], 1)]
IRREGULAR = [([0, 1, 2], 5), ([2, 0], 3), ([1], 4), ([0, 2, 1], 1), ([1, 1, 0], 2), ([2, 1, 0], 7)]
VARIANTS = [("B0", {}), ("B1", {}), ("B2", {}), ("B2", {"run_on_poll": True}),
            ("B2", {"asynchronous": False}), ("B3", {"resident": (1,)}),
            ("B3", {"resident": (0, 2), "run_on_poll": True}), ("B3", {"resident": (0, 1, 2)}),
            ("B3", {})]


@unittest.skipUnless(HAS_HF, "needs torch and Transformers with CacheLayerMixin")
class TieredDirect(unittest.TestCase):
    def test_every_update_returns_the_full_history(self):
        for schedule in (REGULAR, IRREGULAR):
            for level, options in VARIANTS:
                for block in (1, 4, 7):
                    with self.subTest(schedule=len(schedule), level=level, block=block, **options):
                        cache = make_cache(level, block=block, **options)
                        history = drive(self, cache, schedule)
                        check_master(self, cache, history)
                        check_released(self, cache)

    def test_b2_moves_what_b1_moves(self):
        b1 = make_cache("B1")
        drive(self, b1, REGULAR)
        b2 = make_cache("B2")
        drive(self, b2, REGULAR)
        b2.flush()
        one, two = b1.stats(), b2.stats()
        self.assertEqual((two.loads, two.load_bytes), (one.loads, one.load_bytes))
        self.assertEqual((two.writebacks, two.writeback_bytes), (one.writebacks, one.writeback_bytes))
        # every load after the first forward was prefetched by the layer before
        self.assertEqual((two.prefetches, two.prefetch_bytes), (two.loads, two.load_bytes))
        self.assertEqual(one.prefetches, 0)
        # the last forward prefetched layer 0 for a forward that never came
        layer0 = b2.layers[0]
        self.assertEqual(two.wasted_prefetch_bytes, layer0.get_seq_length() * layer0.bytes_per_token)
        self.assertEqual(two.demands, 3 * len(REGULAR))
        for cache in (b1, b2):
            check_released(self, cache)

    def test_b2_overlaps_in_the_emulation(self):
        """Prefetched loads were submitted before the update that used them."""
        cache = make_cache("B2", record=True)
        drive(self, cache, REGULAR)
        cache.flush()
        loads = [r for r in cache.records if r.kind == "load"]
        writebacks = [r for r in cache.records if r.kind == "writeback"]
        self.assertTrue(loads and writebacks)
        for record in cache.records:
            self.assertEqual(record.state, "PUBLISHED")
            self.assertLessEqual(record.submit, record.done)
            self.assertLessEqual(record.done, record.ready)
        used = [r for r in loads if r.demand is not None]
        wasted = [r for r in loads if r.demand is None]
        self.assertTrue(used and wasted and all(r.prefetched for r in loads))
        for record in used:
            self.assertLess(record.submit, record.demand)
        self.assertEqual(sum(r.nbytes for r in used), cache.stats().load_bytes)
        self.assertEqual(sum(r.nbytes for r in writebacks), cache.stats().writeback_bytes)
        check_released(self, cache)

    def test_b1_and_b0_records(self):
        cache = make_cache("B1", record=True)
        drive(self, cache, REGULAR)
        loads = [r for r in cache.records if r.kind == "load"]
        self.assertTrue(loads)
        for record in loads:
            self.assertFalse(record.prefetched)
            self.assertLessEqual(record.demand, record.submit)
            self.assertLessEqual(record.submit, record.done)
            self.assertLessEqual(record.done, record.ready)
        self.assertGreater(cache.stats().wait_seconds, 0)
        check_released(self, cache)

    def test_b2_needs_two_slots(self):
        cache = make_cache("B1")
        with self.assertRaises(ValueError):
            TieredCache(3, cache.allocator, level="B2")
        cache.release()

    def test_dropping_the_cache_frees_its_memory_without_gc(self):
        """No reference cycle: the slot buffer and the pinned pool go as soon as
        the last reference to the cache does (several caches per process in
        the benchmarks)."""
        import gc
        import weakref

        for level, resident in (("B1", ()), ("B2", ()), ("B3", (1,))):
            with self.subTest(level=level):
                cache = make_cache(level, resident=resident)
                drive(self, cache, [([0, 1, 2], 6), ([0, 1, 2], 1)])
                cache.flush()
                cache.release()
                watched = [weakref.ref(x) for x in (cache, cache.slots.buffer, cache.allocator,
                                                    cache.tiered_layers[0])]
                layer = cache.layers[0]
                enabled = gc.isenabled()
                gc.disable()
                try:
                    del cache
                    self.assertEqual([w() is None for w in watched[:3]], [True, True, True])
                    with self.assertRaises(ReferenceError):
                        layer.cache  # a layer kept alone does not keep the cache alive
                finally:
                    if enabled:
                        gc.enable()
                del layer

    def test_reset_then_reuse(self):
        cache = make_cache("B2")
        drive(self, cache, REGULAR[:2])
        cache.reset()  # Cache.reset -> each layer's reset, with prefetches in flight
        allocator = cache.allocator
        allocator.check_invariants()
        self.assertEqual(allocator.table.transfers(), [])
        self.assertEqual(allocator.backend(Tier.GPU).usage().allocated_bytes, 0)
        self.assertEqual(allocator.backend(Tier.CPU).usage().allocated_bytes, 0)
        history = drive(self, cache, REGULAR, seed=1)
        check_master(self, cache, history)
        check_released(self, cache)

    def test_layer_too_big_for_a_slot(self):
        # 2 heads x 8 dims x fp32 x K,V = 128 bytes a token; a slot holds 1 KiB = 8 tokens
        cache = make_cache("B2", slot_bytes=2048, block=4)
        drive(self, cache, [([0, 1, 2], 4), ([0, 1, 2], 4)])
        with self.assertRaises(TieredCacheError):
            drive(self, cache, [([0, 1, 2], 4)])
        self.assertEqual(cache.allocator.table.transfers(), [])
        cache.release()
        cache.allocator.check_invariants()
        self.assertEqual(len(cache.allocator.table), 0)
        for tier in (Tier.CPU, Tier.GPU):
            self.assertEqual(cache.allocator.backend(tier).usage().allocated_bytes, 0)

    def test_full_cpu_tier_leaves_nothing_in_flight(self):
        for options in ({}, {"run_on_poll": True}):
            with self.subTest(**options):
                # 512-byte blocks (4 tokens); the CPU holds 128 of them
                cache = make_cache("B2", layers=2, cpu_bytes=64 * 1024, slot_bytes=256 * 1024, **options)
                with self.assertRaises(TieredCacheError):
                    drive(self, cache, [([0, 1], 300), ([0, 1], 300)])
                self.assertEqual(cache.allocator.table.transfers(), [])
                cache.release()
                cache.allocator.check_invariants()
                self.assertEqual(len(cache.allocator.table), 0)
                for tier in (Tier.CPU, Tier.GPU):
                    self.assertEqual(cache.allocator.backend(tier).usage().allocated_bytes, 0)

    def test_random_schedules(self):
        """Random call orders, token counts, block sizes, resets and copy timing."""
        import random
        rng = random.Random(2026)
        for trial in range(40):
            layers = rng.randint(1, 4)
            options = rng.choice([{}, {"run_on_poll": True}, {"asynchronous": False}])
            block = rng.choice([1, 2, 5, 8])
            with self.subTest(trial=trial, layers=layers, block=block, **options):
                level, resident = "B2", ()
                if rng.random() < 0.5:
                    level = "B3"
                    resident = tuple(i for i in range(layers) if rng.random() < 0.4)
                cache = make_cache(level, layers=layers, block=block, slot_bytes=256 * 1024,
                                   resident=resident, resident_bytes=256 * 1024 if resident else 0,
                                   **options)
                history = {}
                for _ in range(rng.randint(1, 6)):
                    if rng.random() < 0.15:
                        cache.reset()
                        history = {}
                    forwards = []
                    for _ in range(rng.randint(1, 3)):
                        if rng.random() < 0.7:
                            order = list(range(layers))
                        else:
                            order = [rng.randrange(layers) for _ in range(rng.randint(1, layers + 1))]
                        forwards.append((order, rng.choice([1, 1, 2, 3, 7, 12])))
                    history = drive(self, cache, forwards, seed=rng.randrange(1 << 30), history=history)
                    cache.allocator.check_invariants()
                check_master(self, cache, history)
                check_released(self, cache)

    def test_one_token_layer_does_not_alias_the_slot(self):
        for level in ("B0", "B1", "B2"):
            with self.subTest(level=level):
                cache = make_cache(level)
                drive(self, cache, [([0, 1, 2], 1), ([0, 1, 2], 1)])  # drive checks the pointers
                check_released(self, cache)

    def test_device_wait_is_part_of_the_wait(self):
        cache = make_cache("B2")
        drive(self, cache, REGULAR)
        stats = cache.stats()
        self.assertGreaterEqual(stats.device_wait_seconds, 0)
        self.assertLessEqual(stats.device_wait_seconds, stats.wait_seconds)
        check_released(self, cache)

    def test_b3_resident_layers_move_nothing(self):
        b1 = make_cache("B1")
        drive(self, b1, REGULAR)
        b3 = make_cache("B3", resident=(1,), record=True)
        drive(self, b3, REGULAR)
        b3.flush()
        for index in range(3):
            one, three = b1.layers[index].stats, b3.layers[index].stats
            self.assertEqual(three.demands, one.demands)
            if index == 1:
                self.assertEqual((three.loads, three.writebacks, three.wasted_prefetches), (0, 0, 0))
            else:  # streaming layers: B1's bytes, every load prefetched by the other one
                self.assertEqual((three.load_bytes, three.writeback_bytes),
                                 (one.load_bytes, one.writeback_bytes))
                self.assertEqual(three.prefetch_bytes, three.load_bytes)
        self.assertEqual({r.layer for r in b3.records}, {0, 2})
        self.assertEqual(b3.allocator.backend(Tier.CPU).usage().allocated_bytes > 0, True)
        check_released(self, b1)
        check_released(self, b3)

    def test_b3_prefetch_skips_resident_layers(self):
        cache = make_cache("B3", layers=4, resident=(1, 3))
        self.assertEqual([cache.next_layer(i) for i in range(4)], [2, 2, 0, 0])
        cache.release()
        cache = make_cache("B3", layers=3, resident=(0, 2))
        self.assertEqual([cache.next_layer(i) for i in range(3)], [1, None, 1])
        drive(self, cache, REGULAR)  # the lone streaming layer is prefetched by a resident one
        stats = cache.layers[1].stats
        self.assertEqual(stats.prefetch_bytes, stats.load_bytes)
        self.assertGreater(stats.load_bytes, 0)
        check_released(self, cache)
        cache = make_cache("B3", layers=3, resident=(0, 1, 2))
        self.assertEqual([cache.next_layer(i) for i in range(3)], [None, None, None])
        cache.release()

    def test_b3_needs_a_resident_region(self):
        cache = make_cache("B2")
        with self.assertRaises(ValueError):
            TieredCache(3, cache.allocator, level="B3", resident=(1,))
        with self.assertRaises(ValueError):
            TieredCache(3, cache.allocator, level="B2", resident=(1,))
        cache.release()

    def test_resident_region_full(self):
        cache = make_cache("B3", resident=(1,), resident_bytes=1024, block=4)  # 8 tokens of 128 B
        with self.assertRaises(TieredCacheError):
            drive(self, cache, [([0, 1, 2], 6), ([0, 1, 2], 6)])
        self.assertEqual(cache.allocator.table.transfers(), [])
        cache.release()
        cache.allocator.check_invariants()
        self.assertEqual(len(cache.allocator.table), 0)

    def test_planner_bytes_match_the_cache(self):
        """``residency.traffic`` predicts exactly what the B3 cache moves."""
        geometry = Geometry(layers=4, bytes_per_token=2 * 2 * 8 * 4, block_tokens=4)
        for prompt, chunk, new, resident in ((19, 7, 6, (1,)), (19, 19, 6, ()), (20, 5, 1, (0, 3)),
                                             (9, 4, 11, (0, 1, 2, 3)), (13, 1, 3, (2,))):
            with self.subTest(prompt=prompt, chunk=chunk, new=new, resident=resident):
                cache = make_cache("B3", layers=4, resident=resident)
                schedule = [([0, 1, 2, 3], size) for size in chunks(prompt, chunk)]
                schedule += [([0, 1, 2, 3], 1)] * (new - 1)
                drive(self, cache, schedule)
                cache.flush()
                want = traffic(geometry, prompt, new, chunk, len(resident))
                got = cache.stats()
                self.assertEqual((got.load_bytes, got.writeback_bytes), (want.h2d, want.d2h))
                check_released(self, cache)

    def test_single_layer_b2(self):
        cache = make_cache("B2", layers=1)
        history = drive(self, cache, [([0], 5), ([0], 1), ([0], 3)])
        check_master(self, cache, history)
        self.assertEqual(cache.stats().prefetches, 0)
        check_released(self, cache)


if __name__ == "__main__":
    unittest.main()
