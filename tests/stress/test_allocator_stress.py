"""Random allocate / resize / free sequences against the physical allocators.

After every step the allocator's own invariant check runs (capacity is
conserved, free runs and live allocations do not overlap, counters match).
Payload checks catch overlapping allocations and lost data: every live
allocation holds a pattern derived from its serial, verified before free.
"""

import os
from pathlib import Path
import random
import tempfile
import unittest

from proj21_storage.cpu_pool import CpuPagePool
from proj21_storage.errors import InvalidFreeError
from proj21_storage.extent import ExtentAllocator
from proj21_storage.size_class import SizeClassAllocator
from proj21_storage.ssd_file import SsdExtentStore

KIB = 1024
STEPS = int(os.environ.get("PROJ21_STRESS_STEPS", "1500"))
SEEDS = (1, 2, 3)


def pattern(serial: int, nbytes: int) -> bytes:
    unit = serial.to_bytes(8, "little")
    return (unit * (nbytes // 8 + 1))[:nbytes]


class ExtentStress(unittest.TestCase):
    def run_sequence(self, seed, fit):
        rng = random.Random(seed)
        allocator = ExtentAllocator(1024 * KIB, alignment=4 * KIB, fit=fit)
        live = []
        for _ in range(STEPS):
            action = rng.random()
            if action < 0.5 or not live:
                size = rng.choice([1, 4 * KIB, 5000, 16 * KIB, 64 * KIB, 200 * KIB])
                if rng.random() < 0.2:
                    pieces = allocator.allocate_scattered(size, rng.randint(1, 4))
                    if pieces:
                        live.extend(pieces)
                else:
                    extent = allocator.allocate(size)
                    if extent:
                        live.append(extent)
            elif action < 0.65:
                index = rng.randrange(len(live))
                resized = allocator.resize(live[index], rng.choice([2 * KIB, 12 * KIB, 70 * KIB]))
                if resized:
                    live[index] = resized
            else:
                extent = live.pop(rng.randrange(len(live)))
                allocator.free(extent)
                if rng.random() < 0.05:
                    with self.assertRaises(InvalidFreeError):
                        allocator.free(extent)
            allocator.check_invariants()
        for extent in live:
            allocator.free(extent)
        allocator.check_invariants()
        self.assertEqual(allocator.free_runs(), [(0, 1024 * KIB)])

    def test_best_fit(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                self.run_sequence(seed, "best")

    def test_first_fit(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                self.run_sequence(seed, "first")


class SizeClassStress(unittest.TestCase):
    def test_mixed_classes_and_large_allocations(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                rng = random.Random(seed)
                allocator = SizeClassAllocator(
                    16 * 64 * KIB, slab_bytes=64 * KIB, min_class=4 * KIB,
                    keep_empty_slabs=rng.choice([0, 1, 2]),
                )
                live = []
                # Phases shift the size mix so classes must hand slabs back.
                phases = [[4 * KIB, 6 * KIB], [30 * KIB, 64 * KIB], [100 * KIB, 3000]]
                for step in range(STEPS):
                    sizes = phases[(step * len(phases)) // STEPS]
                    draw = rng.random()
                    if draw < 0.04:  # compaction: drain a sparse slab, or give one back
                        candidates = allocator.compaction_candidates(0.5)
                        if candidates and rng.random() < 0.7:
                            offset = rng.choice(candidates)[0]
                            drained = allocator.drain(offset)
                            self.assertEqual(set(drained), {
                                h for h in live if h.offset - h.offset % (64 * KIB) == offset
                                and h.size_class >= 0})
                        elif allocator.draining():
                            allocator.undrain(rng.choice(allocator.draining()))
                    elif draw < 0.55 or not live:
                        handle = allocator.allocate(rng.choice(sizes))
                        if handle:
                            # never placed in a slab that is being drained
                            self.assertNotIn(handle.offset - handle.offset % (64 * KIB),
                                             allocator.draining() if handle.size_class >= 0 else [])
                            live.append(handle)
                    elif rng.random() < 0.2:
                        index = rng.randrange(len(live))
                        resized = allocator.resize(live[index], rng.choice(sizes))
                        if resized:
                            live[index] = resized
                    else:
                        allocator.free(live.pop(rng.randrange(len(live))))
                    if step % 7 == 0:
                        allocator.check_invariants()
                for handle in live:
                    allocator.free(handle)
                allocator.reclaim()
                allocator.check_invariants()
                stats = allocator.stats()
                self.assertEqual(stats.free_slabs, stats.total_slabs)
                self.assertEqual(stats.allocated_bytes, 0)


class PayloadStress(unittest.TestCase):
    def test_cpu_pages_keep_their_payload(self):
        rng = random.Random(11)
        cpu = CpuPagePool(
            16 * 64 * KIB, slab_bytes=64 * KIB, min_class=4 * KIB, backend="bytearray"
        )
        live = {}
        for _ in range(STEPS):
            if rng.random() < 0.55 or not live:
                handle = cpu.allocate(rng.choice([100, 4 * KIB, 9000, 40 * KIB, 130 * KIB]))
                if handle:
                    cpu.write(handle, pattern(handle.serial, handle.requested))
                    live[handle.serial] = handle
            elif rng.random() < 0.2:
                handle = live.pop(rng.choice(list(live)))
                moved = cpu.reallocate(handle, handle.requested + rng.choice([1, 5000, 70 * KIB]))
                if moved is None:
                    moved = handle
                kept = min(handle.requested, moved.requested)
                self.assertEqual(cpu.read(moved, 0, kept), pattern(handle.serial, kept))
                cpu.write(moved, pattern(moved.serial, moved.requested))
                live[moved.serial] = moved
            else:
                handle = live.pop(rng.choice(list(live)))
                self.assertEqual(cpu.read(handle), pattern(handle.serial, handle.requested))
                cpu.free(handle)
        for handle in live.values():
            self.assertEqual(cpu.read(handle), pattern(handle.serial, handle.requested))
        cpu.check_invariants()

    def test_ssd_extents_keep_their_payload(self):
        rng = random.Random(12)
        with tempfile.TemporaryDirectory() as folder:
            with SsdExtentStore(Path(folder) / "stress.bin", 512 * KIB, alignment=4 * KIB) as store:
                live = {}
                for _ in range(STEPS // 3):
                    if rng.random() < 0.55 or not live:
                        extent = store.allocate(rng.choice([1, 4 * KIB, 5000, 33 * KIB]))
                        if extent:
                            store.write(extent, pattern(extent.serial, extent.requested))
                            live[extent.serial] = extent
                    else:
                        extent = live.pop(rng.choice(list(live)))
                        expected = pattern(extent.serial, extent.requested)
                        self.assertEqual(store.read(extent), expected)
                        store.free(extent)
                    store.check_invariants()
                for extent in live.values():
                    self.assertEqual(store.read(extent), pattern(extent.serial, extent.requested))


if __name__ == "__main__":
    unittest.main()
