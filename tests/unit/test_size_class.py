import unittest

from proj21_storage.errors import InvalidFreeError, StaleAllocationError
from proj21_storage.size_class import LARGE, PageHandle, SizeClassAllocator

KIB = 1024
SLAB = 64 * KIB


def make(slabs=4, **kwargs):
    kwargs.setdefault("slab_bytes", SLAB)
    kwargs.setdefault("min_class", 4 * KIB)
    return SizeClassAllocator(slabs * kwargs["slab_bytes"], **kwargs)


class ClassSelection(unittest.TestCase):
    def test_default_classes_are_powers_of_two_up_to_the_slab(self):
        allocator = make()
        self.assertEqual(allocator.class_sizes, (4 * KIB, 8 * KIB, 16 * KIB, 32 * KIB, 64 * KIB))
        self.assertEqual(allocator.class_for(1), 0)
        self.assertEqual(allocator.class_for(4 * KIB + 1), 1)
        self.assertEqual(allocator.class_for(SLAB), 4)
        self.assertEqual(allocator.class_for(SLAB + 1), LARGE)

    def test_exact_kv_page_classes_waste_nothing(self):
        page = 3 * 16 * KIB  # e.g. a 48 KiB page: not a power of two
        allocator = make(slab_bytes=page * 4, class_sizes=[page])
        handles = [allocator.allocate(page) for _ in range(8)]
        self.assertTrue(all(h.capacity == page for h in handles))
        self.assertEqual(allocator.stats().internal_fragmentation, 0.0)
        allocator.check_invariants()

    def test_invalid_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            SizeClassAllocator(SLAB * 3 + 1, slab_bytes=SLAB)
        with self.assertRaises(ValueError):
            make(class_sizes=[8 * KIB, 4 * KIB])
        with self.assertRaises(ValueError):
            make(class_sizes=[100])
        with self.assertRaises(ValueError):
            make(class_sizes=[2 * SLAB])


class SlotAllocation(unittest.TestCase):
    def test_slots_pack_into_one_slab_and_are_reused(self):
        allocator = make()
        first = [allocator.allocate(4 * KIB) for _ in range(16)]
        self.assertEqual({h.offset // SLAB for h in first}, {0})
        self.assertEqual(sorted(h.offset for h in first), [i * 4 * KIB for i in range(16)])
        allocator.free(first[5])
        again = allocator.allocate(100)
        self.assertEqual(again.offset, first[5].offset)
        self.assertNotEqual(again.serial, first[5].serial)
        allocator.check_invariants()

    def test_partial_slabs_are_preferred_lowest_address_first(self):
        allocator = make(keep_empty_slabs=0)
        handles = [allocator.allocate(32 * KIB) for _ in range(6)]  # 3 slabs
        allocator.free(handles[1])  # slab 0 partial
        allocator.free(handles[5])  # slab 2 partial
        self.assertEqual(allocator.allocate(32 * KIB).offset // SLAB, 0)
        self.assertEqual(allocator.allocate(32 * KIB).offset // SLAB, 2)

    def test_exhaustion_returns_none_without_side_effects(self):
        allocator = make(slabs=1)
        handles = [allocator.allocate(32 * KIB) for _ in range(2)]
        before = allocator.stats()
        self.assertIsNone(allocator.allocate(4 * KIB))
        after = allocator.stats()
        self.assertEqual(after.failed_allocations, before.failed_allocations + 1)
        self.assertEqual(after.allocated_bytes, before.allocated_bytes)
        for handle in handles:
            allocator.free(handle)
        allocator.check_invariants()

    def test_double_free_and_stale_handles_are_rejected(self):
        allocator = make()
        handle = allocator.allocate(4 * KIB)
        allocator.free(handle)
        with self.assertRaises(InvalidFreeError):
            allocator.free(handle)
        reused = allocator.allocate(4 * KIB)
        self.assertEqual(reused.offset, handle.offset)
        with self.assertRaises(InvalidFreeError):
            allocator.free(handle)  # stale: same slot, older serial
        for forged in (
            PageHandle(reused.offset + 1, reused.capacity, reused.requested, 0, reused.serial),
            PageHandle(reused.offset, 8 * KIB, reused.requested, 1, reused.serial),
            PageHandle(reused.offset, reused.capacity, reused.requested, 9, reused.serial),
            "handle",
        ):
            with self.assertRaises(InvalidFreeError):
                allocator.free(forged)
        self.assertTrue(allocator.is_live(reused))
        allocator.check_invariants()


class Rebalancing(unittest.TestCase):
    def test_empty_slabs_return_to_the_shared_pool(self):
        allocator = make(slabs=2, keep_empty_slabs=0)
        small = [allocator.allocate(4 * KIB) for _ in range(32)]  # both slabs
        self.assertIsNone(allocator.allocate(32 * KIB))
        for handle in small:
            allocator.free(handle)
        self.assertEqual(allocator.stats().free_slabs, 2)
        self.assertIsNotNone(allocator.allocate(32 * KIB))
        allocator.check_invariants()

    def test_cached_empty_slabs_are_reclaimed_for_another_class(self):
        allocator = make(slabs=2, keep_empty_slabs=4)
        small = [allocator.allocate(4 * KIB) for _ in range(32)]
        for handle in small:
            allocator.free(handle)
        stats = allocator.stats()
        self.assertEqual(stats.classes[0].empty_slabs, 2)
        self.assertEqual(stats.stranded_bytes, 2 * SLAB)
        big = [allocator.allocate(64 * KIB) for _ in range(2)]
        self.assertTrue(all(big))
        self.assertEqual(allocator.stats().reclaimed_slabs, 2)
        allocator.check_invariants()

    def test_hysteresis_keeps_one_empty_slab_per_class(self):
        allocator = make(slabs=4, keep_empty_slabs=1)
        handles = [allocator.allocate(32 * KIB) for _ in range(6)]  # 3 slabs
        for handle in handles:
            allocator.free(handle)
        stats = allocator.stats()
        self.assertEqual((stats.classes[3].slabs, stats.classes[3].empty_slabs), (1, 1))
        self.assertEqual(stats.free_slabs, 3)
        self.assertEqual(allocator.reclaim(), SLAB)
        self.assertEqual(allocator.stats().free_slabs, 4)
        allocator.check_invariants()

    def test_largest_free_counts_cached_empty_slabs_that_merge_with_free_runs(self):
        allocator = make(slabs=4, keep_empty_slabs=1)
        pair = [allocator.allocate(32 * KIB) for _ in range(2)]  # fills slab 0
        small = allocator.allocate(4 * KIB)  # slab 1, partial
        for handle in pair:
            allocator.free(handle)  # slab 0 is cached empty, slab 1 still in use
        self.assertEqual(allocator.largest_free(), 2 * SLAB)  # slabs 2-3
        allocator.free(small)  # slab 1 cached too: slabs 0-3 become one run
        self.assertEqual(allocator.largest_free(), 4 * SLAB)
        self.assertIsNotNone(allocator.allocate(4 * SLAB))
        self.assertEqual(allocator.largest_free(), 0)
        allocator.check_invariants()

    def test_compaction_candidates_and_handles(self):
        allocator = make(slabs=4)
        handles = [allocator.allocate(16 * KIB) for _ in range(8)]  # 2 slabs of 4
        for handle in handles[4:7]:
            allocator.free(handle)
        candidates = allocator.compaction_candidates(max_occupancy=0.25)
        self.assertEqual(candidates, [(SLAB, 2, 1, 4)])
        self.assertEqual(allocator.handles_in_slab(SLAB), [handles[7]])
        self.assertEqual(allocator.handles_in_slab(3 * SLAB), [])


class Draining(unittest.TestCase):
    def setUp(self):
        self.allocator = make(slabs=4, keep_empty_slabs=1)
        self.handles = [self.allocator.allocate(16 * KIB) for _ in range(8)]  # slabs 0 and 1, full
        for handle in self.handles[:3]:
            self.allocator.free(handle)  # slab 0 keeps one live slot

    def test_without_drain_relocation_returns_to_the_sparse_slab(self):
        # The bug drain fixes: the lowest-addressed partial slab wins again.
        moved = self.allocator.allocate(16 * KIB)
        self.assertEqual(moved.offset // SLAB, 0)

    def test_drained_slab_gets_no_new_slots_and_frees_itself(self):
        allocator = self.allocator
        self.assertEqual(allocator.compaction_candidates(0.25), [(0, 2, 1, 4)])
        self.assertEqual(allocator.drain(0), [self.handles[3]])
        self.assertEqual(allocator.draining(), [0])
        self.assertEqual(allocator.compaction_candidates(0.25), [])
        self.assertEqual(allocator.stats().classes[2].draining_slabs, 1)
        allocator.check_invariants()
        moved = allocator.allocate(16 * KIB)  # relocation target
        self.assertNotEqual(moved.offset // SLAB, 0)
        free_slabs = allocator.stats().free_slabs
        allocator.free(self.handles[3])  # last live slot of the drained slab
        # Back to the shared pool, not to the class's empty-slab cache.
        self.assertEqual(allocator.stats().free_slabs, free_slabs + 1)
        self.assertEqual(allocator.draining(), [])
        self.assertEqual(allocator.stats().classes[2].empty_slabs, 0)
        allocator.check_invariants()

    def test_drain_is_idempotent_and_undrain_restores_service(self):
        allocator = self.allocator
        allocator.drain(0)
        self.assertEqual(allocator.drain(0), [self.handles[3]])
        allocator.undrain(0)
        allocator.undrain(0)  # no-op
        self.assertEqual(allocator.draining(), [])
        self.assertEqual(allocator.allocate(16 * KIB).offset // SLAB, 0)
        allocator.check_invariants()

    def test_full_slab_can_drain(self):
        allocator = self.allocator
        self.assertEqual(len(allocator.drain(SLAB)), 4)
        for handle in self.handles[4:7]:
            allocator.free(handle)
        allocator.check_invariants()  # never rejoins the partial list
        self.assertEqual(allocator.compaction_candidates(1.0), [(0, 2, 1, 4)])
        allocator.undrain(SLAB)
        self.assertEqual(allocator.compaction_candidates(0.25), [(0, 2, 1, 4), (SLAB, 2, 1, 4)])
        allocator.check_invariants()

    def test_drain_needs_a_slab_with_live_slots(self):
        allocator = self.allocator
        with self.assertRaises(ValueError):
            allocator.drain(3 * SLAB)  # free in the slab pool
        large = allocator.allocate(2 * SLAB)
        with self.assertRaises(ValueError):
            allocator.drain(large.offset)  # a large allocation, not a class slab
        for handle in self.handles[3:]:
            allocator.free(handle)
        cached = allocator.stats().classes[2].empty_slabs
        self.assertEqual(cached, 1)
        with self.assertRaises(ValueError):
            allocator.drain(0)  # cached empty slab: nothing to relocate
        allocator.check_invariants()


class LargeAllocation(unittest.TestCase):
    def test_large_requests_take_contiguous_slabs(self):
        allocator = make(slabs=4)
        handle = allocator.allocate(SLAB + 1)
        self.assertEqual(handle.size_class, LARGE)
        self.assertEqual((handle.capacity, handle.offset % SLAB), (2 * SLAB, 0))
        stats = allocator.stats()
        self.assertEqual((stats.large_allocations, stats.large_bytes), (1, 2 * SLAB))
        allocator.free(handle)
        with self.assertRaises(InvalidFreeError):
            allocator.free(handle)
        allocator.check_invariants()

    def test_large_and_small_share_the_slab_pool(self):
        allocator = make(slabs=4, keep_empty_slabs=0)
        big = allocator.allocate(3 * SLAB)
        small = allocator.allocate(4 * KIB)
        self.assertIsNotNone(small)
        self.assertIsNone(allocator.allocate(4 * KIB + SLAB))
        allocator.free(big)
        self.assertIsNotNone(allocator.allocate(3 * SLAB))
        allocator.check_invariants()

    def test_resize_large_in_place(self):
        allocator = make(slabs=4)
        handle = allocator.allocate(SLAB + 1)
        grown = allocator.resize(handle, 3 * SLAB)
        self.assertEqual((grown.offset, grown.capacity), (handle.offset, 3 * SLAB))
        self.assertFalse(allocator.is_live(handle))
        shrunk = allocator.resize(grown, SLAB + 5)
        self.assertEqual(shrunk.capacity, 2 * SLAB)
        allocator.check_invariants()


class SlotResize(unittest.TestCase):
    def test_resize_within_the_slot(self):
        allocator = make()
        handle = allocator.allocate(5 * KIB)
        grown = allocator.resize(handle, 8 * KIB)
        self.assertEqual((grown.offset, grown.requested), (handle.offset, 8 * KIB))
        self.assertIsNone(allocator.resize(grown, 8 * KIB + 1))
        with self.assertRaises(InvalidFreeError):
            allocator.free(handle)
        with self.assertRaises(StaleAllocationError):
            allocator.resize(handle, 6 * KIB)
        self.assertEqual(allocator.stats().requested_bytes, 8 * KIB)
        allocator.check_invariants()

    def test_handle_from_before_a_resize_stays_stale_after_resizing_back(self):
        allocator = make()
        for size in (5 * KIB, SLAB + 1):  # a slot and a large allocation
            with self.subTest(size=size):
                original = allocator.allocate(size)
                current = allocator.resize(allocator.resize(original, size + 100), size)
                self.assertEqual((current.offset, current.capacity, current.requested),
                                 (original.offset, original.capacity, original.requested))
                self.assertFalse(allocator.is_live(original))
                with self.assertRaises(InvalidFreeError):
                    allocator.free(original)
                allocator.free(current)
        allocator.check_invariants()


if __name__ == "__main__":
    unittest.main()
