import unittest

from proj21_storage.errors import InvalidFreeError, InvariantError, StaleAllocationError
from proj21_storage.extent import Extent, ExtentAllocator

KIB = 1024


class ExtentAllocation(unittest.TestCase):
    def test_sizes_round_up_to_the_alignment(self):
        allocator = ExtentAllocator(64 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(5000)
        self.assertEqual((extent.offset, extent.length, extent.requested), (0, 8 * KIB, 5000))
        stats = allocator.stats()
        self.assertEqual(stats.allocated_bytes, 8 * KIB)
        self.assertEqual(stats.requested_bytes, 5000)
        self.assertAlmostEqual(stats.internal_fragmentation, 1 - 5000 / (8 * KIB))
        allocator.check_invariants()

    def test_full_device_returns_none_without_side_effects(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        self.assertIsNotNone(allocator.allocate(12 * KIB))
        before = allocator.free_runs()
        self.assertIsNone(allocator.allocate(8 * KIB))
        self.assertEqual(allocator.free_runs(), before)
        self.assertEqual(allocator.stats().failed_allocations, 1)
        self.assertIsNotNone(allocator.allocate(4 * KIB))
        self.assertIsNone(allocator.allocate(1))
        allocator.check_invariants()

    def test_invalid_sizes_are_rejected(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                allocator.allocate(bad)
        with self.assertRaises(ValueError):
            ExtentAllocator(10 * KIB, alignment=4 * KIB)
        with self.assertRaises(ValueError):
            ExtentAllocator(16 * KIB, fit="worst")

    def test_free_merges_with_both_neighbours(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        a, b, c, d = (allocator.allocate(4 * KIB) for _ in range(4))
        allocator.free(a)
        allocator.free(c)
        self.assertEqual(allocator.free_runs(), [(0, 4 * KIB), (8 * KIB, 4 * KIB)])
        allocator.free(b)  # bridges the two free runs
        self.assertEqual(allocator.free_runs(), [(0, 12 * KIB)])
        allocator.free(d)
        self.assertEqual(allocator.free_runs(), [(0, 16 * KIB)])
        self.assertEqual(allocator.stats().merges, 3)
        allocator.check_invariants()

    def test_best_fit_keeps_the_large_run(self):
        allocator = ExtentAllocator(32 * KIB, alignment=4 * KIB, fit="best")
        hold = [allocator.allocate(4 * KIB) for _ in range(8)]
        for index in (0, 1, 2, 4):  # free runs: [0,12K) and [16K,20K)
            allocator.free(hold[index])
        small = allocator.allocate(4 * KIB)
        self.assertEqual(small.offset, 16 * KIB)
        self.assertEqual(allocator.allocate(12 * KIB).offset, 0)

    def test_first_fit_takes_the_lowest_address(self):
        allocator = ExtentAllocator(32 * KIB, alignment=4 * KIB, fit="first")
        hold = [allocator.allocate(4 * KIB) for _ in range(8)]
        for index in (0, 1, 2, 4):
            allocator.free(hold[index])
        self.assertEqual(allocator.allocate(4 * KIB).offset, 0)

    def test_external_fragmentation_is_reported(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        hold = [allocator.allocate(4 * KIB) for _ in range(4)]
        allocator.free(hold[0])
        allocator.free(hold[2])
        stats = allocator.stats()
        summary = (stats.free_bytes, stats.largest_free, stats.free_runs)
        self.assertEqual(summary, (8 * KIB, 4 * KIB, 2))
        self.assertAlmostEqual(stats.external_fragmentation, 0.5)
        self.assertIsNone(allocator.allocate(8 * KIB))

    def test_base_offset_shifts_the_managed_range(self):
        allocator = ExtentAllocator(8 * KIB, alignment=4 * KIB, base=4 * KIB)
        self.assertEqual(allocator.allocate(4 * KIB).offset, 4 * KIB)
        self.assertEqual(allocator.allocate(4 * KIB).offset, 8 * KIB)
        self.assertIsNone(allocator.allocate(1))
        allocator.check_invariants()


class ExtentRelease(unittest.TestCase):
    def test_double_free_is_rejected_and_changes_nothing(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(4 * KIB)
        allocator.free(extent)
        before = allocator.free_runs()
        with self.assertRaises(InvalidFreeError):
            allocator.free(extent)
        self.assertEqual(allocator.free_runs(), before)
        self.assertEqual(allocator.stats().frees, 1)
        allocator.check_invariants()

    def test_stale_handle_after_reuse_cannot_free_the_new_owner(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        old = allocator.allocate(4 * KIB)
        allocator.free(old)
        new = allocator.allocate(4 * KIB)
        self.assertEqual((new.offset, new.length), (old.offset, old.length))
        with self.assertRaises(InvalidFreeError):
            allocator.free(old)
        self.assertTrue(allocator.is_live(new))
        allocator.free(new)

    def test_foreign_and_forged_extents_are_rejected(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(4 * KIB)
        other = ExtentAllocator(16 * KIB, alignment=4 * KIB).allocate(8 * KIB)
        for bad in (other, Extent(extent.offset, 8 * KIB, 4 * KIB, extent.serial), "extent"):
            with self.assertRaises(InvalidFreeError):
                allocator.free(bad)
        allocator.check_invariants()


class ExtentResize(unittest.TestCase):
    def test_grow_in_place_into_the_following_free_run(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(4 * KIB)
        grown = allocator.resize(extent, 10 * KIB)
        self.assertEqual((grown.offset, grown.length, grown.requested), (0, 12 * KIB, 10 * KIB))
        self.assertNotEqual(grown.serial, extent.serial)
        self.assertFalse(allocator.is_live(extent))
        with self.assertRaises(InvalidFreeError):
            allocator.free(extent)
        allocator.check_invariants()
        allocator.free(grown)
        self.assertEqual(allocator.free_runs(), [(0, 16 * KIB)])

    def test_grow_fails_when_the_neighbour_is_taken(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(4 * KIB)
        allocator.allocate(4 * KIB)
        self.assertIsNone(allocator.resize(extent, 8 * KIB))
        self.assertTrue(allocator.is_live(extent))
        self.assertEqual(allocator.stats().failed_resizes, 1)

    def test_shrink_returns_the_tail(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(12 * KIB)
        shrunk = allocator.resize(extent, 3000)
        self.assertEqual((shrunk.length, shrunk.requested), (4 * KIB, 3000))
        self.assertEqual(allocator.free_runs(), [(4 * KIB, 12 * KIB)])
        allocator.check_invariants()

    def test_handle_from_before_a_resize_stays_stale_after_resizing_back(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        original = allocator.allocate(4 * KIB)
        current = allocator.resize(allocator.resize(original, 8 * KIB), 4 * KIB)
        self.assertEqual((current.offset, current.length, current.requested),
                         (original.offset, original.length, original.requested))
        self.assertFalse(allocator.is_live(original))
        with self.assertRaises(InvalidFreeError):
            allocator.free(original)
        with self.assertRaises(StaleAllocationError):
            allocator.resize(original, 4 * KIB)
        allocator.free(current)
        allocator.check_invariants()

    def test_resize_of_a_dead_extent_raises(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        extent = allocator.allocate(4 * KIB)
        allocator.free(extent)
        with self.assertRaises(StaleAllocationError):
            allocator.resize(extent, 8 * KIB)


class ScatteredAllocation(unittest.TestCase):
    def test_prefers_one_piece(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        pieces = allocator.allocate_scattered(8 * KIB, max_pieces=4)
        self.assertEqual(len(pieces), 1)

    def test_splits_across_free_runs_largest_first(self):
        allocator = ExtentAllocator(32 * KIB, alignment=4 * KIB)
        hold = [allocator.allocate(4 * KIB) for _ in range(8)]
        for index in (0, 2, 3, 5):  # free runs of 4K, 8K, 4K
            allocator.free(hold[index])
        pieces = allocator.allocate_scattered(14 * KIB, max_pieces=3)
        self.assertEqual([p.length for p in pieces], [8 * KIB, 4 * KIB, 4 * KIB])
        self.assertEqual([p.requested for p in pieces], [8 * KIB, 4 * KIB, 2 * KIB])
        self.assertEqual(sum(p.requested for p in pieces), 14 * KIB)
        self.assertEqual(allocator.stats().free_bytes, 0)
        allocator.check_invariants()

    def test_all_or_nothing(self):
        allocator = ExtentAllocator(32 * KIB, alignment=4 * KIB)
        hold = [allocator.allocate(4 * KIB) for _ in range(8)]
        for index in (0, 2, 4):
            allocator.free(hold[index])
        before = allocator.free_runs()
        self.assertIsNone(allocator.allocate_scattered(12 * KIB, max_pieces=2))
        self.assertEqual(allocator.free_runs(), before)
        self.assertEqual(len(allocator.allocate_scattered(12 * KIB, max_pieces=3)), 3)


class ExtentInvariants(unittest.TestCase):
    def test_corruption_is_detected(self):
        allocator = ExtentAllocator(16 * KIB, alignment=4 * KIB)
        allocator.allocate(4 * KIB)
        allocator._free[0] = 4 * KIB  # forge a free run over a live extent
        allocator._starts.insert(0, 0)
        allocator._by_size.insert(0, (4 * KIB, 0))
        with self.assertRaises(InvariantError):
            allocator.check_invariants()


if __name__ == "__main__":
    unittest.main()
