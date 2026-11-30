import array
import ctypes
import importlib.util
import threading
import time
import unittest

from proj21_storage.cpu_pool import (
    CpuPagePool,
    HostArena,
    StagingPool,
    memoryview_at,
    resolve_backend,
)
from proj21_storage.errors import InvalidFreeError, StaleAllocationError

KIB = 1024
SLAB = 64 * KIB
HAS_TORCH = importlib.util.find_spec("torch") is not None


def pool(slabs=4, **kwargs):
    kwargs.setdefault("backend", "bytearray")
    return CpuPagePool(slabs * SLAB, slab_bytes=SLAB, min_class=4 * KIB, **kwargs)


class Backends(unittest.TestCase):
    def test_bytearray_needs_nothing(self):
        self.assertEqual(resolve_backend("bytearray"), "bytearray")
        arena = HostArena(4 * KIB, "bytearray")
        self.assertFalse(arena.pinned)
        with self.assertRaises(RuntimeError):
            arena.tensor_view(0, 16)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_backend("cuda")

    @unittest.skipIf(HAS_TORCH, "torch is installed")
    def test_auto_falls_back_without_torch(self):
        self.assertEqual(resolve_backend("auto"), "bytearray")
        with self.assertRaises(ImportError):
            resolve_backend("torch")

    def test_memoryview_at_reads_and_writes_foreign_memory(self):
        owner = ctypes.create_string_buffer(32)
        view = memoryview_at(ctypes.addressof(owner), 32, owner)
        view[4:8] = b"abcd"
        self.assertEqual(owner.raw[4:8], b"abcd")
        self.assertEqual(view.format, "B")
        del owner  # the view keeps it alive
        self.assertEqual(bytes(view[4:8]), b"abcd")


class PageData(unittest.TestCase):
    def test_write_read_and_zero_copy_view(self):
        cpu = pool()
        handle = cpu.allocate(5000)
        self.assertEqual(cpu.write(handle, b"kv-bytes", start=10), 8)
        self.assertEqual(cpu.read(handle, 10, 8), b"kv-bytes")
        view = cpu.view(handle)
        self.assertEqual(len(view), 5000)
        view[0:2] = b"hi"
        self.assertEqual(cpu.read(handle, 0, 2), b"hi")

    def test_typed_buffers_are_written_as_bytes(self):
        cpu = pool()
        values = array.array("f", [1.0, 2.0, 3.0])
        handle = cpu.allocate(values.itemsize * len(values))
        cpu.write(handle, values)
        self.assertEqual(cpu.read(handle), values.tobytes())

    def test_access_is_bounded_by_the_payload_not_the_slot(self):
        cpu = pool()
        handle = cpu.allocate(5000)  # 8 KiB slot
        self.assertEqual(handle.capacity, 8 * KIB)
        with self.assertRaises(ValueError):
            cpu.write(handle, b"x", start=5000)
        with self.assertRaises(ValueError):
            cpu.read(handle, 4999, 2)
        with self.assertRaises(ValueError):
            cpu.view(handle, -1)

    def test_freed_handles_cannot_be_used(self):
        cpu = pool()
        handle = cpu.allocate(4 * KIB)
        cpu.free(handle)
        with self.assertRaises(StaleAllocationError):
            cpu.read(handle)
        with self.assertRaises(StaleAllocationError):
            cpu.write(handle, b"x")
        with self.assertRaises(InvalidFreeError):
            cpu.free(handle)

    def test_pages_do_not_overlap(self):
        cpu = pool()
        handles = [cpu.allocate(4 * KIB) for _ in range(20)]
        for index, handle in enumerate(handles):
            cpu.write(handle, bytes([index]) * handle.requested)
        for index, handle in enumerate(handles):
            self.assertEqual(cpu.read(handle), bytes([index]) * handle.requested)
        cpu.check_invariants()


class PageGrowth(unittest.TestCase):
    def test_resize_in_place_keeps_the_data(self):
        cpu = pool()
        handle = cpu.allocate(5000)
        cpu.write(handle, b"a" * 5000)
        grown = cpu.resize(handle, 8 * KIB)
        self.assertEqual(grown.offset, handle.offset)
        self.assertEqual(cpu.read(grown, 0, 5000), b"a" * 5000)

    def test_reallocate_moves_and_copies_the_payload(self):
        cpu = pool()
        handle = cpu.allocate(4 * KIB)
        cpu.write(handle, bytes(range(256)) * 16)
        moved = cpu.reallocate(handle, 20 * KIB)
        self.assertNotEqual(moved.offset, handle.offset)
        self.assertEqual(cpu.read(moved, 0, 4 * KIB), bytes(range(256)) * 16)
        self.assertFalse(cpu.allocator.is_live(handle))
        cpu.check_invariants()

    def test_reallocate_without_space_leaves_the_handle(self):
        cpu = pool(slabs=1)
        handle = cpu.allocate(4 * KIB)
        cpu.write(handle, b"z" * 4 * KIB)
        self.assertIsNone(cpu.reallocate(handle, 2 * SLAB))
        self.assertEqual(cpu.read(handle), b"z" * 4 * KIB)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TorchBackend(unittest.TestCase):
    def test_tensor_and_memoryview_share_memory(self):
        cpu = pool(backend="torch")
        handle = cpu.allocate(4 * KIB)
        cpu.write(handle, b"\x07" * 16)
        tensor = cpu.tensor(handle, 0, 16)
        self.assertEqual(int(tensor.sum()), 7 * 16)
        tensor.fill_(3)
        self.assertEqual(cpu.read(handle, 0, 16), b"\x03" * 16)

    def test_auto_picks_a_torch_backend(self):
        self.assertIn(resolve_backend("auto"), ("torch", "pinned"))


class Staging(unittest.TestCase):
    def test_buffers_are_bounded_and_distinct(self):
        staging = StagingPool(4 * KIB, 2, backend="bytearray")
        first = staging.acquire(timeout=0)
        second = staging.acquire(timeout=0)
        self.assertNotEqual(first.offset, second.offset)
        self.assertIsNone(staging.acquire(timeout=0))
        staging.view(first)[0:3] = b"abc"
        self.assertEqual(bytes(staging.view(first)[0:3]), b"abc")
        staging.release(first)
        self.assertIsNotNone(staging.acquire(timeout=0))
        stats = staging.stats()
        self.assertEqual((stats.in_use, stats.high_water, stats.timeouts), (2, 2, 1))

    def test_double_release_and_stale_lease_are_rejected(self):
        staging = StagingPool(4 * KIB, 1, backend="bytearray")
        lease = staging.acquire()
        staging.release(lease)
        with self.assertRaises(InvalidFreeError):
            staging.release(lease)
        again = staging.acquire()
        self.assertEqual(again.index, lease.index)
        with self.assertRaises(InvalidFreeError):
            staging.release(lease)
        with self.assertRaises(StaleAllocationError):
            staging.view(lease)

    def test_prefetch_cannot_take_the_demand_reserve(self):
        staging = StagingPool(4 * KIB, 3, reserved_for_demand=1, backend="bytearray")
        self.assertIsNotNone(staging.acquire(demand=False, timeout=0))
        self.assertIsNotNone(staging.acquire(demand=False, timeout=0))
        self.assertIsNone(staging.acquire(demand=False, timeout=0))
        self.assertIsNotNone(staging.acquire(demand=True, timeout=0))

    def test_waiting_demand_is_served_before_waiting_prefetch(self):
        staging = StagingPool(4 * KIB, 1, backend="bytearray")
        held = staging.acquire()
        order = []

        def take(demand):
            lease = staging.acquire(demand=demand, timeout=5)
            order.append("demand" if demand else "prefetch")
            staging.release(lease)

        prefetch = threading.Thread(target=take, args=(False,))
        prefetch.start()
        time.sleep(0.05)
        demand = threading.Thread(target=take, args=(True,))
        demand.start()
        time.sleep(0.05)
        staging.release(held)
        prefetch.join(5)
        demand.join(5)
        self.assertEqual(order, ["demand", "prefetch"])

    def test_lease_context_manager_releases_on_error(self):
        staging = StagingPool(4 * KIB, 1, backend="bytearray")
        with self.assertRaises(KeyError):
            with staging.lease():
                raise KeyError("boom")
        self.assertEqual(staging.stats().in_use, 0)
        held = staging.acquire()
        with self.assertRaises(TimeoutError):
            with staging.lease(timeout=0):
                pass
        staging.release(held)


if __name__ == "__main__":
    unittest.main()
