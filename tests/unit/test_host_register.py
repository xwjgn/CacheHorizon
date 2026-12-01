"""The ``"pinned"`` host arena page-locks exactly its own pages with
``cudaHostRegister`` and unlocks them when the arena is collected.

These tests replace the CUDA runtime with a fake, so they run on any
machine with torch; tests/gpu/test_storage_pinned_cuda.py checks the real
driver.
"""

import gc
import importlib.util
import mmap
import unittest
from unittest import mock

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    from proj21_storage import cpu_pool
    from proj21_storage.cpu_pool import CpuPagePool, HostArena

PAGE = mmap.PAGESIZE


class FakeRuntime:
    """Stands in for ``torch.cuda.cudart()``: records the calls."""

    def __init__(self, status=0):
        self.status = status
        self.registered = {}  # address -> length
        self.calls = []

    def cudaHostRegister(self, address, length, flags):
        self.calls.append(("register", address, length, flags))
        if self.status == 0:
            self.registered[address] = length
        return self.status

    def cudaHostUnregister(self, address):
        self.calls.append(("unregister", address))
        return 0 if self.registered.pop(address, None) is not None else 1


@unittest.skipUnless(HAS_TORCH, "needs torch")
class HostRegister(unittest.TestCase):
    def patched(self, runtime):
        return mock.patch.multiple(cpu_pool, _cudart=lambda: runtime, _clear_cuda_error=mock.DEFAULT)

    def test_registers_exactly_the_arena_pages(self):
        runtime = FakeRuntime()
        for nbytes in (1, PAGE, 3 * 2**20 + 1, 5 * PAGE - 7):
            with self.subTest(nbytes=nbytes), self.patched(runtime):
                arena = HostArena(nbytes, "pinned")
                (kind, address, length, flags), = runtime.calls[-1:]
                self.assertEqual((kind, flags), ("register", 0))
                self.assertEqual(address % PAGE, 0)
                self.assertEqual(length, -(-nbytes // PAGE) * PAGE)  # whole pages, not a power of two
                self.assertEqual(arena.tensor.data_ptr(), address)
                self.assertEqual(arena.tensor.numel(), nbytes)
                self.assertEqual((arena.pin_method, arena.locked_bytes), ("register", length))
                arena.memory[nbytes - 1] = 9  # the last byte is inside the registered range
                self.assertEqual(int(arena.tensor[nbytes - 1]), 9)
                del arena
                gc.collect()
                self.assertEqual(runtime.calls[-1], ("unregister", address))
        self.assertEqual(runtime.registered, {})

    def test_views_keep_the_memory_but_not_the_registration(self):
        runtime = FakeRuntime()
        with self.patched(runtime):
            cpu = CpuPagePool(4 * 2**16, slab_bytes=2**16, min_class=4096, backend="pinned")
            handle = cpu.allocate(4096)
            cpu.write(handle, b"\x05" * 64)
            view = cpu.tensor(handle, 0, 64)
            del cpu
            gc.collect()
            self.assertEqual(runtime.registered, {})  # unlocked with its arena
            self.assertEqual(int(view.sum()), 5 * 64)  # the memory itself lives on with the view

    def test_refused_registration_falls_back_to_pin_memory(self):
        runtime = FakeRuntime(status=1)
        with self.patched(runtime) as patches, mock.patch("torch.empty", wraps=__import__("torch").empty) as empty:
            try:
                arena = HostArena(3 * PAGE, "pinned")
            except RuntimeError:  # no CUDA here: pin_memory itself fails, as before this change
                arena = None
            patches["_clear_cuda_error"].assert_called_once()  # the failed call's error is consumed
            self.assertTrue(empty.call_args.kwargs.get("pin_memory"))
            if arena is not None:
                self.assertEqual((arena.pin_method, arena.locked_bytes), ("caching", 4 * PAGE))
        self.assertEqual(runtime.registered, {})

    def test_other_backends_lock_nothing(self):
        runtime = FakeRuntime()
        with self.patched(runtime):
            for backend in ("torch", "bytearray"):
                arena = HostArena(PAGE, backend)
                self.assertEqual((arena.pin_method, arena.locked_bytes), (None, 0))
        self.assertEqual(runtime.calls, [])


if __name__ == "__main__":
    unittest.main()
