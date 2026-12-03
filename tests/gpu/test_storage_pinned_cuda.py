"""The ``"pinned"`` host arena on a real CUDA device (skipped without one):
``cudaHostRegister`` locks exactly the arena's pages, asynchronous copies
from and to it are correct, and collecting an arena unregisters it, so that
arenas can be created and dropped many times in one process.

Run with ``python -m unittest tests.gpu.test_storage_pinned_cuda -v``.
"""

import gc
import importlib.util
import mmap
import unittest

HAS_CUDA = False
if importlib.util.find_spec("torch") is not None:
    import torch

    HAS_CUDA = torch.cuda.is_available()

if HAS_CUDA:
    from proj21_storage.cpu_pool import HostArena

MIB = 1 << 20
PAGE = mmap.PAGESIZE


def host_allocated():
    """Bytes held by PyTorch's caching host allocator, if this torch reports them."""
    stats = getattr(torch.cuda, "host_memory_stats", None)
    return None if stats is None else stats().get("allocated_bytes.current", 0)


@unittest.skipUnless(HAS_CUDA, "needs a CUDA device")
class PinnedArenaCuda(unittest.TestCase):
    def test_locks_exactly_its_pages(self):
        before = host_allocated()
        arena = HostArena(3 * MIB + 1, "pinned")
        self.assertEqual(arena.pin_method, "register")
        self.assertTrue(arena.pinned)
        self.assertEqual(arena.locked_bytes, -(-(3 * MIB + 1) // PAGE) * PAGE)  # not 4 MiB
        if before is not None:
            self.assertEqual(host_allocated(), before)  # the caching host allocator is not involved

    def test_views_use_the_registered_storage_base(self):
        arena = HostArena(3 * MIB + 1, "pinned")
        self.assertEqual(arena.pin_method, "register")
        self.assertEqual(arena.tensor.untyped_storage().data_ptr(), arena.tensor.data_ptr())
        view = arena.tensor_view(1, 16)
        view.fill_(17)
        self.assertTrue(view.is_pinned())
        del arena
        gc.collect()
        self.assertFalse(view.is_pinned())
        self.assertEqual(view.tolist(), [17] * 16)

    def test_asynchronous_round_trip(self):
        source = HostArena(64 * MIB + 5, "pinned")
        target = HostArena(64 * MIB + 5, "pinned")
        pattern = torch.randint(0, 256, (source.nbytes,), dtype=torch.uint8)
        source.tensor.copy_(pattern)
        device = torch.empty(source.nbytes, dtype=torch.uint8, device="cuda")
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            device.copy_(source.tensor, non_blocking=True)
            device.add_(1)
            target.tensor.copy_(device, non_blocking=True)
        side.synchronize()
        self.assertTrue(torch.equal(target.tensor, pattern + 1))

    def test_collecting_unregisters(self):
        for _ in range(6):
            arena = HostArena(32 * MIB, "pinned")
            self.assertEqual(arena.pin_method, "register")  # a stale registration would make this fall back
            arena.tensor.fill_(1)
            del arena
            gc.collect()
        self.assertEqual(float(torch.ones(4, device="cuda").sum()), 4.0)  # no stale CUDA error left behind


if __name__ == "__main__":
    unittest.main()
