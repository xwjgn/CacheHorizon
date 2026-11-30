"""The unified allocator over the storage layer's real CPU and SSD backends.

Mode B's path: a GPU working copy (in memory, standing in for HF's GPU
slots), a CPU master copy in the page pool kept current by incremental
write-back, and demotion to an SSD extent file and back.
"""

from pathlib import Path
import tempfile
import unittest

from proj21_core.allocator import Allocator
from proj21_core.identity import Namespace
from proj21_core.lifecycle import TransferKind, TransferState
from proj21_core.metadata import ReplicaState
from proj21_core.tiers import Tier
from proj21_storage.cpu_backend import CpuPoolBackend
from proj21_storage.memory import ManualClock, MemoryBackend
from proj21_storage.ssd_backend import SsdBackend
from proj21_storage.ssd_file import FaultPlan

NS = Namespace("m", "rev", "tok", "bfloat16", "backends", 16)
BPT = 256
CAP = 16
BLOCK = BPT * CAP  # 4 KiB


def tokens(seed, first, n):
    return bytes((seed * 7 + i) % 253 for i in range(first * BPT, (first + n) * BPT))


class RealBackends(unittest.TestCase):
    def build(self, faults=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.clock = ManualClock()
        self.gpu = MemoryBackend(4 * BLOCK, tier=Tier.GPU, clock=self.clock)
        self.cpu = CpuPoolBackend.create(16 * BLOCK, clock=self.clock, backend="bytearray",
                                         slab_bytes=4 * BLOCK, min_class=BLOCK)
        self.ssd = SsdBackend.create(Path(directory.name) / "kv.bin", 16 * BLOCK,
                                     clock=self.clock, faults=faults)
        self.addCleanup(self.ssd.close)
        self.alloc = Allocator({Tier.GPU: self.gpu, Tier.CPU: self.cpu, Tier.SSD: self.ssd},
                               clock=self.clock)
        return self.alloc

    def write(self, handle, tier, first, n, seed=1):
        self.alloc.view(handle, tier=tier, token_start=first, token_end=first + n)[:] = tokens(seed, first, n)
        self.alloc.append(handle, n, tier=tier)

    def read_back(self, handle, tier):
        """Copy the block to the GPU tier and return its bytes (works for any source)."""
        info = self.alloc.info(handle)
        if tier is not Tier.GPU:
            self.alloc.submit_migration(handle, to=Tier.GPU, source=tier, move=False)
            self.alloc.poll_completions()
            info = self.alloc.info(handle)
        [gpu] = info.current(Tier.GPU)
        data = bytes(self.gpu.view(gpu.location, 0, (info.token_end - info.token_start) * BPT))
        if tier is not Tier.GPU:
            self.alloc.evict(handle, Tier.GPU)
        return data

    def used(self):
        return [b.usage().allocated_bytes for b in (self.gpu, self.cpu, self.ssd)]

    def test_mode_b_writeback_demote_and_promote(self):
        alloc = self.build()
        handle = alloc.allocate(NS, tier=Tier.GPU, capacity_tokens=CAP, bytes_per_token=BPT)
        self.write(handle, Tier.GPU, 0, 5)
        alloc.add_replica(handle, Tier.CPU)  # the CPU master copy
        alloc.submit_writeback(handle, to=Tier.CPU)
        self.write(handle, Tier.GPU, 5, 3)  # decoding continues meanwhile
        [first] = alloc.poll_completions()
        self.assertEqual((first.kind, first.state, first.nbytes),
                         (TransferKind.EXTEND, TransferState.PUBLISHED, 5 * BPT))
        alloc.submit_writeback(handle, to=Tier.CPU)  # only the 3 new tokens
        [second] = alloc.poll_completions()
        self.assertEqual((second.token_start, second.nbytes), (5, 3 * BPT))
        expected = tokens(1, 0, 8)
        self.assertEqual(self.read_back(handle, Tier.GPU), expected)

        alloc.evict(handle, Tier.GPU)  # the layer leaves the GPU
        alloc.submit_migration(handle, to=Tier.SSD)  # demote the master copy
        self.assertEqual(alloc.poll_completions()[0].state, TransferState.PUBLISHED)
        self.assertEqual([r.tier for r in alloc.info(handle).replicas], [Tier.SSD])
        self.assertEqual(self.used(), [0, 0, BLOCK])

        alloc.submit_migration(handle, to=Tier.GPU)  # promote: the SSD reads into the GPU slot
        alloc.poll_completions()
        self.assertEqual(self.read_back(handle, Tier.GPU), expected)
        alloc.check_invariants()
        alloc.release(handle)
        self.assertEqual(self.used(), [0, 0, 0])
        alloc.check_invariants()

    def test_ssd_write_error_fails_the_copy_and_frees_the_extent(self):
        alloc = self.build(FaultPlan(eio_calls=frozenset({1})))
        handle = alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=CAP, bytes_per_token=BPT)
        self.write(handle, Tier.CPU, 0, 4)
        alloc.submit_migration(handle, to=Tier.SSD)
        [done] = alloc.poll_completions()
        self.assertEqual(done.state, TransferState.FAILED)
        self.assertIn("OSError", done.reason)
        self.assertEqual([(r.tier, r.state) for r in alloc.info(handle).replicas],
                         [(Tier.CPU, ReplicaState.READY)])
        self.assertEqual(self.used(), [0, BLOCK, 0])
        alloc.submit_migration(handle, to=Tier.SSD)  # the next write succeeds
        alloc.poll_completions()
        self.assertEqual(self.read_back(handle, Tier.SSD), tokens(1, 0, 4))
        alloc.release(handle)
        self.assertEqual(self.used(), [0, 0, 0])
        alloc.check_invariants()

    def test_queued_ssd_io_is_cancelled_without_touching_the_file(self):
        alloc = self.build()
        handle = alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=CAP, bytes_per_token=BPT)
        self.write(handle, Tier.CPU, 0, 2)
        tid = alloc.submit_migration(handle, to=Tier.SSD)
        self.assertFalse(alloc.cancel_migration(tid))  # submitted: ends at the next poll
        [done] = alloc.poll_completions()
        self.assertEqual((done.state, done.reason), (TransferState.CANCELLED, "cancelled"))
        self.assertEqual(self.ssd.store.file.stats().write_calls, 0)
        self.assertEqual(self.used(), [0, BLOCK, 0])
        alloc.release(handle)
        alloc.check_invariants()


if __name__ == "__main__":
    unittest.main()
