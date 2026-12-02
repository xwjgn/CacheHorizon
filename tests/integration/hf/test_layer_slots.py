"""``LayerSlotBackend``: the TierBackend contract and copies through the allocator."""

import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch

    from proj21_core.allocator import Allocator
    from proj21_core.identity import Namespace
    from proj21_core.lifecycle import TransferState
    from proj21_core.tiers import (
        AddressableTier, IoStatus, Owner, StaleReservationError, Tier, TierBackend, TierError,
    )
    from proj21_hf.layer_slots import LayerSlotBackend
    from proj21_storage.cpu_backend import CpuPoolBackend


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class LayerSlotContract(unittest.TestCase):
    def test_protocol_and_ownership(self):
        slots = LayerSlotBackend(4096, device="cpu")
        self.assertIsInstance(slots, TierBackend)
        self.assertNotIsInstance(slots, AddressableTier)  # the allocator hands it host views
        self.assertEqual((slots.tier, slots.owner), (Tier.GPU, Owner.HF_LAYER_SLOTS))

    def test_reserve_copy_and_release(self):
        slots = LayerSlotBackend(1024, device="cpu", alignment=256)
        self.assertIsNone(slots.reserve(2048))
        res = slots.reserve(300)
        self.assertEqual(res.nbytes, 512)
        self.assertEqual(slots.usage().allocated_bytes, 512)
        write = slots.submit_write(res, bytes(range(100)), offset=10)
        self.assertEqual(bytes(slots.tensor(res, 10, 100).tolist()), bytes(range(100)))
        out = bytearray(100)
        read = slots.submit_read(res, out, offset=10)
        self.assertEqual(bytes(out), bytes(range(100)))
        empty = slots.submit_write(res, b"", offset=512)
        done = slots.poll_completions()
        self.assertEqual([c.op_id for c in done], [write, read, empty])
        self.assertTrue(all(c.status is IoStatus.DONE for c in done))
        self.assertEqual([c.nbytes for c in done], [100, 100, 0])
        self.assertFalse(slots.cancel(write))
        self.assertEqual((slots.bytes_h2d, slots.bytes_d2h), (100, 100))
        with self.assertRaises(ValueError):
            slots.submit_write(res, bytes(10), offset=510)
        with self.assertRaises(TypeError):
            slots.submit_read(res, b"read-only")
        slots.release(res)
        with self.assertRaises(StaleReservationError):
            slots.release(res)
        self.assertEqual(slots.usage().allocated_bytes, 0)
        slots.close()
        with self.assertRaises(TierError):
            slots.reserve(1)

    def test_copies_through_the_allocator(self):
        cpu = CpuPoolBackend.create(64 * 1024, slab_bytes=16 * 1024, min_class=256, backend="torch")
        slots = LayerSlotBackend(4096, device="cpu")
        alloc = Allocator({Tier.CPU: cpu, Tier.GPU: slots})
        ns = Namespace("m", "r", "t", "float32", "token-major", 8, layer=0)
        handle = alloc.allocate(ns, tier=Tier.CPU, capacity_tokens=8, bytes_per_token=32)
        data = torch.arange(5 * 8, dtype=torch.float32)
        alloc.view(handle, tier=Tier.CPU, token_start=0, token_end=5)[:] = memoryview(data.numpy()).cast("B")
        alloc.append(handle, 5, tier=Tier.CPU)
        tid = alloc.submit_migration(handle, to=Tier.GPU, move=False)
        self.assertEqual(alloc.placement(tid).tier, Tier.GPU)  # the slot performs the H2D copy
        [done] = alloc.poll_completions()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        [gpu] = alloc.info(handle).current(Tier.GPU)
        self.assertTrue(torch.equal(slots.tensor(gpu.location, 0, 160).view(torch.float32), data))
        alloc.evict(handle, Tier.CPU)
        alloc.submit_migration(handle, to=Tier.CPU)  # D2H back, the slot is freed
        alloc.poll_completions()
        self.assertEqual(slots.usage().allocated_bytes, 0)
        raw = alloc.view(handle, tier=Tier.CPU, token_start=0, token_end=5)
        self.assertTrue(torch.equal(torch.frombuffer(raw, dtype=torch.float32), data))
        alloc.release(handle)
        alloc.check_invariants()
        self.assertEqual(cpu.usage().allocated_bytes, 0)

    def test_slots_split_the_buffer(self):
        slots = LayerSlotBackend(4096, device="cpu", slots=2, alignment=256)
        self.assertEqual((slots.slot_count, slots.slot_bytes), (2, 2048))
        first = slots.reserve(2048)  # slot 0 by default
        self.assertIsNone(slots.reserve(256))
        with slots.using(1):
            second = slots.reserve(1024)
            self.assertEqual(slots.active, 1)
        self.assertEqual(slots.active, 0)
        self.assertEqual((slots.slot_of(first), slots.slot_of(second)), (0, 1))
        self.assertEqual(second.location, 2048)
        usage = slots.usage()  # largest_free is what reserve can give: the active slot's
        self.assertEqual((usage.allocated_bytes, usage.free_bytes, usage.largest_free), (3072, 1024, 0))
        with slots.using(1):
            self.assertEqual(slots.usage().largest_free, 1024)
        slots.submit_write(second, bytes(range(10)), offset=5)
        self.assertEqual(bytes(slots.tensor(second, 5, 10).tolist()), bytes(range(10)))
        with self.assertRaises(ValueError):
            with slots.using(2):
                pass
        slots.release(first)
        slots.release(second)
        self.assertEqual(slots.usage().allocated_bytes, 0)

    def test_emulated_async_copies_run_only_when_waited(self):
        """On CPU the asynchronous mode defers each copy until it is waited for."""
        slots = LayerSlotBackend(4096, device="cpu", asynchronous=True, alignment=256)
        res = slots.reserve(256)
        source = bytearray(b"a" * 16)
        first = slots.submit_write(res, source, offset=0)
        source[:] = b"b" * 16  # a DMA reads the host memory when it runs, not at submit
        second = slots.submit_write(res, b"c" * 16, offset=16)
        out = bytearray(32)
        read = slots.submit_read(res, out, offset=0)
        self.assertEqual(slots.poll_completions(), [])
        self.assertEqual(slots.pending(), 3)
        self.assertEqual(bytes(slots.tensor(res, 0, 16).tolist()), bytes(16))  # not run yet
        slots.wait(second)  # runs both writes, in order
        self.assertEqual(bytes(slots.tensor(res, 0, 32).tolist()), b"b" * 16 + b"c" * 16)
        self.assertEqual(out, bytearray(32))  # the read has not run
        done = slots.poll_completions()
        self.assertEqual([c.op_id for c in done], [first, second])
        self.assertTrue(all(c.submit_time <= c.done_time for c in done))
        slots.synchronize()
        self.assertEqual(bytes(out), b"b" * 16 + b"c" * 16)
        self.assertEqual([c.op_id for c in slots.poll_completions()], [read])
        slots.wait(read)  # already finished: nothing to do
        self.assertEqual(slots.pending(), 0)

    def test_release_refuses_while_a_copy_is_in_flight(self):
        """TierBackend contract: releasing a busy reservation raises instead of
        letting the old copy write into the next owner's bytes."""
        slots = LayerSlotBackend(4096, device="cpu", asynchronous=True, alignment=256)
        res = slots.reserve(256)
        write = slots.submit_write(res, b"old!" * 4)
        out = bytearray(8)
        read = slots.submit_read(res, out)
        with self.assertRaises(TierError):
            slots.release(res)
        self.assertEqual(slots.usage().allocated_bytes, 256)  # still reserved
        slots.wait(write)
        with self.assertRaises(TierError):  # the read is still pending
            slots.release(res)
        slots.wait(read)
        slots.release(res)
        again = slots.reserve(256)
        self.assertEqual(again.location, res.location)
        slots.submit_write(again, b"new!" * 4)
        slots.synchronize()
        self.assertEqual(bytes(slots.tensor(again, 0, 16).tolist()), b"new!" * 4)
        self.assertEqual(len(slots.poll_completions()), 3)
        slots.release(again)

    def test_emulated_async_run_on_poll(self):
        slots = LayerSlotBackend(4096, device="cpu", asynchronous=True, run_on_poll=True)
        res = slots.reserve(256)
        op = slots.submit_write(res, b"x" * 8)
        self.assertEqual(slots.pending(), 1)
        [done] = slots.poll_completions()
        self.assertEqual((done.op_id, done.status), (op, IoStatus.DONE))
        self.assertEqual(bytes(slots.tensor(res, 0, 8).tolist()), b"x" * 8)

    @unittest.skipUnless(HAS_TORCH and torch.cuda.is_available(), "needs CUDA")
    def test_cuda_async_copies_and_reuse_fence(self):
        slots = LayerSlotBackend(1 << 20, device="cuda", slots=2, asynchronous=True)
        res = slots.reserve(4096)
        data = torch.arange(1024, dtype=torch.float32).pin_memory()
        op = slots.submit_write(res, memoryview(data.numpy()).cast("B"))
        slots.wait(op)
        [done] = slots.poll_completions()
        self.assertLessEqual(done.submit_time, done.done_time)
        self.assertTrue(torch.equal(slots.tensor(res).view(torch.float32).cpu(), data))
        # Compute writes the slot, then the bytes are released and reused by an
        # H2D: the H2D must wait for the compute work, the D2H for the write.
        stream = torch.cuda.current_stream()
        torch.cuda._sleep(50_000_000)  # keep the compute stream busy
        slots.tensor(res).view(torch.float32).add_(1)
        out = torch.empty(1024, dtype=torch.float32).pin_memory()
        read = slots.submit_read(res, memoryview(out.numpy()).cast("B"))
        slots.wait(read)
        self.assertTrue(torch.equal(out, data + 1))
        torch.cuda._sleep(50_000_000)
        before = slots.tensor(res).view(torch.float32).clone()  # a reader queued behind the sleep
        slots.release(res)
        again = slots.reserve(4096)
        self.assertEqual(again.location, res.location)
        op = slots.submit_write(again, memoryview(torch.zeros(1024).pin_memory().numpy()).cast("B"))
        slots.wait(op)
        stream.synchronize()
        self.assertTrue(torch.equal(before.cpu(), data + 1))  # the H2D did not overtake the reader
        slots.release(again)
        slots.poll_completions()


if __name__ == "__main__":
    unittest.main()
