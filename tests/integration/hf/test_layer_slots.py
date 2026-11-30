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


if __name__ == "__main__":
    unittest.main()
