import unittest

from proj21_core.identity import CoreError
from proj21_core.tiers import (
    AddressableTier, Completion, IoKind, IoStatus, Owner, Reservation, StaleReservationError, Tier,
    TierBackend, TierError, TierUsage,
)


class FakeBackend:
    """Minimal synchronous backend: enough to show the protocol is implementable."""

    tier = Tier.CPU
    owner = Owner.STORAGE_MEMORY

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffers: dict[int, bytearray] = {}
        self.busy: dict[int, int] = {}
        self.done: list[Completion] = []
        self.serial = 0
        self.ops = 0

    def reserve(self, nbytes):
        if nbytes > self.usage().free_bytes:
            return None
        self.serial += 1
        self.buffers[self.serial] = bytearray(nbytes)
        return Reservation(location=self.serial, nbytes=nbytes, serial=self.serial)

    def release(self, reservation):
        if reservation.location not in self.buffers:
            raise StaleReservationError("released twice")
        if self.busy.get(reservation.location):
            raise TierError("in flight")
        del self.buffers[reservation.location]

    def _finish(self, kind, nbytes):
        self.ops += 1
        self.done.append(Completion(self.ops, kind, IoStatus.DONE, nbytes, 0.0, 0.0))
        return self.ops

    def submit_write(self, reservation, src, offset=0):
        data = memoryview(src).cast("B")
        self.buffers[reservation.location][offset:offset + len(data)] = data
        return self._finish(IoKind.WRITE, len(data))

    def submit_read(self, reservation, dst, offset=0, nbytes=None):
        out = memoryview(dst).cast("B")
        n = len(out) if nbytes is None else nbytes
        out[:n] = self.buffers[reservation.location][offset:offset + n]
        return self._finish(IoKind.READ, n)

    def poll_completions(self, max_items=None):
        n = len(self.done) if max_items is None else max_items
        out, self.done = self.done[:n], self.done[n:]
        return out

    def cancel(self, op_id):
        return False

    def usage(self):
        used = sum(len(b) for b in self.buffers.values())
        return TierUsage(self.capacity, used, self.capacity - used)

    def close(self):
        pass

    def view(self, reservation, offset=0, nbytes=None):
        buffer = memoryview(self.buffers[reservation.location])
        return buffer[offset:] if nbytes is None else buffer[offset:offset + nbytes]


class Ownership(unittest.TestCase):
    def test_enum_hashes_agree_with_equality(self):
        import pickle
        self.assertEqual({0: "gpu"}[Tier.GPU], "gpu")  # a tier equals its int and hashes like it
        self.assertEqual({Tier.CPU: 1}[Tier(1)], 1)
        owner = pickle.loads(pickle.dumps(Owner.HF_LAYER_SLOTS))
        self.assertEqual({Owner.HF_LAYER_SLOTS: 1}[owner], 1)

    def test_only_vllm_resources_are_framework_owned(self):
        self.assertEqual({o for o in Owner if o.framework_owned},
                         {Owner.VLLM_BLOCK_POOL, Owner.VLLM_CPU_MANAGER})

    def test_owners_match_the_ownership_table(self):
        self.assertEqual(Owner.VLLM_BLOCK_POOL.tiers, {Tier.GPU})
        self.assertEqual(Owner.VLLM_CPU_MANAGER.tiers, {Tier.CPU})
        self.assertEqual(Owner.HF_LAYER_SLOTS.tiers, {Tier.GPU})
        self.assertEqual(Owner.STORAGE_CPU_POOL.tiers, {Tier.CPU})
        self.assertEqual(Owner.STORAGE_EXTENT.tiers, {Tier.SSD})
        self.assertEqual(Owner.STORAGE_MEMORY.tiers, set(Tier))

    def test_tiers_are_ordered_fastest_first(self):
        self.assertEqual(sorted(Tier), [Tier.GPU, Tier.CPU, Tier.SSD])


class BackendProtocol(unittest.TestCase):
    def test_fake_backend_satisfies_the_protocols(self):
        backend = FakeBackend(64)
        self.assertIsInstance(backend, TierBackend)
        self.assertIsInstance(backend, AddressableTier)
        self.assertNotIsInstance(object(), TierBackend)

    def test_round_trip_and_contract(self):
        backend = FakeBackend(64)
        self.assertIsNone(backend.reserve(65))
        self.assertEqual(backend.usage().allocated_bytes, 0)
        res = backend.reserve(8)
        write = backend.submit_write(res, b"abcdefgh")
        out = bytearray(8)
        read = backend.submit_read(res, out)
        completions = backend.poll_completions()
        self.assertEqual([c.op_id for c in completions], [write, read])
        self.assertTrue(all(c.ok for c in completions))
        self.assertEqual(bytes(out), b"abcdefgh")
        self.assertEqual(bytes(backend.view(res, 2, 3)), b"cde")
        backend.release(res)
        with self.assertRaises(TierError):
            backend.release(res)

    def test_records_and_errors(self):
        with self.assertRaises(ValueError):
            Reservation(location=0, nbytes=-1, serial=0)
        usage = TierUsage(capacity_bytes=10, allocated_bytes=4, free_bytes=6)
        self.assertIsNone(usage.largest_free)
        failed = Completion(1, IoKind.READ, IoStatus.FAILED, 3, 0.0, 1.0, "short read")
        self.assertFalse(failed.ok)
        self.assertTrue(issubclass(StaleReservationError, TierError))
        self.assertTrue(issubclass(TierError, CoreError))


if __name__ == "__main__":
    unittest.main()
