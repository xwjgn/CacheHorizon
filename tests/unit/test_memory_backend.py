"""The in-memory TierBackend. Skipped until proj21_core.tiers exists."""

import importlib.util
import unittest

HAS_TIERS = importlib.util.find_spec("proj21_core.tiers") is not None

if HAS_TIERS:
    from proj21_core.tiers import (
        AddressableTier,
        IoKind,
        IoStatus,
        Reservation,
        StaleReservationError,
        Tier,
        TierBackend,
        TierError,
    )
    from proj21_storage.memory import POISON, ManualClock, MemoryBackend, linear_latency

KIB = 1024


@unittest.skipUnless(HAS_TIERS, "proj21_core.tiers is not available yet")
class MemoryBackendTests(unittest.TestCase):
    def backend(self, capacity=64 * KIB, **kwargs):
        self.clock = ManualClock()
        kwargs.setdefault("clock", self.clock)
        return MemoryBackend(capacity, **kwargs)

    def test_satisfies_the_core_protocols(self):
        backend = self.backend(tier=Tier.SSD)
        self.assertIsInstance(backend, TierBackend)
        self.assertIsInstance(backend, AddressableTier)
        self.assertEqual(backend.tier, Tier.SSD)
        self.assertFalse(backend.owner.framework_owned)

    def test_reserve_until_full_then_none(self):
        backend = self.backend(capacity=4 * KIB, alignment=1 * KIB)
        first = backend.reserve(3000)
        self.assertEqual((first.nbytes, backend.usage().allocated_bytes), (3 * KIB, 3 * KIB))
        self.assertIsNone(backend.reserve(2 * KIB))
        self.assertEqual(backend.usage().free_bytes, 1 * KIB)
        backend.release(first)
        self.assertEqual(backend.usage().free_bytes, 4 * KIB)

    def test_write_then_read_after_latency(self):
        latency = linear_latency(0.001, 1e6)
        backend = self.backend(latency=latency)
        reservation = backend.reserve(1000)
        write = backend.submit_write(reservation, b"x" * 1000)
        self.assertEqual(backend.poll_completions(), [])
        self.assertEqual(bytes(backend.view(reservation, 0, 4)), bytes(4))  # not yet written
        self.clock.advance(0.002)
        [done] = backend.poll_completions()
        self.assertEqual((done.op_id, done.kind, done.status), (write, IoKind.WRITE, IoStatus.DONE))
        self.assertAlmostEqual(done.done_time - done.submit_time, 0.002)
        out = bytearray(1000)
        backend.submit_read(reservation, out)
        self.clock.advance(1)
        [read] = backend.poll_completions()
        self.assertEqual((read.status, bytes(out)), (IoStatus.DONE, b"x" * 1000))
        backend.check_invariants()

    def test_completions_arrive_in_due_order_and_respect_max_items(self):
        backend = self.backend(latency=lambda kind, n: n / 1000)
        reservation = backend.reserve(4 * KIB)
        slow = backend.submit_write(reservation, b"a" * 300)
        fast = backend.submit_write(reservation, b"b" * 100, offset=1000)
        self.clock.advance(1)
        self.assertEqual([c.op_id for c in backend.poll_completions(max_items=1)], [fast])
        self.assertEqual([c.op_id for c in backend.poll_completions()], [slow])

    def test_source_is_read_at_completion_like_real_dma(self):
        backend = self.backend(latency=lambda kind, n: 1.0)
        reservation = backend.reserve(16)
        source = bytearray(b"before" + bytes(10))
        backend.submit_write(reservation, source)
        source[:6] = b"after!"  # caller broke the contract
        self.clock.advance(1)
        backend.poll_completions()
        self.assertEqual(bytes(backend.view(reservation, 0, 6)), b"after!")

    def test_failed_transfers_poison_the_destination(self):
        backend = self.backend(fail=lambda kind, op, n: op == 2)
        reservation = backend.reserve(8)
        backend.submit_write(reservation, b"good-kv!")
        backend.poll_completions()
        backend.submit_write(reservation, b"new-data")
        [failed] = backend.poll_completions()
        self.assertEqual((failed.status, failed.nbytes), (IoStatus.FAILED, 8))
        self.assertIsNotNone(failed.error)
        self.assertEqual(bytes(backend.view(reservation, 0, 8)), bytes([POISON]) * 8)
        out = bytearray(8)
        reader = self.backend(fail=lambda kind, op, n: kind is IoKind.READ)
        held = reader.reserve(8)
        reader.submit_read(held, out)
        self.assertEqual(reader.poll_completions()[0].status, IoStatus.FAILED)
        self.assertEqual(bytes(out), bytes([POISON]) * 8)

    def test_cancel_before_due_never_touches_memory(self):
        backend = self.backend(latency=lambda kind, n: 1.0)
        reservation = backend.reserve(8)
        op = backend.submit_write(reservation, b"ignored!")
        self.assertTrue(backend.cancel(op))
        self.assertFalse(backend.cancel(op))
        [cancelled] = backend.poll_completions()
        self.assertEqual((cancelled.op_id, cancelled.status), (op, IoStatus.CANCELLED))
        self.clock.advance(2)
        self.assertEqual(backend.poll_completions(), [])
        self.assertEqual(bytes(backend.view(reservation)), bytes(reservation.nbytes))
        backend.release(reservation)
        backend.check_invariants()

    def test_cancel_refused_after_due_or_by_policy(self):
        backend = self.backend(latency=lambda kind, n: 1.0, can_cancel=lambda kind, op: op != 2)
        reservation = backend.reserve(16)
        late = backend.submit_write(reservation, b"a" * 8)
        stubborn = backend.submit_write(reservation, b"b" * 8, offset=8)
        self.assertFalse(backend.cancel(stubborn))
        self.clock.advance(1)
        self.assertFalse(backend.cancel(late))
        statuses = {c.op_id: c.status for c in backend.poll_completions()}
        self.assertEqual(statuses, {late: IoStatus.DONE, stubborn: IoStatus.DONE})
        self.assertEqual(backend.stats().cancel_refused, 2)

    def test_release_rules(self):
        backend = self.backend(latency=lambda kind, n: 1.0)
        reservation = backend.reserve(8)
        backend.submit_write(reservation, b"in-fligh")
        with self.assertRaises(TierError):
            backend.release(reservation)
        self.clock.advance(1)
        backend.poll_completions()
        backend.release(reservation)
        with self.assertRaises(StaleReservationError):
            backend.release(reservation)
        reused = backend.reserve(8)
        self.assertEqual(reused.location, reservation.location)
        with self.assertRaises(StaleReservationError):
            backend.release(reservation)  # stale: same location, older serial
        with self.assertRaises(StaleReservationError):
            backend.submit_write(reservation, b"x")
        with self.assertRaises(StaleReservationError):
            backend.release(Reservation(location="elsewhere", nbytes=8, serial=1))
        backend.check_invariants()

    def test_out_of_range_io_is_rejected(self):
        backend = self.backend(alignment=64)
        reservation = backend.reserve(64)
        with self.assertRaises(ValueError):
            backend.submit_write(reservation, b"x" * 65)
        with self.assertRaises(ValueError):
            backend.submit_read(reservation, bytearray(8), offset=60)
        with self.assertRaises(TypeError):
            backend.submit_read(reservation, b"readonly")
        self.assertEqual(backend.stats().submitted, 0)

    def test_close_finishes_in_flight_work_and_refuses_new_work(self):
        backend = self.backend(latency=lambda kind, n: 5.0)
        reservation = backend.reserve(8)
        op = backend.submit_write(reservation, b"finished")
        backend.close()
        [done] = backend.poll_completions()
        self.assertEqual((done.op_id, done.status, done.done_time), (op, IoStatus.DONE, 5.0))
        with self.assertRaises(TierError):
            backend.reserve(8)
        with self.assertRaises(TierError):
            backend.submit_write(reservation, b"x")
        backend.release(reservation)


if __name__ == "__main__":
    unittest.main()
