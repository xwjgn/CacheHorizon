"""The real CPU and SSD TierBackends, alone and driven by core's BlockTable."""

from pathlib import Path
import tempfile
import unittest

from proj21_core.identity import Namespace
from proj21_core.lifecycle import BlockTable, TransferState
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
from proj21_storage.cpu_backend import CpuPoolBackend
from proj21_storage.memory import ManualClock
from proj21_storage.ssd_backend import SsdBackend
from proj21_storage.ssd_file import FaultPlan

KIB = 1024
SLAB = 64 * KIB


def cpu_backend(slabs=4, clock=None, **options):
    options.setdefault("backend", "bytearray")
    options.setdefault("slab_bytes", SLAB)
    options.setdefault("min_class", 4 * KIB)
    return CpuPoolBackend.create(slabs * SLAB, clock=clock or ManualClock(), **options)


BAD_SIZES = (0, -1, 1.5, True, "4")


def check_reserve_contract(test, backend):
    """``reserve``: bad sizes raise ``ValueError``; too large is ``None`` with no side effect."""
    before = backend.usage()
    for size in BAD_SIZES:
        with test.subTest(size=size), test.assertRaises(ValueError):
            backend.reserve(size)
    test.assertIsNone(backend.reserve(before.capacity_bytes + 1))
    test.assertEqual(backend.usage(), before)


class CpuBackend(unittest.TestCase):
    def test_satisfies_the_addressable_protocol(self):
        backend = cpu_backend()
        self.assertIsInstance(backend, AddressableTier)
        self.assertEqual((backend.tier, backend.owner.value), (Tier.CPU, "proj21_storage.cpu_pool"))
        self.assertFalse(backend.owner.framework_owned)
        check_reserve_contract(self, backend)

    def test_reservation_covers_the_whole_slot(self):
        backend = cpu_backend()
        reservation = backend.reserve(5000)
        self.assertEqual(reservation.nbytes, 8 * KIB)
        backend.submit_write(reservation, b"t" * 100, offset=8 * KIB - 100)  # past 5000, inside slot
        self.assertEqual(bytes(backend.view(reservation, 8 * KIB - 100)), b"t" * 100)
        with self.assertRaises(ValueError):
            backend.submit_write(reservation, b"x", offset=8 * KIB)
        self.assertEqual(backend.pool.stats().requested_bytes, 5000)  # fragmentation still visible

    def test_copies_complete_at_submit_and_report_once(self):
        clock = ManualClock(3.0)
        backend = cpu_backend(clock=clock)
        reservation = backend.reserve(4 * KIB)
        write = backend.submit_write(reservation, b"kv" * 2048)
        out = bytearray(10)
        read = backend.submit_read(reservation, out, offset=2)
        self.assertEqual(bytes(out), b"kv" * 5)  # synchronous copy
        self.assertFalse(backend.cancel(write))
        first = backend.poll_completions(max_items=1)
        rest = backend.poll_completions()
        self.assertEqual([c.op_id for c in first + rest], [write, read])
        self.assertTrue(all(c.status is IoStatus.DONE for c in first + rest))
        self.assertEqual((rest[0].kind, rest[0].nbytes, rest[0].done_time), (IoKind.READ, 10, 3.0))
        self.assertEqual(backend.poll_completions(), [])

    def test_release_rules(self):
        backend = cpu_backend()
        reservation = backend.reserve(4 * KIB)
        backend.release(reservation)
        with self.assertRaises(StaleReservationError):
            backend.release(reservation)
        reused = backend.reserve(4 * KIB)
        self.assertEqual(reused.location, reservation.location)
        for stale in (reservation, Reservation("elsewhere", 4 * KIB, 1)):
            with self.assertRaises(StaleReservationError):
                backend.release(stale)
            with self.assertRaises(StaleReservationError):
                backend.submit_write(stale, b"x")
        backend.pool.check_invariants()

    def test_usage_and_largest_free(self):
        backend = cpu_backend(slabs=2, keep_empty_slabs=1)
        self.assertEqual(backend.usage().largest_free, 2 * SLAB)
        small = backend.reserve(4 * KIB)
        usage = backend.usage()
        self.assertEqual((usage.allocated_bytes, usage.free_bytes), (4 * KIB, 2 * SLAB - 4 * KIB))
        self.assertEqual(usage.largest_free, SLAB)  # one free slab; the partial one has 4 KiB slots
        self.assertIsNotNone(backend.reserve(usage.largest_free))
        self.assertIsNone(backend.reserve(SLAB))
        self.assertEqual(backend.usage().largest_free, 4 * KIB)
        backend.release(small)  # its slab is cached empty, still reclaimable for large requests
        self.assertEqual(backend.usage().largest_free, SLAB)
        self.assertIsNotNone(backend.reserve(SLAB))

    def test_close_refuses_new_work_but_allows_cleanup(self):
        backend = cpu_backend()
        reservation = backend.reserve(4 * KIB)
        backend.submit_write(reservation, b"x")
        backend.close()
        with self.assertRaises(TierError):
            backend.reserve(1)
        with self.assertRaises(TierError):
            backend.submit_write(reservation, b"y")
        self.assertEqual(len(backend.poll_completions()), 1)
        backend.release(reservation)

    def test_readonly_destination_is_rejected(self):
        backend = cpu_backend()
        reservation = backend.reserve(4 * KIB)
        with self.assertRaises(TypeError):
            backend.submit_read(reservation, b"readonly")

    def test_zero_length_io_completes(self):
        backend = cpu_backend()
        reservation = backend.reserve(4 * KIB)
        ops = [backend.submit_write(reservation, b""),
               backend.submit_read(reservation, bytearray(0)),
               backend.submit_write(reservation, b"", offset=reservation.nbytes),
               backend.submit_read(reservation, bytearray(8), offset=reservation.nbytes, nbytes=0)]
        done = backend.poll_completions()
        self.assertEqual([(c.op_id, c.status, c.nbytes) for c in done],
                         [(op, IoStatus.DONE, 0) for op in ops])
        self.assertEqual(len(backend.view(reservation, reservation.nbytes)), 0)

    def test_capacity_must_be_whole_slabs(self):
        with self.assertRaisesRegex(ValueError, "multiple of slab_bytes"):
            CpuPoolBackend.create(SLAB + 4 * KIB, slab_bytes=SLAB, backend="bytearray")


class SsdBackendTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.clock = ManualClock()

    def backend(self, name="ssd.bin", capacity=64 * KIB, **options):
        options.setdefault("alignment", 4 * KIB)
        backend = SsdBackend.create(self.dir / name, capacity, clock=self.clock, **options)
        self.addCleanup(backend.close)
        return backend

    def test_satisfies_the_protocol_but_is_not_addressable(self):
        backend = self.backend()
        self.assertIsInstance(backend, TierBackend)
        self.assertNotIsInstance(backend, AddressableTier)
        self.assertEqual((backend.tier, backend.owner.value), (Tier.SSD, "proj21_storage.extent"))
        check_reserve_contract(self, backend)

    def test_io_runs_at_poll_in_submission_order(self):
        backend = self.backend()
        reservation = backend.reserve(5000)
        self.assertEqual(reservation.nbytes, 8 * KIB)
        write = backend.submit_write(reservation, b"a" * (8 * KIB))  # the whole extent
        out = bytearray(8)
        read = backend.submit_read(reservation, out, offset=8 * KIB - 8)
        self.assertEqual(backend.store.file.read_at(0, 4), bytes(4))  # nothing written yet
        self.clock.advance(2)
        [first] = backend.poll_completions(max_items=1)
        self.assertEqual((first.op_id, first.status, first.done_time), (write, IoStatus.DONE, 2))
        self.assertEqual(bytes(out), bytes(8))  # the read has not run yet
        [second] = backend.poll_completions()
        self.assertEqual((second.op_id, second.kind), (read, IoKind.READ))
        self.assertEqual(bytes(out), b"a" * 8)

    def test_cancel_before_poll_never_touches_the_file(self):
        backend = self.backend()
        reservation = backend.reserve(4 * KIB)
        op = backend.submit_write(reservation, b"z" * 16)
        with self.assertRaises(TierError):
            backend.release(reservation)  # in flight
        self.assertTrue(backend.cancel(op))
        self.assertFalse(backend.cancel(op))
        [cancelled] = backend.poll_completions()
        self.assertEqual((cancelled.op_id, cancelled.status), (op, IoStatus.CANCELLED))
        self.assertEqual(backend.store.file.read_at(reservation.location, 16), bytes(16))
        backend.release(reservation)

    def test_cancel_after_completion_is_refused(self):
        backend = self.backend()
        reservation = backend.reserve(4 * KIB)
        op = backend.submit_write(reservation, b"z")
        backend.poll_completions()
        self.assertFalse(backend.cancel(op))

    def test_io_errors_become_failed_completions(self):
        backend = self.backend(faults=FaultPlan(eio_calls=frozenset({1}), enospc_after_bytes=6 * KIB))
        reservation = backend.reserve(8 * KIB)
        backend.submit_write(reservation, b"x" * KIB)  # call 1: EIO
        backend.submit_write(reservation, b"y" * 8 * KIB)  # runs out of space after 6 KiB
        backend.submit_write(reservation, b"ok")
        statuses = [(c.status, c.error) for c in backend.poll_completions()]
        self.assertEqual(statuses[0][0], IoStatus.FAILED)
        self.assertIn("injected I/O error", statuses[0][1])
        self.assertEqual(statuses[1][0], IoStatus.FAILED)
        self.assertIn("no space left", statuses[1][1])
        self.assertEqual(statuses[2][0], IoStatus.FAILED)  # the disk is still full
        backend.release(reservation)

    def test_premature_end_of_file_fails_the_read(self):
        backend = self.backend(faults=FaultPlan(eof_calls=frozenset({1})))
        reservation = backend.reserve(4 * KIB)
        backend.submit_read(reservation, bytearray(16))
        [failed] = backend.poll_completions()
        self.assertEqual(failed.status, IoStatus.FAILED)
        self.assertIn("ShortIOError", failed.error)

    def test_release_rules_and_usage(self):
        backend = self.backend(capacity=16 * KIB)
        first = backend.reserve(4 * KIB)
        second = backend.reserve(4 * KIB)
        backend.release(first)
        with self.assertRaises(StaleReservationError):
            backend.release(first)
        usage = backend.usage()
        self.assertEqual((usage.allocated_bytes, usage.free_bytes, usage.largest_free),
                         (4 * KIB, 12 * KIB, 8 * KIB))
        self.assertIsNone(backend.reserve(12 * KIB))
        backend.release(second)

    def test_close_cancels_queued_work(self):
        backend = self.backend()
        reservation = backend.reserve(4 * KIB)
        op = backend.submit_write(reservation, b"never")
        backend.close()
        [cancelled] = backend.poll_completions()
        self.assertEqual((cancelled.op_id, cancelled.status), (op, IoStatus.CANCELLED))
        self.assertTrue(backend.store.file.closed)
        with self.assertRaises(TierError):
            backend.reserve(1)
        backend.release(reservation)

    def test_zero_length_io_completes(self):
        backend = self.backend()
        reservation = backend.reserve(4 * KIB)
        ops = [backend.submit_write(reservation, b""),
               backend.submit_read(reservation, bytearray(0)),
               backend.submit_read(reservation, bytearray(8), offset=reservation.nbytes, nbytes=0)]
        done = backend.poll_completions()
        self.assertEqual([(c.op_id, c.status, c.nbytes) for c in done],
                         [(op, IoStatus.DONE, 0) for op in ops])
        backend.release(reservation)

    def test_unexpected_exception_still_settles_the_operation(self):
        backend = self.backend()
        first, second = backend.reserve(4 * KIB), backend.reserve(4 * KIB)
        ok = backend.submit_write(first, b"fine")
        broken = backend.submit_write(second, b"boom")
        write_at = backend.store.file.write_at
        calls = []

        def flaky(position, data):
            calls.append(position)
            if len(calls) == 2:
                raise RuntimeError("not an I/O error")
            return write_at(position, data)

        backend.store.file.write_at = flaky
        with self.assertRaises(RuntimeError):
            backend.poll_completions()
        later = backend.poll_completions()  # nothing lost, oldest first
        self.assertEqual([(c.op_id, c.status) for c in later],
                         [(ok, IoStatus.DONE), (broken, IoStatus.FAILED)])
        self.assertEqual(later[1].error, "RuntimeError: not an I/O error")
        self.assertEqual(backend.poll_completions(), [])
        backend.release(first)
        backend.release(second)  # not stuck in flight
        self.assertEqual(backend.usage().allocated_bytes, 0)

    def test_windows_seek_path(self):
        backend = self.backend(positional=False)
        reservation = backend.reserve(4 * KIB)
        backend.submit_write(reservation, b"seek-path")
        out = bytearray(9)
        backend.submit_read(reservation, out)
        backend.poll_completions()
        self.assertEqual(bytes(out), b"seek-path")


class LifecycleOverRealBackends(unittest.TestCase):
    """A CPU -> SSD move driven by BlockTable, as allocator.py will do it."""

    def test_move_publish_and_reclaim(self):
        clock = ManualClock()
        with tempfile.TemporaryDirectory() as folder:
            cpu = cpu_backend(clock=clock)
            ssd = SsdBackend.create(Path(folder) / "ssd.bin", 64 * KIB, alignment=4 * KIB, clock=clock)
            try:
                table = BlockTable(clock=clock)
                namespace = Namespace("model", "rev", "tok", "bf16", "nhd", 16)
                block = table.create(namespace, capacity_tokens=16, bytes_per_token=256)
                cpu_space = cpu.reserve(16 * 256)
                cpu_rid = table.add_replica(block, tier=Tier.CPU, owner=cpu.owner, reservation=cpu_space)
                payload = bytes(range(256)) * 10
                cpu.submit_write(cpu_space, payload)
                cpu.poll_completions()
                table.append(block, cpu_rid, 10)

                ssd_space = ssd.reserve(16 * 256)
                tid = table.begin_copy(block, cpu_rid, tier=Tier.SSD, owner=ssd.owner,
                                       reservation=ssd_space, move=True)
                nbytes = table.transfer(tid).nbytes
                op = ssd.submit_write(ssd_space, cpu.view(cpu_space, 0, nbytes))
                table.submitted(tid, op)
                clock.advance(1)
                [completion] = ssd.poll_completions()
                result = table.complete_from(tid, completion)
                self.assertEqual(result.state, TransferState.PUBLISHED)

                reclaim = table.reclaimable()
                self.assertEqual([(item.rid, item.tier) for item in reclaim], [(cpu_rid, Tier.CPU)])
                cpu.release(reclaim[0].location)
                table.released(reclaim[0].block, reclaim[0].rid)

                [ssd_replica] = table.info(block).current()
                out = bytearray(nbytes)
                ssd.submit_read(ssd_space, out)
                ssd.poll_completions()
                self.assertEqual(bytes(out), payload)
                self.assertEqual(ssd_replica.tier, Tier.SSD)
                table.check_invariants()
                self.assertEqual(cpu.usage().allocated_bytes, 0)
            finally:
                ssd.close()


if __name__ == "__main__":
    unittest.main()
