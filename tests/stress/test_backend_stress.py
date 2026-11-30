"""Random submit / cancel / poll / release sequences against the real TierBackends.

Checks the tiers contract: every submitted operation yields exactly one
completion, a reservation with work in flight cannot be released, and a write
that completed DONE is what a later read returns.
"""

from pathlib import Path
import random
import tempfile
import unittest

from proj21_core.tiers import IoKind, IoStatus, TierError
from proj21_storage.cpu_backend import CpuPoolBackend
from proj21_storage.memory import ManualClock
from proj21_storage.ssd_backend import SsdBackend
from proj21_storage.ssd_file import FaultPlan

from .test_allocator_stress import STEPS, pattern

KIB = 1024


class BackendContractStress(unittest.TestCase):
    def run_sequence(self, backend, rng, *, synchronous):
        """``synchronous``: every copy finishes inside ``submit_*`` (CPU pool)."""
        live = {}  # reservation -> bytes of the last DONE write at offset 0, or None
        pending = {}  # op id -> (reservation, kind, payload or buffer), until polled
        in_flight = {}  # op id -> reservation, until it finished or was cancelled
        cancelled = set()
        seen = set()

        def report(completion):
            self.assertNotIn(completion.op_id, seen, "two completions for one op")
            seen.add(completion.op_id)
            self.assertEqual(completion.status is IoStatus.CANCELLED, completion.op_id in cancelled)
            self.assertLessEqual(completion.submit_time, completion.done_time)
            in_flight.pop(completion.op_id, None)
            reservation, kind, payload = pending.pop(completion.op_id)
            self.assertEqual((completion.kind, completion.nbytes), (kind, len(payload)))
            if reservation not in live:
                return  # released after it finished, before this poll
            if completion.status is not IoStatus.DONE:
                if kind is IoKind.WRITE and completion.status is IoStatus.FAILED:
                    live[reservation] = None  # the range is undefined now
                return
            if kind is IoKind.WRITE:
                live[reservation] = payload
            elif live[reservation] is not None:
                n = min(len(live[reservation]), len(payload))
                self.assertEqual(bytes(payload[:n]), live[reservation][:n])

        for step in range(STEPS):
            action = rng.random()
            if action < 0.2 or not live:
                reservation = backend.reserve(rng.choice([1, 4 * KIB, 5000, 20 * KIB]))
                if reservation is not None:
                    live[reservation] = None
            elif action < 0.45:
                reservation = rng.choice(list(live))
                data = pattern(step + 1, rng.randint(1, reservation.nbytes))
                op = backend.submit_write(reservation, data)
                pending[op] = (reservation, IoKind.WRITE, data)
                if not synchronous:
                    in_flight[op] = reservation
            elif action < 0.6:
                reservation = rng.choice(list(live))
                buffer = bytearray(rng.randint(1, reservation.nbytes))
                op = backend.submit_read(reservation, buffer)
                pending[op] = (reservation, IoKind.READ, buffer)
                if not synchronous:
                    in_flight[op] = reservation
            elif action < 0.7 and pending:
                op = rng.choice(list(pending))
                if backend.cancel(op):
                    self.assertIn(op, in_flight, "cancelled an operation that had finished")
                    cancelled.add(op)
                    del in_flight[op]
            elif action < 0.88:
                for completion in backend.poll_completions(max_items=rng.choice([None, 1, 3])):
                    report(completion)
            else:
                reservation = rng.choice(list(live))
                if reservation in in_flight.values():
                    with self.assertRaises(TierError):
                        backend.release(reservation)
                else:
                    backend.release(reservation)
                    del live[reservation]
                    with self.assertRaises(TierError):
                        backend.release(reservation)
        while pending:
            for completion in backend.poll_completions():
                report(completion)
        self.assertEqual(in_flight, {})
        self.assertEqual(backend.poll_completions(), [])
        for reservation in live:
            backend.release(reservation)
        usage = backend.usage()
        self.assertEqual((usage.allocated_bytes, usage.free_bytes), (0, usage.capacity_bytes))

    def test_cpu_backend(self):
        backend = CpuPoolBackend.create(16 * 64 * KIB, slab_bytes=64 * KIB, min_class=4 * KIB,
                                        backend="bytearray", clock=ManualClock())
        self.run_sequence(backend, random.Random(21), synchronous=True)
        backend.pool.check_invariants()

    def test_ssd_backend_with_faults(self):
        with tempfile.TemporaryDirectory() as folder:
            faults = FaultPlan(max_io_bytes=3000, eio_rate=0.05, seed=5)
            backend = SsdBackend.create(Path(folder) / "stress.bin", 512 * KIB, alignment=4 * KIB,
                                        faults=faults, clock=ManualClock())
            try:
                self.run_sequence(backend, random.Random(22), synchronous=False)
                backend.store.check_invariants()
            finally:
                backend.close()


if __name__ == "__main__":
    unittest.main()
