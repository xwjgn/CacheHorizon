"""Background SSD file I/O: bounded dispatch, ordering, publication and shutdown."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from proj21_core.tiers import IoStatus, TierError
from proj21_storage.aio import AsyncSsdBackend

PAGE = 4096

class BackgroundSSD(unittest.TestCase):
    def create(self, *, workers=1, budget=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        backend = AsyncSsdBackend.create(Path(tmp.name)/'disk.bin', 8*PAGE,
                                         workers=workers, max_inflight_bytes=budget)
        self.addCleanup(backend.close)
        return backend

    def gate_writes(self, backend):
        entered, proceed = threading.Event(), threading.Event()
        calls = []
        write = backend.store.file.write_at
        def gated(offset, data):
            calls.append(offset)
            entered.set()
            if not proceed.wait(5):
                raise TimeoutError("test failed to release the file worker")
            write(offset, data)
        hook = patch.object(backend.store.file, "write_at", new=gated)
        hook.start()
        self.addCleanup(hook.stop)
        self.addCleanup(proceed.set)
        return entered, proceed, calls

    def test_poll_returns_while_io_blocked_and_queued_cancel_is_final(self):
        b = self.create()
        entered, proceed, _ = self.gate_writes(b)
        ext, other = b.reserve(PAGE), b.reserve(PAGE)
        active = b.submit_write(ext, b"active")
        self.assertTrue(entered.wait(2))
        queued = b.submit_write(other, b"cancel")
        self.assertFalse(b.cancel(active))
        self.assertTrue(b.cancel(queued))
        self.assertFalse(b.cancel(queued))
        polled, finished = [], threading.Event()
        def poll():
            polled.extend(b.poll_completions())
            finished.set()
        thread = threading.Thread(target=poll); thread.start()
        try:
            self.assertTrue(finished.wait(1), "poll waited for ongoing file I/O")
            self.assertEqual([(x.op_id, x.status) for x in polled], [(queued, IoStatus.CANCELLED)])
            self.assertEqual(b.poll_completions(), [])
            with self.assertRaises(TierError): b.release(ext)
            b.release(other)
        finally:
            proceed.set(); thread.join(5)
        b.wait(active)
        self.assertEqual([(x.op_id,x.status) for x in b.poll_completions()],[(active,IoStatus.DONE)])
        b.release(ext)

    def test_priority_budget_and_per_extent_order(self):
        b = self.create(workers=2, budget=PAGE)
        entered, proceed, calls = self.gate_writes(b)
        first, slow, high = (b.reserve(PAGE) for _ in range(3))
        a = b.submit_write(first, b"a"*PAGE)
        self.assertTrue(entered.wait(2))
        low = b.submit_write(slow, b"before"+b" "* (PAGE-6), priority=10)
        out = bytearray(6)
        after = b.submit_read(slow, out, priority=-100)  # cannot overtake its preceding write
        urgent = b.submit_write(high, b"!"*PAGE, priority=-5)
        self.assertEqual(calls,[first.location])
        proceed.set()
        for op in (a,low,after,urgent): b.wait(op)
        self.assertEqual(calls,[first.location,high.location,slow.location])
        self.assertEqual(out,b"before")
        self.assertEqual({c.op_id for c in b.poll_completions()}, {a,low,after,urgent})
        # Rejected work cannot pin the reservation.
        with self.assertRaises(ValueError): b.submit_write(slow, b"x", priority="bad")
        oversized=b.reserve(2*PAGE)
        with self.assertRaises(ValueError): b.submit_write(oversized,bytes(PAGE+1))
        b.release(oversized)

    def test_unrelated_extents_can_run_concurrently(self):
        b=self.create(workers=2,budget=2*PAGE)
        a,c=b.reserve(PAGE),b.reserve(PAGE)
        both=threading.Barrier(2)
        original=b.store.file.write_at
        def concurrent(offset,data):
            both.wait(2)
            original(offset,data)
        with patch.object(b.store.file,"write_at",new=concurrent):
            first=b.submit_write(a,bytes(PAGE)); second=b.submit_write(c,bytes(PAGE))
            b.wait(first);b.wait(second)
        self.assertEqual([c.status for c in b.poll_completions()], [IoStatus.DONE]*2)

    def test_failure_and_close_never_publish_or_reuse_early(self):
        b=self.create()
        a,c=b.reserve(PAGE),b.reserve(PAGE)
        with patch.object(b.store.file,'write_at',side_effect=OSError("injected I/O failure")):
            failed=b.submit_write(a,b"x"); b.wait(failed)
        result,=b.poll_completions()
        self.assertEqual(result.status,IoStatus.FAILED)
        self.assertIn("injected",result.error)
        entered,proceed,_=self.gate_writes(b)
        active=b.submit_write(a,b"real")
        self.assertTrue(entered.wait(2))
        queued=b.submit_read(c,bytearray(4))
        closer=threading.Thread(target=b.close)
        closer.start()
        try:
            b.wait(queued)
            self.assertTrue(closer.is_alive())
            with self.assertRaises(TierError): b.submit_write(c,b"x")
            with self.assertRaises(TierError): b.release(a)
        finally:
            proceed.set();closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertEqual({x.op_id:x.status for x in b.poll_completions()},
                         {active:IoStatus.DONE,queued:IoStatus.CANCELLED})
        self.assertEqual(b.poll_completions(0),[])
        b.release(a);b.release(c);b.close()
