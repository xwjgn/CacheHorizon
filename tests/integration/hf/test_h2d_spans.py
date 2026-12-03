"""Physical H2D spans preserve separate completions and core migration ownership."""
import importlib.util
import unittest
from unittest.mock import patch

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from proj21_core.identity import Namespace
    from proj21_core.tiers import IoStatus, Tier, TierError
    from proj21_hf.cache import build_allocator
    from proj21_hf.layer_slots import LayerSlotBackend


@unittest.skipUnless(HAS_TORCH, "needs torch")
class H2DSpans(unittest.TestCase):
    def test_group_offsets_partial_fallback_and_separate_completions(self):
        backend = LayerSlotBackend(2048, device="cpu", asynchronous=True, coalesce_h2d=True)
        data = bytearray(((i // 256) * 39 + i * 7 + 13) % 256 for i in range(7 * 256))
        source = memoryview(data)
        dest = [backend.reserve(256) for _ in range(5)]
        with backend.using(0):
            a = backend.submit_write(dest[0], source[:256])
            b = backend.submit_write(dest[1], source[256:512])
            c = backend.submit_write(dest[2], source[1024:1280])   # host gap
            d = backend.submit_write(dest[3], source[1280:1317])   # partial tail
            e = backend.submit_write(dest[4], source[1317:1573])
        self.assertEqual(backend.pending(), 5)
        self.assertEqual(backend.counters()["copies_h2d"], 4)
        self.assertFalse(backend.cancel(a))
        with self.assertRaises(TierError):
            backend.release(dest[1])
        backend.wait(b)
        done = backend.poll_completions()
        self.assertEqual([x.op_id for x in done], [a, b])
        self.assertEqual([x.nbytes for x in done], [256, 256])
        self.assertTrue(all(x.status is IoStatus.DONE for x in done))
        backend.synchronize()
        self.assertEqual([x.op_id for x in backend.poll_completions()], [c,d,e])
        self.assertEqual(backend.tensor(dest[1]).tolist(), list(source[256:512]))
        self.assertEqual(backend.tensor(dest[3], nbytes=37).tolist(), list(source[1280:1317]))
        for item in dest:
            backend.release(item)

    def test_bounded_contiguous_runs_launch_before_scope_end(self):
        backend = LayerSlotBackend(256 * 9, device="cpu", asynchronous=True, coalesce_h2d=True)
        source = memoryview(bytearray(9 * 256))
        with backend.using(0):
            targets = [backend.reserve(256) for _ in range(9)]
            ids = []
            for index, target in enumerate(targets):
                ids.append(backend.submit_write(target, source[index*256:(index+1)*256]))
                self.assertEqual(backend.copies_h2d, index // 4)
        self.assertEqual(backend.copies_h2d, 3)
        backend.synchronize()
        self.assertEqual([op.op_id for op in backend.poll_completions()], ids)

    def test_adjacent_reservations_from_different_slots_stay_separate(self):
        backend = LayerSlotBackend(512, slots=2, device="cpu", asynchronous=True, coalesce_h2d=True)
        source = memoryview(bytearray(512))
        with backend.using(1):
            second = backend.reserve(256)
        with backend.using(0):
            first = backend.reserve(256)
            backend.submit_write(first, source[:256])
            backend.submit_write(second, source[256:])
        self.assertEqual(backend.copies_h2d, 2)
        backend.synchronize()
        self.assertEqual(len(backend.poll_completions()), 2)

    def test_different_backing_or_destination_gap_stays_separate(self):
        backend = LayerSlotBackend(2048, device="cpu", asynchronous=True, coalesce_h2d=True)
        source = memoryview(bytearray(3*256))
        dest = [backend.reserve(256) for _ in range(4)]
        with backend.using(0):
            backend.submit_write(dest[0], source[:256])
            backend.submit_write(dest[2], source[256:512])
            backend.submit_write(dest[3], bytearray(256))
        backend.synchronize()
        self.assertEqual(backend.counters()["copies_h2d"], 3)
        self.assertEqual(len(backend.poll_completions()), 3)
        for item in dest:
            backend.release(item)

    def test_one_cancel_one_publish_or_both_fail(self):
        for fail in (False,True):
            with self.subTest(fail=fail):
                alloc = build_allocator(cpu_bytes=65536, slab_bytes=65536, slot_bytes=2048,
                                        device="cpu", asynchronous=True, coalesce_h2d=True)
                slots = alloc.backend(Tier.GPU)
                ns = Namespace("test","rev","tok","uint8","flat",256)
                handles=[]
                for i in range(2):
                    h = alloc.allocate(ns,tier=Tier.CPU,capacity_tokens=256,bytes_per_token=1)
                    alloc.view(h,tier=Tier.CPU)[:] = bytes([11+i])*256
                    alloc.append(h,256,tier=Tier.CPU)
                    handles.append(h)
                with slots.using(0):
                    tids = [alloc.submit_migration(h,to=Tier.GPU,source=Tier.CPU,move=False) for h in handles]
                self.assertEqual(slots.counters()["copies_h2d"], 1)
                if fail:
                    with patch("proj21_hf.layer_slots._as_tensor", side_effect=RuntimeError("group failed")):
                        slots.synchronize()
                else:
                    self.assertFalse(alloc.cancel_migration(tids[0]))
                    slots.synchronize()
                ended = {t.tid:t for t in alloc.poll_completions()}
                self.assertEqual(set(ended),set(tids))
                if fail:
                    self.assertTrue(all(t.state.name=="FAILED" and "group failed" in t.reason for t in ended.values()))
                else:
                    self.assertEqual(ended[tids[0]].state.name,"CANCELLED")
                    self.assertEqual(ended[tids[1]].state.name,"PUBLISHED")
                    self.assertTrue(torch.all(slots.tensor(alloc.current(handles[1],Tier.GPU)[0].location)==12))
                for i,h in enumerate(handles):
                    self.assertTrue(alloc.current(h,Tier.CPU))
                    if fail or i==0:
                        self.assertFalse(alloc.replicas(h,Tier.GPU))
                    alloc.release(h)
                alloc.check_invariants()
                self.assertEqual(slots.usage().allocated_bytes, 0)
    def test_cuda_record_or_query_and_failed_drain_quarantine_buffers(self):
        from contextlib import nullcontext
        import ctypes
        import gc
        import weakref
        from unittest.mock import Mock
        from proj21_core.tiers import IoKind
        from proj21_hf import layer_slots

        for fail_at in ("record", "query"):
            for grouped in (False, True):
                with self.subTest(fail_at=fail_at, grouped=grouped):
                    backend = LayerSlotBackend(2048, device="cpu", asynchronous=True, coalesce_h2d=grouped)
                    backend._cuda_async = True  # CPU byte copies; inject the CUDA event and stream failures.
                    stream, event = Mock(), Mock()
                    stream.synchronize.side_effect = RuntimeError("uncertain stream")
                    getattr(event, fail_at).side_effect = RuntimeError("event failure")
                    backend._streams = {IoKind.WRITE:stream}
                    target = backend.reserve(256)
                    backing = (ctypes.c_ubyte * 256)()
                    source = memoryview(backing).cast("B")
                    host_owner = weakref.ref(backing)
                    with patch("torch.cuda.stream", return_value=nullcontext()), patch("torch.cuda.Event", return_value=event):
                        if fail_at == "record":
                            with self.assertRaisesRegex(TierError, "drain failed"):
                                with backend.using(0):
                                    backend.submit_write(target, source)
                        else:
                            with backend.using(0):
                                logical_id = backend.submit_write(target, source)
                            with self.assertRaisesRegex(TierError, "drain failed"):
                                backend.poll_completions()
                    self.assertIn(backend, layer_slots._QUARANTINED)
                    self.addCleanup(layer_slots._QUARANTINED.discard, backend)  # simulated DMA only
                    self.assertTrue(backend._unsafe)
                    self.assertEqual(len(backend._ready), 0)
                    self.assertEqual(backend._inflight[target.location], 1)
                    owner = weakref.ref(backend.buffer)
                    for call in (lambda: backend.reserve(256), lambda: backend.release(target),
                                 backend.poll_completions, lambda: backend.wait(1), backend.close):
                        with self.assertRaisesRegex(TierError, "drain failed"):
                            call()
                    del source, backing
                    gc.collect()
                    self.assertIsNotNone(owner())
                    self.assertIsNotNone(host_owner())

    def test_failed_immediate_submit_does_not_release_core_source(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from proj21_core.tiers import IoKind, UncertainSubmissionError
        from proj21_hf import layer_slots

        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                alloc = build_allocator(cpu_bytes=65536, slab_bytes=65536, slot_bytes=1024,
                                        device="cpu", asynchronous=asynchronous)
                backend = alloc.backend(Tier.GPU)
                ns = Namespace("test", "rev", "tok", "uint8", "flat", 256)
                handle = alloc.allocate(ns, tier=Tier.CPU, capacity_tokens=256, bytes_per_token=1)
                alloc.append(handle, 256, tier=Tier.CPU)
                stream, event = Mock(), Mock()
                stream.synchronize.side_effect = RuntimeError("drain failed")
                event.record.side_effect = RuntimeError("record failed")
                backend._cuda_async = asynchronous
                backend.device = torch.device("cuda")  # actual tensor remains on the CPU
                backend._streams = {IoKind.WRITE:stream}
                with patch("torch.cuda.stream",return_value=nullcontext()), patch("torch.cuda.Event",return_value=event), patch("torch.cuda.current_stream",return_value=stream):
                    with self.assertRaises(UncertainSubmissionError):
                        alloc.submit_migration(handle,to=Tier.GPU,source=Tier.CPU)
                self.addCleanup(layer_slots._QUARANTINED.discard, backend)
                with self.assertRaisesRegex(TierError, "drain failed"):
                    alloc.release(handle)
                self.assertTrue(alloc.replicas(handle,Tier.CPU)[0].inflight)
                self.assertEqual(alloc.backend(Tier.CPU).usage().allocated_bytes,256)
                self.assertEqual(backend.usage().allocated_bytes,256)
                self.assertEqual(len(backend._ready),0)

    def test_query_failure_with_confirmed_drain_reports_each_member_failed(self):
        from contextlib import nullcontext
        from unittest.mock import Mock
        from proj21_core.tiers import IoKind
        backend = LayerSlotBackend(1024, device="cpu", asynchronous=True, coalesce_h2d=True)
        stream, event = Mock(), Mock()
        event.query.side_effect = RuntimeError("injected query")
        backend._streams = {IoKind.WRITE:stream}
        backend._cuda_async = True
        source = memoryview(bytearray(512))
        with patch("torch.cuda.stream", return_value=nullcontext()), patch("torch.cuda.Event", return_value=event):
            with backend.using(0):
                dest = [backend.reserve(256) for _ in range(2)]
                ids = [backend.submit_write(dest[i],source[i*256:(i+1)*256]) for i in range(2)]
            completed = backend.poll_completions()
        self.assertEqual([c.op_id for c in completed],ids)
        self.assertTrue(all(c.status is IoStatus.FAILED and "injected query" in c.error for c in completed))
        stream.synchronize.assert_called_once()
        backend._cuda_async = False
        for item in dest:
            backend.release(item)
        self.assertEqual(backend.usage().allocated_bytes,0)
