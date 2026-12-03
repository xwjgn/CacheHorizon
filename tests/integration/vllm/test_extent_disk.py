"""External vLLM factories with real file I/O and no GPU."""

import importlib.util
from pathlib import Path
import tempfile
from threading import Event
import time
from types import SimpleNamespace
import unittest

HAS_VLLM = importlib.util.find_spec("vllm") is not None


@unittest.skipUnless(HAS_VLLM, "requires vLLM 0.32.0")
class DiskTier(unittest.TestCase):
    def setUp(self):
        import numpy
        from vllm.v1.kv_offload.base import LookupResult, ReqContext
        from vllm.v1.kv_offload.tiering.base import TransferJob
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

        self.hits = LookupResult
        self.request = ReqContext("unit-0")
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.buffer = bytearray(b"AAAABBBBCCCCDDDD")
        config = dict(
            type="ExtentDiskTier", module_path="proj21_vllm.ssd", directory=self.root, capacity_bytes=8
        )
        self.tier = SecondaryTierFactory.create_secondary_tier(
            config,
            memoryview(self.buffer).cast("B", (4, 4)),
            SimpleNamespace(kv_events_config=SimpleNamespace(enable_kv_cache_events=True)),
        )
        self.addCleanup(self.tier.shutdown)
        self.job = lambda n, keys, ids, load=False: TransferJob(n, keys, numpy.array(ids), load, self.request)

    def finished(self):
        results = []
        deadline = time.monotonic() + 5.0
        while self.tier.has_pending_work():
            results.extend(self.tier.get_finished_jobs())
            if time.monotonic() > deadline:
                self.fail("timed out polling a disk job")
            time.sleep(0.001)
        return results

    def test_round_trip_and_short_io(self):
        from proj21_storage.ssd_file import FaultPlan

        self.tier.store.file.faults = FaultPlan(max_io_bytes=1)
        self.tier.submit_store(self.job(1, [b"a", b"b"], [0, 1]))
        self.assertTrue(self.finished()[0].success)
        self.tier.submit_load(self.job(2, [b"b", b"a"], [2, 3], True))
        self.assertTrue(self.finished()[0].success)
        self.assertEqual(self.buffer[8:], b"BBBBAAAA")
        stats = self.tier.store.file.stats()
        self.assertEqual((stats.bytes_read, stats.bytes_written), (8, 8))
        self.assertGreater(stats.short_reads, 0)
        self.assertGreater(stats.short_writes, 0)
        self.assertEqual(self.finished(), [])

    def test_atomic_batch_failure_and_space_reuse(self):
        from proj21_storage.ssd_file import FaultPlan

        self.tier.store.file.faults = FaultPlan(enospc_after_bytes=5)
        self.tier.submit_store(self.job(1, [b"a", b"b"], [0, 1]))
        (result,) = self.finished()
        self.assertFalse(result.success)
        self.assertEqual(result.transfer_bytes, 5)
        self.assertTrue(all(self.tier.lookup(k, self.request) is self.hits.MISS for k in (b"a", b"b")))
        self.tier.store.file.faults = None
        self.tier.submit_store(self.job(2, [b"c", b"d"], [2, 3]))
        self.assertTrue(self.finished()[0].success)
        self.tier.submit_store(self.job(3, [b"e"], [0]))
        self.assertTrue(self.finished()[0].success)
        self.assertIs(self.tier.lookup(b"c", self.request), self.hits.MISS)
        self.tier.store.check_invariants()
        self.assertEqual(
            [(event.keys, event.removed) for event in self.tier.take_events()],
            [([b"c", b"d"], False), ([b"c"], True), ([b"e"], False)],
        )
        self.assertEqual(self.tier.take_events(), [])

    def test_failed_read_never_reports_a_valid_promotion(self):
        from proj21_storage.ssd_file import FaultPlan

        self.tier.submit_store(self.job(1, [b"a"], [0]))
        self.assertTrue(self.finished()[0].success)
        # A premature EOF and an EIO both produce explicit failed jobs.
        faults = FaultPlan(eof_calls=frozenset({1}), eio_calls=frozenset({2}))
        for n in (2, 4):
            self.tier.store.file.faults = faults
            self.tier.submit_load(self.job(n, [b"a"], [1], True))
            self.assertFalse(self.finished()[0].success)
            self.assertIs(self.tier.lookup(b"a", self.request), self.hits.MISS)
            self.tier.store.file.faults = None
            self.tier.submit_store(self.job(n + 1, [b"a"], [0]))
            self.assertTrue(self.finished()[0].success)
        self.tier.submit_load(self.job(6, [b"a"], [1], True))
        self.assertTrue(self.finished()[0].success)
        self.assertEqual(self.buffer[4:8], b"AAAA")

    def test_queued_reader_protects_extent_from_disk_eviction(self):
        self.tier.submit_store(self.job(1, [b"a", b"b"], [0, 1]))
        self.assertTrue(self.finished()[0].success)
        entered, resume = Event(), Event()
        transfer = self.tier._transfer

        def delayed(load, pairs):
            if not load:
                entered.set()
                if not resume.wait(5):
                    raise TimeoutError("test did not release store")
            transfer(load, pairs)

        self.tier._transfer = delayed
        self.tier.submit_store(self.job(2, [b"c"], [2]))
        try:
            self.assertTrue(entered.wait(3))
            self.tier.submit_load(self.job(3, [b"a"], [3], True))
        finally:
            resume.set()
        self.assertEqual({r.job_id: r.success for r in self.finished()}, {2: True, 3: True})
        self.assertEqual(self.buffer[12:16], b"AAAA")
        self.assertIs(self.tier.lookup(b"a", self.request), self.hits.HIT)
        self.assertIs(self.tier.lookup(b"b", self.request), self.hits.MISS)

    def test_cancelled_request_and_close_wait_for_issued_jobs(self):
        entered, gate = Event(), Event()
        write = self.tier.store.write

        def slow(extent, data):
            entered.set()
            if not gate.wait(5):
                raise TimeoutError("test did not release worker")
            write(extent, data)

        self.tier.store.write = slow
        self.tier.submit_store(self.job(1, [b"a"], [0]))
        try:
            self.assertTrue(entered.wait(3))
            self.assertEqual(self.tier.get_finished_jobs(), [])
            self.assertIs(self.tier.lookup(b"a", self.request), self.hits.RETRY)
            self.tier.on_request_finished(self.request)
        finally:
            gate.set()
        self.tier.shutdown()
        self.assertTrue(self.finished()[0].success)
        self.assertFalse(list(Path(self.root).glob("*.cache")))

    def test_reset_drain_discards_prior_generation(self):
        self.tier.submit_store(self.job(1, [b"a"], [0]))
        self.tier.drain_jobs()
        self.assertTrue(self.finished()[0].success)
        self.assertIs(self.tier.lookup(b"a", self.request), self.hits.MISS)
        self.tier.submit_store(self.job(2, [b"a"], [1]))
        self.assertTrue(self.finished()[0].success)
        self.tier.submit_load(self.job(3, [b"a"], [2], True))
        self.assertTrue(self.finished()[0].success)
        self.assertEqual(self.buffer[8:12], b"BBBB")

    def test_gpu_mutation_fails_closed(self):
        from proj21_vllm.connector import HorizonOffloadingConnector

        transfer = SimpleNamespace(kv_connector_extra_config={"gpu_retention": True})
        with self.assertRaisesRegex(ValueError, "reuse watchers and generations"):
            HorizonOffloadingConnector(SimpleNamespace(kv_transfer_config=transfer), None, None)

    def test_cpu_policy_reuse_priority_pins_and_atomic_eviction(self):
        from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus
        from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

        cls = CachePolicyFactory.get_cache_policy_cls("ReuseFirstLRU", "proj21_vllm.policy")
        policy = cls(3)
        for i, k in enumerate((b"a", b"b", b"c")):
            chunk = ChunkStatus(i)
            chunk.ref_cnt = 0
            policy.insert(k, chunk)
        policy.on_request_finished([[b"a", b"b", b"c"]], {b"a", b"c"}, {b"b"}, self.request)
        self.assertIsNone(policy.evict(3, {b"a"}))
        self.assertEqual([k for k, _ in policy.evict(1, {b"c"})], [b"a"])
        policy.mark_non_evictable(b"b")
        self.assertEqual([k for k, _ in policy.evict(1, set())], [b"c"])
