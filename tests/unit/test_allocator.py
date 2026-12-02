"""The unified allocator over in-memory backends (ARCHITECTURE section 9)."""

import unittest

from proj21_core.allocator import Allocator, AllocatorError, Placement
from proj21_core.identity import Namespace, StaleHandleError
from proj21_core.lifecycle import (
    BusyError, DataLossError, LifecycleError, OwnershipError, TransferKind, TransferState,
)
from proj21_core.metadata import ReplicaState
from proj21_core.tiers import Owner, Tier
from proj21_storage.memory import ManualClock, MemoryBackend, linear_latency

from tests.support import Opaque, host_bytes

NS = Namespace("m", "rev", "tok", "bfloat16", "unit", 4)
BPT = 16
CAP = 4
BLOCK = CAP * BPT


def payload(seed, tokens, first=0):
    return bytes((seed * 31 + i) % 251 for i in range(first * BPT, (first + tokens) * BPT))


class AllocatorTests(unittest.TestCase):
    def setUp(self):
        self.clock = ManualClock()
        self.failing = False
        self.cancellable = True
        options = dict(clock=self.clock, latency=linear_latency(1.0), alignment=BLOCK,
                       fail=lambda kind, op, n: self.failing,
                       can_cancel=lambda kind, op: self.cancellable)
        self.gpu = MemoryBackend(4 * BLOCK, tier=Tier.GPU, **options)
        self.cpu = MemoryBackend(8 * BLOCK, tier=Tier.CPU, **options)
        self.ssd = Opaque(MemoryBackend(16 * BLOCK, tier=Tier.SSD, **options))
        self.backends = {Tier.GPU: self.gpu, Tier.CPU: self.cpu, Tier.SSD: self.ssd}
        self.alloc = Allocator(self.backends, clock=self.clock)

    def tearDown(self):
        self.alloc.check_invariants()

    # -- helpers
    def fill(self, tier=Tier.CPU, tokens=3, seed=1):
        handle = self.alloc.allocate(NS, tier=tier, capacity_tokens=CAP, bytes_per_token=BPT)
        self.assertIsNotNone(handle)
        self.alloc.view(handle, tier=tier, token_start=0, token_end=tokens)[:] = payload(seed, tokens)
        self.alloc.append(handle, tokens, tier=tier)
        return handle

    def stored(self, handle, tier):
        """Bytes of the readable copy on ``tier``, up to the tokens it holds."""
        info = self.alloc.info(handle)
        replica = next(r for r in info.replicas if r.tier == tier and r.state is ReplicaState.READY)
        nbytes = (replica.token_end - info.token_start) * BPT
        return host_bytes(self.backends[tier], replica.location, nbytes)

    def settle(self, seconds=10.0):
        self.clock.advance(seconds)
        return self.alloc.poll_completions()

    def used(self, tier):
        return self.backends[tier].usage().allocated_bytes

    def tiers_of(self, handle):
        return sorted((r.tier, r.state) for r in self.alloc.info(handle).replicas)

    # -- construction
    def test_backends_must_match_their_tier_and_be_core_managed(self):
        with self.assertRaises(ValueError):
            Allocator({Tier.GPU: self.cpu})
        framework = Opaque(MemoryBackend(BLOCK, tier=Tier.GPU))
        framework.owner = Owner.VLLM_BLOCK_POOL
        with self.assertRaises(ValueError):
            Allocator({Tier.GPU: framework})
        hf = Opaque(MemoryBackend(BLOCK, tier=Tier.CPU))
        hf.owner = Owner.HF_LAYER_SLOTS  # GPU-only owner on the CPU tier
        with self.assertRaises(ValueError):
            Allocator({Tier.CPU: hf})
        with self.assertRaises(TypeError):
            Allocator({Tier.CPU: object()})

    # -- allocate, append, release
    def test_allocate_write_append_and_release(self):
        handle = self.fill(tokens=3)
        info = self.alloc.info(handle)
        self.assertEqual((info.token_start, info.token_end, info.refs), (0, 3, 1))
        self.assertEqual(self.stored(handle, Tier.CPU), payload(1, 3))
        self.assertEqual(self.used(Tier.CPU), BLOCK)
        self.assertEqual(self.alloc.usage()[Tier.CPU].valid_bytes, 3 * BPT)
        self.alloc.release(handle)
        self.assertEqual(self.used(Tier.CPU), 0)
        self.assertFalse(self.alloc.table.is_live(handle))
        with self.assertRaises(StaleHandleError):
            self.alloc.retain(handle)

    def test_allocate_returns_none_when_the_tier_is_full(self):
        handles = [self.fill(Tier.GPU, seed=i) for i in range(4)]
        self.assertIsNone(self.alloc.allocate(NS, tier=Tier.GPU, capacity_tokens=CAP,
                                              bytes_per_token=BPT))
        self.assertEqual(len(self.alloc.table), 4)
        self.assertEqual(self.used(Tier.GPU), 4 * BLOCK)
        for handle in handles:
            self.alloc.release(handle)

    def test_refused_create_releases_the_reservation(self):
        parent = self.fill(tokens=3)  # not full: cannot be a parent
        with self.assertRaises(LifecycleError):
            self.alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=CAP, bytes_per_token=BPT,
                                token_start=3, parent=parent)
        self.assertEqual(self.used(Tier.CPU), BLOCK)
        with self.assertRaises(ValueError):
            self.alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=0, bytes_per_token=BPT)
        with self.assertRaises(AllocatorError):
            Allocator({Tier.CPU: self.cpu}).allocate(NS, tier=Tier.SSD, capacity_tokens=CAP,
                                                     bytes_per_token=BPT)
        self.alloc.release(parent)

    def test_view_needs_a_host_addressable_core_managed_copy(self):
        handle = self.fill()
        with self.assertRaises(ValueError):
            self.alloc.view(handle, tier=Tier.CPU, token_start=2, token_end=CAP + 1)
        self.alloc.submit_migration(handle, to=Tier.SSD)
        self.settle()
        with self.assertRaises(AllocatorError):
            self.alloc.view(handle, tier=Tier.SSD)
        self.alloc.release(handle)

    # -- migration
    def test_move_to_ssd_and_back_to_gpu(self):
        handle = self.fill(tokens=3)
        tid = self.alloc.submit_migration(handle, to=Tier.SSD)
        self.assertEqual(self.alloc.placement(tid).tier, Tier.SSD)  # the SSD writes from a CPU view
        self.assertEqual(self.alloc.poll_completions(), [])  # not due yet
        self.assertEqual(self.tiers_of(handle), [(Tier.CPU, ReplicaState.READY),
                                                 (Tier.SSD, ReplicaState.INFLIGHT)])
        [done] = self.settle()
        self.assertEqual((done.tid, done.state), (tid, TransferState.PUBLISHED))
        self.assertIsNone(self.alloc.placement(tid))
        self.assertEqual(self.tiers_of(handle), [(Tier.SSD, ReplicaState.READY)])
        self.assertEqual(self.used(Tier.CPU), 0)
        self.assertEqual(self.stored(handle, Tier.SSD), payload(1, 3))

        tid = self.alloc.submit_migration(handle, to=Tier.GPU)
        self.assertEqual(self.alloc.placement(tid).tier, Tier.SSD)  # the SSD reads into a GPU view
        [done] = self.settle()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        self.assertEqual(self.tiers_of(handle), [(Tier.GPU, ReplicaState.READY)])
        self.assertEqual(self.stored(handle, Tier.GPU), payload(1, 3))
        self.assertEqual(self.used(Tier.SSD), 0)
        self.alloc.release(handle)

    def test_per_tier_queries_match_the_block_snapshot(self):
        handle = self.fill(tokens=3)
        self.alloc.submit_migration(handle, to=Tier.GPU, move=False)
        for settled in (False, True):  # with a copy in flight, then published
            if settled:
                self.settle()
            info = self.alloc.info(handle)
            for tier in (None, *Tier):
                self.assertEqual(self.alloc.replicas(handle, tier),
                                 tuple(r for r in info.replicas if tier is None or r.tier == tier))
                self.assertEqual(self.alloc.current(handle, tier), info.current(tier))
            self.assertEqual(self.alloc.token_range(handle), (info.token_start, info.token_end))
        self.assertEqual(len(self.alloc.current(handle)), 2)
        self.alloc.release(handle)

    def test_copy_keeps_the_source_and_takes_the_backend_done_time(self):
        handle = self.fill()
        self.clock.advance(0.5)
        tid = self.alloc.submit_migration(handle, to=Tier.GPU, move=False)
        self.assertEqual(self.alloc.placement(tid), Placement(Tier.GPU, 1))  # both addressable: target writes
        [done] = self.settle()
        self.assertEqual(done.done_at, 1.5)  # when the I/O finished, not when it was polled
        self.assertEqual(done.ready_at, self.clock())
        self.assertEqual(self.tiers_of(handle), [(Tier.GPU, ReplicaState.READY),
                                                 (Tier.CPU, ReplicaState.READY)])
        self.assertEqual(self.stored(handle, Tier.GPU), self.stored(handle, Tier.CPU))
        self.alloc.release(handle)
        self.assertEqual(self.used(Tier.GPU) + self.used(Tier.CPU), 0)

    def test_source_is_the_nearest_current_copy(self):
        handle = self.fill(Tier.GPU)
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        self.settle()
        tid = self.alloc.submit_migration(handle, to=Tier.CPU, move=False)
        transfer = self.alloc.table.transfer(tid)
        source = next(r for r in self.alloc.info(handle).replicas if r.rid == transfer.source)
        self.assertEqual(source.tier, Tier.GPU)  # GPU and SSD tie; the faster one wins
        self.settle()
        with self.assertRaises(LifecycleError):  # no copy left to move from
            self.alloc.submit_migration(handle, to=Tier.SSD, source=Tier.SSD)
        self.alloc.release(handle)

    def test_moved_source_waits_for_its_readers(self):
        handle = self.fill()
        lease = self.alloc.acquire_read(handle, Tier.CPU)
        self.alloc.submit_migration(handle, to=Tier.SSD)
        [done] = self.settle()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        self.assertEqual(self.tiers_of(handle), [(Tier.CPU, ReplicaState.RETIRING),
                                                 (Tier.SSD, ReplicaState.READY)])
        self.assertEqual(self.used(Tier.CPU), BLOCK)
        self.alloc.release_read(lease)
        self.assertEqual(self.used(Tier.CPU), 0)
        self.alloc.release(handle)

    def test_full_target_returns_none_and_changes_nothing(self):
        gpu = [self.fill(Tier.GPU, seed=i) for i in range(4)]
        handle = self.fill(Tier.CPU)
        before = self.alloc.info(handle)
        self.assertIsNone(self.alloc.submit_migration(handle, to=Tier.GPU))
        self.assertEqual(self.alloc.info(handle), before)
        self.assertEqual(self.alloc.table.transfers(), [])
        for h in gpu + [handle]:
            self.alloc.release(h)

    def test_each_tier_holds_one_copy(self):
        handle = self.fill()
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        with self.assertRaises(BusyError):
            self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        self.settle()
        with self.assertRaises(LifecycleError):
            self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        with self.assertRaises(LifecycleError):
            self.alloc.add_replica(handle, Tier.SSD)
        self.assertEqual(self.used(Tier.SSD), BLOCK)
        # An explicit same-tier source moves the copy (defragmentation).
        with self.assertRaises(LifecycleError):
            self.alloc.submit_migration(handle, to=Tier.CPU, source=Tier.CPU, move=False)
        old = self.alloc.info(handle).current(Tier.CPU)[0]
        self.alloc.submit_migration(handle, to=Tier.CPU, source=Tier.CPU)
        self.settle()
        [new] = self.alloc.info(handle).current(Tier.CPU)
        self.assertNotEqual(new.rid, old.rid)
        self.assertEqual(self.stored(handle, Tier.CPU), payload(1, 3))
        self.assertEqual(self.used(Tier.CPU), BLOCK)
        self.alloc.release(handle)

    def test_failed_io_releases_the_target(self):
        handle = self.fill()
        self.failing = True
        tid = self.alloc.submit_migration(handle, to=Tier.SSD)
        [done] = self.settle()
        self.assertEqual((done.tid, done.state, done.reason),
                         (tid, TransferState.FAILED, "injected write failure"))
        self.assertEqual(self.tiers_of(handle), [(Tier.CPU, ReplicaState.READY)])
        self.assertEqual(self.used(Tier.SSD), 0)
        self.assertEqual(self.stored(handle, Tier.CPU), payload(1, 3))
        self.alloc.release(handle)

    def test_cancel_before_the_io_runs(self):
        handle = self.fill()
        tid = self.alloc.submit_migration(handle, to=Tier.SSD)
        self.assertFalse(self.alloc.cancel_migration(tid))  # submitted: ends at a later poll
        self.assertEqual(self.alloc.table.transfer(tid).state, TransferState.CANCEL_REQUESTED)
        self.assertEqual(self.ssd.inner.stats().cancelled, 1)  # forwarded to the backend
        [done] = self.alloc.poll_completions()
        self.assertEqual(done.state, TransferState.CANCELLED)
        self.assertEqual(self.used(Tier.SSD), 0)
        self.assertEqual(self.tiers_of(handle), [(Tier.CPU, ReplicaState.READY)])
        self.alloc.release(handle)

    def test_cancel_refused_by_the_backend_never_publishes(self):
        handle = self.fill()
        self.cancellable = False
        tid = self.alloc.submit_migration(handle, to=Tier.SSD)
        self.assertFalse(self.alloc.cancel_migration(tid))
        self.assertEqual(self.alloc.poll_completions(), [])
        self.assertEqual(self.used(Tier.SSD), BLOCK)  # the I/O may still write there
        [done] = self.settle()
        self.assertEqual(done.state, TransferState.CANCELLED)
        self.assertEqual(self.ssd.inner.stats().done, 1)
        self.assertEqual(self.used(Tier.SSD), 0)
        self.alloc.release(handle)

    def test_releasing_a_block_cancels_its_migrations(self):
        handle = self.fill()
        self.alloc.submit_migration(handle, to=Tier.SSD)
        self.alloc.release(handle)
        self.assertEqual(len(self.alloc.table), 1)  # still draining
        self.assertEqual(self.used(Tier.CPU), BLOCK)  # read by the I/O in flight
        [done] = self.alloc.poll_completions()
        self.assertEqual((done.state, done.reason), (TransferState.CANCELLED, "block_destroyed"))
        self.assertEqual(len(self.alloc.table), 0)
        self.assertEqual(self.used(Tier.CPU) + self.used(Tier.SSD), 0)

    def test_backend_refusing_a_submission_leaves_nothing_behind(self):
        handle = self.fill()
        self.ssd.refuse = True
        with self.assertRaises(ValueError):
            self.alloc.submit_migration(handle, to=Tier.SSD)
        self.assertEqual(self.alloc.table.transfers(), [])
        self.assertEqual(self.used(Tier.SSD), 0)
        self.assertEqual(self.tiers_of(handle), [(Tier.CPU, ReplicaState.READY)])
        self.alloc.release(handle)

    def test_pinned_copy_cannot_move(self):
        handle = self.fill()
        self.alloc.pin(handle, Tier.CPU)
        with self.assertRaises(BusyError):
            self.alloc.submit_migration(handle, to=Tier.SSD)
        self.assertEqual(self.used(Tier.SSD), 0)
        with self.assertRaises(BusyError):
            self.alloc.evict(handle, Tier.CPU)
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        self.settle()
        self.alloc.unpin(handle, Tier.CPU)
        with self.assertRaises(LifecycleError):
            self.alloc.unpin(handle, Tier.CPU)
        self.alloc.evict(handle, Tier.CPU)
        self.assertEqual(self.used(Tier.CPU), 0)
        self.alloc.release(handle)

    def test_gpu_to_ssd_needs_a_host_addressable_side(self):
        alloc = Allocator({Tier.GPU: Opaque(MemoryBackend(BLOCK, tier=Tier.GPU)), Tier.SSD: self.ssd})
        handle = alloc.allocate(NS, tier=Tier.GPU, capacity_tokens=CAP, bytes_per_token=BPT)
        alloc.append(handle, 2, tier=Tier.GPU)
        with self.assertRaises(LifecycleError):
            alloc.submit_migration(handle, to=Tier.SSD)
        self.assertEqual(self.used(Tier.SSD), 0)
        alloc.release(handle)
        alloc.check_invariants()

    # -- incremental write-back (mode B)
    def test_writeback_copies_only_the_missing_tokens(self):
        handle = self.fill(Tier.GPU, tokens=2)
        self.alloc.add_replica(handle, Tier.CPU)
        self.assertIsNotNone(self.alloc.submit_writeback(handle, to=Tier.CPU))
        [first] = self.settle()
        self.assertEqual((first.kind, first.token_start, first.nbytes),
                         (TransferKind.EXTEND, 0, 2 * BPT))
        self.alloc.view(handle, tier=Tier.GPU, token_start=2, token_end=3)[:] = payload(1, 1, first=2)
        self.alloc.append(handle, 1, tier=Tier.GPU)
        self.assertEqual(self.stored(handle, Tier.CPU), payload(1, 2))  # lagging, still readable
        tid = self.alloc.submit_writeback(handle, to=Tier.CPU)
        lease = self.alloc.acquire_read(handle, Tier.CPU, upto=2)  # old tokens stay readable
        [second] = self.settle()
        self.assertEqual((second.tid, second.state, second.token_start, second.nbytes),
                         (tid, TransferState.PUBLISHED, 2, BPT))
        self.assertEqual(self.stored(handle, Tier.CPU), payload(1, 3))
        self.assertIsNone(self.alloc.submit_writeback(handle, to=Tier.CPU))  # already current
        self.alloc.release_read(lease)
        with self.assertRaises(LifecycleError):  # no copy on the SSD to extend
            self.alloc.submit_writeback(handle, to=Tier.SSD)
        self.alloc.release(handle)
        self.assertEqual(self.used(Tier.GPU) + self.used(Tier.CPU), 0)

    def test_modify_invalidates_other_copies(self):
        handle = self.fill(Tier.GPU)
        self.alloc.submit_migration(handle, to=Tier.CPU, move=False)
        self.settle()
        tid = self.alloc.submit_migration(handle, to=Tier.SSD, source=Tier.CPU, move=False)
        self.alloc.modify(handle, tier=Tier.GPU)
        self.alloc.view(handle, tier=Tier.GPU, token_start=0, token_end=3)[:] = payload(9, 3)
        self.assertEqual(self.used(Tier.CPU), BLOCK)  # still read by the SSD write
        [done] = self.settle()
        self.assertEqual((done.tid, done.state, done.reason),
                         (tid, TransferState.DISCARDED, "stale_version"))
        self.assertEqual(self.tiers_of(handle), [(Tier.GPU, ReplicaState.READY)])
        self.assertEqual(self.used(Tier.CPU) + self.used(Tier.SSD), 0)
        self.alloc.release(handle)

    # -- sharing
    def test_cow_gives_a_private_copy(self):
        handle = self.fill(tokens=2)
        self.alloc.retain(handle)
        new, tid = self.alloc.cow(handle, tier=Tier.GPU)
        self.assertEqual(self.alloc.info(handle).refs, 1)
        [done] = self.settle()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        self.assertEqual(self.stored(new, Tier.GPU), payload(1, 2))
        self.alloc.view(new, tier=Tier.GPU, token_start=2, token_end=3)[:] = payload(5, 1)
        self.alloc.append(new, 1, tier=Tier.GPU)
        self.assertEqual(self.alloc.info(handle).token_end, 2)
        self.alloc.release(new)
        self.alloc.release(handle)
        self.assertEqual(len(self.alloc.table), 0)

    def test_refused_cow_returns_the_reference(self):
        handle = self.fill(tokens=2)
        self.alloc.retain(handle)
        self.ssd.refuse = True
        with self.assertRaises(ValueError):
            self.alloc.cow(handle, tier=Tier.SSD)
        self.assertEqual(self.alloc.info(handle).refs, 2)
        self.assertEqual(len(self.alloc.table), 1)
        self.assertEqual(self.used(Tier.SSD), 0)
        self.alloc.release(handle)
        self.alloc.release(handle)

    def test_cow_of_a_last_reference_releases_the_original(self):
        handle = self.fill(tokens=2)
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        self.settle()
        self.assertEqual(self.alloc.seal(handle, "k0"), handle)
        duplicate = self.fill(Tier.GPU, tokens=2)
        self.assertEqual(self.alloc.seal(duplicate, "k0"), handle)  # sealed, not indexed
        new, _ = self.alloc.cow(duplicate, tier=Tier.CPU)
        self.assertEqual(self.used(Tier.GPU), BLOCK)  # still read by the copy
        self.settle()
        self.assertFalse(self.alloc.table.is_live(duplicate))
        self.assertEqual(self.used(Tier.GPU), 0)
        self.alloc.release(new)
        self.alloc.release(handle)

    def test_cached_blocks_are_found_and_evicted(self):
        handle = self.fill()
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False)
        self.settle()
        self.assertEqual(self.alloc.seal(handle, "k0"), handle)
        self.alloc.release(handle)  # unreferenced, still cached
        self.assertEqual(self.alloc.lookup("k0"), handle)
        self.assertEqual(self.alloc.lookup_prefix(["k0", "k1"]), [handle])
        self.alloc.evict(handle, Tier.CPU)
        self.assertEqual(self.used(Tier.CPU), 0)
        self.assertEqual(self.alloc.lookup("k0"), handle)  # the SSD copy still serves it
        self.alloc.retain(handle)
        with self.assertRaises(DataLossError):  # last copy of a referenced block
            self.alloc.evict(handle, Tier.SSD)
        self.alloc.release(handle)
        self.alloc.evict(handle, Tier.SSD)
        self.assertIsNone(self.alloc.lookup("k0"))
        self.assertEqual(len(self.alloc.table), 0)
        self.assertEqual(self.used(Tier.SSD), 0)

    # -- framework-owned copies (mode A)
    def observed(self, tokens=3):
        handle = self.alloc.create_block(NS, capacity_tokens=CAP, bytes_per_token=BPT)
        rid = self.alloc.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                         location=("vllm", 7), allocated_bytes=BLOCK)
        self.alloc.append(handle, tokens, tier=Tier.GPU)
        buffer = bytearray(BLOCK)
        buffer[:tokens * BPT] = payload(4, tokens)
        return handle, rid, buffer

    def test_framework_copy_is_read_from_the_adapter_buffer(self):
        handle, _, buffer = self.observed()
        with self.assertRaises(LifecycleError):  # no buffer: no core-managed copy to read
            self.alloc.submit_migration(handle, to=Tier.CPU, move=False)
        with self.assertRaises(OwnershipError):  # core never retires vLLM's block
            self.alloc.submit_migration(handle, to=Tier.CPU, move=True, source_buffer=buffer)
        with self.assertRaises(OwnershipError):
            self.alloc.view(handle, tier=Tier.GPU)
        self.assertEqual(self.used(Tier.CPU), 0)
        tid = self.alloc.submit_migration(handle, to=Tier.CPU, move=False, source_buffer=buffer)
        self.assertEqual(self.alloc.placement(tid).tier, Tier.CPU)
        [done] = self.settle()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        self.assertEqual(self.stored(handle, Tier.CPU), payload(4, 3))
        self.alloc.release(handle)
        self.assertEqual(self.used(Tier.CPU), 0)

    def test_framework_dropping_the_source_discards_the_copy(self):
        handle, rid, buffer = self.observed()
        self.alloc.submit_migration(handle, to=Tier.SSD, move=False, source_buffer=buffer)
        self.alloc.observe_dropped(handle, rid)
        buffer[:] = b"\xee" * BLOCK  # vLLM reused the block
        [done] = self.settle()
        self.assertEqual((done.state, done.reason), (TransferState.DISCARDED, "source_dropped"))
        self.assertEqual(self.used(Tier.SSD), 0)
        self.alloc.release(handle)
        self.assertEqual(len(self.alloc.table), 0)

    # -- consistency checks
    def test_completion_the_allocator_did_not_submit(self):
        reservation = self.cpu.reserve(BLOCK)
        self.cpu.submit_write(reservation, bytes(BLOCK))
        self.clock.advance(5)
        with self.assertRaises(AllocatorError):
            self.alloc.poll_completions()
        self.cpu.release(reservation)

    def test_completions_not_yet_applied_survive_a_failure(self):
        first, second = self.fill(seed=1), self.fill(seed=2)
        self.alloc.submit_migration(first, to=Tier.SSD)
        self.alloc.submit_migration(second, to=Tier.SSD)
        self.clock.advance(5)
        table_complete = self.alloc.table.complete_from
        calls = []

        def broken_once(tid, completion, **kwargs):
            calls.append(tid)
            if len(calls) == 1:
                raise RuntimeError("bug while applying a completion")
            return table_complete(tid, completion, **kwargs)

        self.alloc.table.complete_from = broken_once
        with self.assertRaises(RuntimeError):
            self.alloc.poll_completions()
        # The second completion was polled from the backend but not applied: it is kept.
        [done] = self.alloc.poll_completions()
        self.assertEqual(done.state, TransferState.PUBLISHED)
        self.assertEqual(self.alloc.info(second).current(Tier.SSD)[0].tier, Tier.SSD)
        # The first transfer lost its completion to the bug, which the checks report.
        with self.assertRaises(AllocatorError):
            self.alloc.check_invariants()
        del self.alloc.table.complete_from
        self.alloc.table.complete(calls[0])
        self.alloc.poll_completions()
        self.alloc.release(first)
        self.alloc.release(second)

    def test_refused_replica_releases_the_reservation(self):
        def refuse(*args, **kwargs):
            raise LifecycleError("refused")

        self.alloc.table.add_replica = refuse
        with self.assertRaises(LifecycleError):
            self.alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=CAP, bytes_per_token=BPT)
        del self.alloc.table.add_replica
        self.assertEqual(self.used(Tier.CPU), 0)
        self.assertEqual(len(self.alloc.table), 0)

    def test_check_invariants_compares_backend_usage(self):
        reservation = self.ssd.reserve(BLOCK)
        with self.assertRaises(AllocatorError):
            self.alloc.check_invariants()
        self.ssd.release(reservation)

    def test_usage_reports_both_records(self):
        handle = self.fill(tokens=1)
        self.assertEqual(self.alloc.usage()[Tier.CPU].allocated_bytes, BLOCK)
        usage = self.cpu.usage()
        self.assertEqual((usage.allocated_bytes, usage.free_bytes), (BLOCK, 7 * BLOCK))
        self.alloc.release(handle)


if __name__ == "__main__":
    unittest.main()
