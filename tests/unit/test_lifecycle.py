import itertools
import unittest

from proj21_core.identity import Namespace, StaleHandleError, prefix_keys
from proj21_core.lifecycle import (
    TRANSITIONS, BlockFullError, BlockTable, BusyError, DataLossError, InvalidTransitionError,
    LifecycleError, OwnershipError, SharedBlockError, TransferKind, TransferState,
    UnknownTransferError,
)
from proj21_core.metadata import RECLAIMABLE_STATES, ReplicaState
from proj21_core.tiers import Completion, IoKind, IoStatus, Owner, Reservation, Tier

NS = Namespace("Qwen/Qwen3-0.6B", "rev", "qwen3@rev", "bfloat16", "test.layout", 16)
BPT = 4  # bytes per token
FULL = 16 * BPT
S = ReplicaState
TS = TransferState
PLACES = {Tier.GPU: Owner.HF_LAYER_SLOTS, Tier.CPU: Owner.STORAGE_CPU_POOL, Tier.SSD: Owner.STORAGE_EXTENT}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.table = BlockTable(clock=Clock())
        self.serials = itertools.count(1)
        self.freed = []

    def tearDown(self):
        self.table.check_invariants()

    def res(self, nbytes=FULL):
        serial = next(self.serials)
        return Reservation(location=("loc", serial), nbytes=nbytes, serial=serial)

    def place(self, tier):
        return dict(tier=tier, owner=PLACES[tier], reservation=self.res())

    def filled(self, tier=Tier.GPU, tokens=16, **kwargs):
        """A referenced block with one current replica holding ``tokens`` tokens."""
        handle = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT, **kwargs)
        rid = self.table.add_replica(handle, **self.place(tier))
        self.table.append(handle, rid, tokens)
        return handle, rid

    def state(self, handle, rid):
        return {r.rid: r for r in self.table.info(handle).replicas}[rid].state

    def drain_reclaimable(self):
        """Free everything reclaimable through its owner, as the allocator will."""
        items = self.table.reclaimable()
        for item in items:
            self.assertFalse(item.owner.framework_owned)
            self.freed.append(item.location)
            self.table.released(item.block, item.rid)
        return items

    def migrate(self, handle, rid, tier, move=True):
        tid = self.table.begin_copy(handle, rid, move=move, **self.place(tier))
        self.table.submitted(tid, op_id=100 + tid)
        result = self.table.complete(tid)
        self.assertIs(result.state, TS.PUBLISHED)
        return result


class ReferencesAndHandles(LifecycleTest):
    def test_refcount_and_destruction_make_the_handle_stale(self):
        handle, rid = self.filled()
        self.table.retain(handle)
        self.table.release(handle)
        self.assertEqual(self.table.info(handle).refs, 1)
        self.table.release(handle)
        self.assertIs(self.state(handle, rid), S.RECLAIMABLE)
        self.assertEqual(len(self.drain_reclaimable()), 1)
        self.assertFalse(self.table.is_live(handle))
        with self.assertRaises(StaleHandleError):
            self.table.info(handle)
        with self.assertRaises(StaleHandleError):
            self.table.retain(handle)
        reused = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        self.assertEqual(reused.index, handle.index)
        self.assertEqual(reused.generation, handle.generation + 1)

    def test_references_never_go_negative(self):
        handle, _ = self.filled()
        self.table.seal(handle, "k")
        self.table.release(handle)  # cached, unreferenced
        with self.assertRaises(LifecycleError):
            self.table.release(handle)
        self.assertEqual(self.table.info(handle).refs, 0)

    def test_dying_block_cannot_be_revived(self):
        handle, rid = self.filled()
        lease = self.table.acquire_read(handle, rid)
        self.table.release(handle)
        with self.assertRaises(LifecycleError):
            self.table.retain(handle)
        self.assertIs(self.state(handle, rid), S.RETIRING)
        self.table.release_read(lease)
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(handle))

    def test_create_validates_parent_chain(self):
        parent, _ = self.filled()
        child = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT, token_start=16, parent=parent)
        self.assertEqual(self.table.info(child).parent, parent)
        partial, _ = self.filled(tokens=8)
        with self.assertRaises(LifecycleError):
            self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT, token_start=8, parent=partial)
        with self.assertRaises(LifecycleError):
            self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT, token_start=0, parent=parent)
        with self.assertRaises(LifecycleError):
            self.table.create(NS.with_layer(0), capacity_tokens=16, bytes_per_token=BPT,
                              token_start=16, parent=parent)
        with self.assertRaises(ValueError):
            self.table.create(NS, capacity_tokens=0, bytes_per_token=BPT)


class MigrationSteps(LifecycleTest):
    def test_six_steps_of_a_move(self):
        handle, gpu = self.filled(Tier.GPU)
        lease = self.table.acquire_read(handle, gpu)
        tid = self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.CPU))
        transfer = self.table.transfer(tid)
        cpu = transfer.target
        self.assertEqual((transfer.kind, transfer.state, transfer.nbytes), (TransferKind.COPY, TS.RESERVED, FULL))
        self.assertIs(self.state(handle, cpu), S.RESERVED)
        self.table.check_invariants()
        self.table.submitted(tid, op_id=7)
        self.assertIs(self.state(handle, cpu), S.INFLIGHT)
        self.table.check_invariants()
        with self.assertRaises(LifecycleError):  # not readable before publication
            self.table.acquire_read(handle, cpu)
        done = self.table.complete(tid, publish=False)
        self.assertIs(done.state, TS.COMPLETED)
        self.assertIs(self.state(handle, cpu), S.COMPLETED)
        self.table.check_invariants()
        published = self.table.publish(tid)
        self.assertIs(published.state, TS.PUBLISHED)
        self.assertEqual(published.op_id, 7)
        self.assertLess(published.reserved_at, published.submitted_at)
        self.assertLess(published.submitted_at, published.done_at)
        self.assertLess(published.done_at, published.ready_at)
        self.assertIs(self.state(handle, cpu), S.READY)
        self.assertIs(self.state(handle, gpu), S.RETIRING)  # still read
        self.assertEqual(self.table.reclaimable(), [])
        self.table.release_read(lease)
        (item,) = self.table.reclaimable()
        self.assertEqual((item.rid, item.owner, item.reason), (gpu, Owner.HF_LAYER_SLOTS, "moved"))
        self.drain_reclaimable()
        info = self.table.info(handle)
        self.assertEqual([r.rid for r in info.current()], [cpu])
        with self.assertRaises(UnknownTransferError):
            self.table.complete(tid)

    def test_copy_keeps_both_replicas(self):
        handle, gpu = self.filled()
        result = self.migrate(handle, gpu, Tier.SSD, move=False)
        self.assertEqual({r.rid for r in self.table.info(handle).current()}, {gpu, result.target})
        usage = self.table.usage()
        self.assertEqual(usage[Tier.GPU].valid_bytes, FULL)
        self.assertEqual(usage[Tier.SSD].valid_bytes, FULL)

    def test_failed_transfer_never_publishes_and_frees_its_target(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.SSD))
        self.table.submitted(tid)
        result = self.table.complete(tid, ok=False, error="disk full")
        self.assertEqual((result.state, result.reason), (TS.FAILED, "disk full"))
        self.assertIs(self.state(handle, result.target), S.FAILED)
        self.assertIs(self.state(handle, gpu), S.READY)  # source untouched
        (item,) = self.drain_reclaimable()
        self.assertEqual(item.rid, result.target)
        self.assertEqual([r.rid for r in self.table.info(handle).current()], [gpu])

    def test_cancel_before_submit_is_immediate(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.CPU))
        target = self.table.transfer(tid).target
        self.assertTrue(self.table.cancel(tid))
        self.assertIs(self.state(handle, target), S.CANCELLED)
        self.drain_reclaimable()
        with self.assertRaises(UnknownTransferError):
            self.table.submitted(tid)

    def test_submitted_io_is_not_assumed_cancellable(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.CPU))
        target = self.table.transfer(tid).target
        self.table.submitted(tid)
        self.assertFalse(self.table.cancel(tid))
        self.assertIs(self.table.transfer(tid).state, TS.CANCEL_REQUESTED)
        self.assertEqual(self.table.reclaimable(), [])  # the I/O may still write into it
        result = self.table.complete(tid, ok=True)
        self.assertIs(result.state, TS.CANCELLED)
        self.assertIs(self.state(handle, target), S.CANCELLED)
        self.assertIs(self.state(handle, gpu), S.READY)  # the move did not happen
        self.drain_reclaimable()

    def test_cancel_between_complete_and_publish(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, **self.place(Tier.CPU))
        self.table.submitted(tid)
        self.table.complete(tid, publish=False)
        self.assertTrue(self.table.cancel(tid))
        self.assertEqual(len(self.drain_reclaimable()), 1)

    def test_stale_version_is_discarded(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, **self.place(Tier.SSD))
        self.table.submitted(tid)
        with self.assertRaises(BusyError):  # the source is being transferred
            self.table.modify(handle, gpu)
        # Bring an empty CPU replica up to date, then modify the data there.
        cpu = self.table.add_replica(handle, **self.place(Tier.CPU))
        ext = self.table.begin_extend(handle, gpu, cpu)
        self.table.submitted(ext)
        self.table.complete(ext)
        self.table.modify(handle, cpu)  # bumps the version; GPU replica becomes stale
        self.assertIs(self.state(handle, gpu), S.RETIRING)
        result = self.table.complete(tid)
        self.assertEqual((result.state, result.reason), (TS.DISCARDED, "stale_version"))
        self.assertIs(self.state(handle, result.target), S.FAILED)
        reasons = {item.rid: item.reason for item in self.drain_reclaimable()}
        self.assertEqual(reasons, {gpu: "stale_version", result.target: "stale_version"})
        self.assertEqual([r.rid for r in self.table.info(handle).current()], [cpu])

    def test_staleness_rechecked_at_publish(self):
        handle, gpu = self.filled()
        cpu = self.table.add_replica(handle, **self.place(Tier.CPU))
        ext = self.table.begin_extend(handle, gpu, cpu)
        self.table.submitted(ext)
        self.table.complete(ext)
        tid = self.table.begin_copy(handle, cpu, **self.place(Tier.SSD))
        self.table.submitted(tid)
        self.table.complete(tid, publish=False)
        self.table.modify(handle, gpu)
        self.assertIs(self.table.publish(tid).state, TS.DISCARDED)
        self.drain_reclaimable()

    def test_duplicate_and_out_of_order_events_are_refused(self):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, **self.place(Tier.CPU))
        with self.assertRaises(InvalidTransitionError):
            self.table.complete(tid)  # never submitted
        with self.assertRaises(InvalidTransitionError):
            self.table.publish(tid)
        self.table.submitted(tid)
        with self.assertRaises(InvalidTransitionError):
            self.table.submitted(tid)
        self.table.complete(tid)
        with self.assertRaises(UnknownTransferError):
            self.table.complete(tid)
        with self.assertRaises(UnknownTransferError):
            self.table.cancel(999)

    def test_reservation_must_hold_the_data(self):
        handle, gpu = self.filled()
        with self.assertRaises(BlockFullError):
            self.table.begin_copy(handle, gpu, tier=Tier.CPU, owner=Owner.STORAGE_CPU_POOL,
                                  reservation=self.res(FULL - 1))
        with self.assertRaises(OwnershipError):
            self.table.begin_copy(handle, gpu, tier=Tier.SSD, owner=Owner.STORAGE_CPU_POOL,
                                  reservation=self.res())

    def test_released_exactly_once(self):
        handle, gpu = self.filled()
        self.migrate(handle, gpu, Tier.CPU)
        (item,) = self.table.reclaimable()
        self.table.released(item.block, item.rid)
        with self.assertRaises(LifecycleError):
            self.table.released(item.block, item.rid)
        handle2, gpu2 = self.filled()
        with self.assertRaises(LifecycleError):  # READY is not reclaimable
            self.table.released(handle2, gpu2)

    def test_transition_table_has_no_way_back(self):
        self.assertEqual(TRANSITIONS[S.READY], {S.RETIRING})
        for state in RECLAIMABLE_STATES:
            self.assertEqual(TRANSITIONS[state], frozenset())
        for state, targets in TRANSITIONS.items():
            self.assertNotIn(S.RESERVED, targets, state)


class Protection(LifecycleTest):
    def test_readers_delay_reclaim(self):
        handle, gpu = self.filled()
        self.table.seal(handle, "k")
        self.table.release(handle)
        lease = self.table.acquire_read(handle, gpu)
        self.table.retire(handle, gpu)  # evicts the cached block
        self.assertIsNone(self.table.lookup("k"))
        self.assertEqual(self.table.reclaimable(), [])
        self.table.release_read(lease)
        with self.assertRaises(LifecycleError):
            self.table.release_read(lease)
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(handle))

    def test_pins(self):
        handle, gpu = self.filled()
        cpu = self.migrate(handle, gpu, Tier.CPU, move=False).target
        self.table.pin(handle, gpu)
        with self.assertRaises(BusyError):
            self.table.retire(handle, gpu)
        with self.assertRaises(BusyError):
            self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.SSD))
        with self.assertRaises(BusyError):  # cannot drop the last reference while pinned
            self.table.release(handle)
        with self.assertRaises(BusyError):  # modify would make the pinned copy stale
            self.table.modify(handle, cpu)
        self.table.unpin(handle, gpu)
        with self.assertRaises(LifecycleError):
            self.table.unpin(handle, gpu)
        self.table.retire(handle, gpu)
        with self.assertRaises(LifecycleError):  # not readable any more
            self.table.pin(handle, gpu)
        self.drain_reclaimable()

    def test_moving_replica_cannot_be_pinned_written_or_retired(self):
        handle, gpu = self.filled(tokens=8)
        tid = self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.CPU))
        for call in (lambda: self.table.pin(handle, gpu), lambda: self.table.append(handle, gpu, 1),
                     lambda: self.table.retire(handle, gpu)):
            with self.assertRaises(BusyError):
                call()
        self.table.cancel(tid)
        self.table.append(handle, gpu, 1)
        self.drain_reclaimable()

    def test_last_current_copy_of_a_referenced_block_is_kept(self):
        handle, gpu = self.filled()
        with self.assertRaises(DataLossError):
            self.table.retire(handle, gpu)
        cpu = self.migrate(handle, gpu, Tier.CPU, move=False).target
        self.table.retire(handle, gpu)
        with self.assertRaises(DataLossError):
            self.table.retire(handle, cpu)
        self.drain_reclaimable()


class WritingAndSharing(LifecycleTest):
    def test_append_makes_other_replicas_lag(self):
        handle, gpu = self.filled(tokens=4)
        cpu = self.migrate(handle, gpu, Tier.CPU, move=False).target
        lease = self.table.acquire_read(handle, gpu)  # appends do not disturb readers
        self.table.append(handle, gpu, 4)
        info = self.table.info(handle)
        self.assertEqual((info.token_end, info.version), (8, 0))
        replicas = {r.rid: r for r in info.replicas}
        self.assertEqual(replicas[cpu].token_end, 4)
        self.assertEqual([r.rid for r in info.current()], [gpu])
        self.table.acquire_read(handle, cpu, upto=4)  # the lagging copy is a valid prefix
        with self.assertRaises(LifecycleError):
            self.table.acquire_read(handle, cpu)
        with self.assertRaises(LifecycleError):
            self.table.append(handle, cpu, 1)  # only a current replica takes appends
        self.table.release_read(lease)

    def test_append_limits(self):
        handle, gpu = self.filled(tokens=15)
        with self.assertRaises(BlockFullError):
            self.table.append(handle, gpu, 2)
        with self.assertRaises(ValueError):
            self.table.append(handle, gpu, 0)
        small = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        rid = self.table.add_replica(small, tier=Tier.CPU, owner=Owner.STORAGE_CPU_POOL,
                                     reservation=self.res(4 * BPT))
        self.table.append(small, rid, 4)
        with self.assertRaises(BlockFullError):  # the allocation, not the block, is full
            self.table.append(small, rid, 1)

    def test_incremental_write_back_copies_only_new_tokens(self):
        handle, gpu = self.filled(tokens=6)
        cpu = self.table.add_replica(handle, **self.place(Tier.CPU))
        first = self.table.begin_extend(handle, gpu, cpu)
        self.assertEqual((self.table.transfer(first).token_start, self.table.transfer(first).token_end), (0, 6))
        self.table.submitted(first)
        self.table.complete(first)
        self.table.append(handle, gpu, 3)
        lease = self.table.acquire_read(handle, cpu, upto=6)  # old tokens stay readable meanwhile
        second = self.table.begin_extend(handle, gpu, cpu)
        transfer = self.table.transfer(second)
        self.assertEqual((transfer.kind, transfer.token_start, transfer.token_end, transfer.nbytes),
                         (TransferKind.EXTEND, 6, 9, 3 * BPT))
        with self.assertRaises(BusyError):
            self.table.begin_extend(handle, gpu, cpu)
        self.table.submitted(second)
        self.table.complete(second)
        self.table.release_read(lease)
        self.assertEqual({r.rid for r in self.table.info(handle).current()}, {gpu, cpu})
        with self.assertRaises(LifecycleError):  # nothing left to copy
            self.table.begin_extend(handle, gpu, cpu)

    def test_failed_extend_keeps_the_old_prefix(self):
        handle, gpu = self.filled(tokens=6)
        cpu = self.table.add_replica(handle, **self.place(Tier.CPU))
        tid = self.table.begin_extend(handle, gpu, cpu)
        self.table.submitted(tid)
        self.assertIs(self.table.complete(tid, ok=False).state, TS.FAILED)
        replicas = {r.rid: r for r in self.table.info(handle).replicas}
        self.assertEqual((replicas[cpu].state, replicas[cpu].token_end), (S.READY, 0))
        self.assertEqual(self.table.reclaimable(), [])

    def test_extend_discarded_when_data_changes(self):
        handle, gpu = self.filled(tokens=6)
        ssd = self.migrate(handle, gpu, Tier.SSD, move=False).target
        cpu = self.table.add_replica(handle, **self.place(Tier.CPU))
        tid = self.table.begin_extend(handle, gpu, cpu)
        self.table.submitted(tid)
        self.table.modify(handle, ssd)  # GPU (the source) and CPU (the target) become stale
        self.assertEqual(self.table.reclaimable(), [])  # both still busy with the write
        self.assertIs(self.table.complete(tid).state, TS.DISCARDED)
        self.assertEqual({item.rid for item in self.drain_reclaimable()}, {gpu, cpu})
        self.assertEqual([r.rid for r in self.table.info(handle).current()], [ssd])

    def test_shared_block_needs_copy_on_write(self):
        handle, gpu = self.filled(tokens=8)
        self.table.retain(handle)  # a second sequence shares the partial block
        with self.assertRaises(SharedBlockError):
            self.table.append(handle, gpu, 1)
        with self.assertRaises(SharedBlockError):
            self.table.modify(handle, gpu)
        private, tid = self.table.cow(handle, gpu, **self.place(Tier.GPU))
        self.assertEqual(self.table.info(handle).refs, 1)
        info = self.table.info(private)
        self.assertEqual((info.refs, info.cow_of, info.token_end, info.sealed), (1, handle, 8, False))
        with self.assertRaises(LifecycleError):  # not writable until the copy is published
            self.table.append(private, self.table.transfer(tid).target, 1)
        self.table.submitted(tid)
        copy = self.table.complete(tid).target
        self.table.append(private, copy, 2)
        self.table.append(handle, gpu, 1)  # the original is exclusive again
        self.assertEqual((self.table.info(private).token_end, self.table.info(handle).token_end), (10, 9))

    def test_cow_of_a_sealed_block_and_last_reference(self):
        handle, gpu = self.filled()
        self.table.seal(handle, "k")
        with self.assertRaises(SharedBlockError):
            self.table.modify(handle, gpu)
        private, tid = self.table.cow(handle, gpu, **self.place(Tier.CPU))
        self.assertEqual(self.table.info(handle).refs, 0)  # cached, still indexed
        self.assertEqual(self.table.lookup("k"), handle)
        self.table.retire(handle, gpu)  # evicting the source does not break the copy
        self.assertEqual(self.table.reclaimable(), [])
        self.table.submitted(tid)
        self.assertIs(self.table.complete(tid).state, TS.PUBLISHED)
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(handle))
        self.assertTrue(self.table.info(private).current())

    def test_unshared_block_is_written_in_place(self):
        handle, gpu = self.filled(tokens=8)
        with self.assertRaises(LifecycleError):
            self.table.cow(handle, gpu, **self.place(Tier.GPU))


class PrefixIndex(LifecycleTest):
    def chain(self, hashes):
        handles, parent = [], None
        for i, key in enumerate(prefix_keys(hashes, NS)):
            handle = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT,
                                       token_start=16 * i, parent=parent)
            rid = self.table.add_replica(handle, **self.place(Tier.GPU))
            self.table.append(handle, rid, 16)
            self.assertEqual(self.table.seal(handle, key), handle)
            handles.append(handle)
            parent = handle
        return handles

    def test_lookup_stops_at_the_first_miss(self):
        handles = self.chain(["a", "b", "c"])
        keys = list(prefix_keys(["a", "b", "c"], NS))
        self.assertEqual(self.table.lookup_prefix(keys), handles)
        other = list(prefix_keys(["x", "b", "c"], NS))
        self.assertEqual(self.table.lookup_prefix(other), [])
        for handle in handles:
            self.table.release(handle)
        # Evict the middle block: the tail is no longer reachable as a prefix hit.
        (mid,) = self.table.info(handles[1]).current()
        self.table.retire(handles[1], mid.rid)
        self.assertEqual(self.table.lookup_prefix(keys), handles[:1])
        self.assertEqual(self.table.lookup(keys[2]), handles[2])
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(handles[1]))

    def test_seal_rules(self):
        handle, gpu = self.filled()
        self.table.seal(handle, "k")
        with self.assertRaises(LifecycleError):
            self.table.seal(handle, "k2")
        twin, _ = self.filled()
        self.assertEqual(self.table.seal(twin, "k"), handle)  # first block keeps the key
        self.assertFalse(self.table.info(twin).indexed)
        self.table.release(twin)  # an unindexed duplicate dies with its last reference
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(twin))
        empty = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        with self.assertRaises(LifecycleError):
            self.table.seal(empty, "e")  # nothing current to offer
        with self.assertRaises(ValueError):
            self.table.seal(handle, "")

    def test_cached_block_can_be_reused_after_release(self):
        (handle,) = self.chain(["a"])
        self.table.release(handle)
        self.assertEqual(self.table.info(handle).refs, 0)
        found = self.table.lookup(next(prefix_keys(["a"], NS)))
        self.table.retain(found)
        self.assertEqual(self.table.info(handle).refs, 1)


class FrameworkOwned(LifecycleTest):
    def test_core_only_observes_vllm_blocks(self):
        handle = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        with self.assertRaises(OwnershipError):
            self.table.add_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL, reservation=self.res())
        with self.assertRaises(OwnershipError):
            self.table.observe_replica(handle, tier=Tier.CPU, owner=Owner.STORAGE_CPU_POOL,
                                       location=1, allocated_bytes=FULL)
        with self.assertRaises(OwnershipError):
            self.table.observe_replica(handle, tier=Tier.CPU, owner=Owner.VLLM_BLOCK_POOL,
                                       location=1, allocated_bytes=FULL)
        gpu = self.table.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                         location=("block", 3, 0), allocated_bytes=FULL, refs=1)
        self.table.append(handle, gpu, 16)  # vLLM wrote the tokens; core records it
        self.table.observe_refs(handle, gpu, 0)
        for call in (lambda: self.table.pin(handle, gpu), lambda: self.table.acquire_read(handle, gpu),
                     lambda: self.table.retire(handle, gpu),
                     lambda: self.table.begin_copy(handle, gpu, move=True, **self.place(Tier.SSD))):
            with self.assertRaises(OwnershipError):
                call()
        # Offload to SSD reads vLLM memory (protected by vLLM's own references).
        tid = self.table.begin_copy(handle, gpu, **self.place(Tier.SSD))
        self.table.submitted(tid)
        ssd = self.table.complete(tid).target
        self.table.seal(handle, "k")
        self.table.release(handle)
        self.assertEqual(self.table.reclaimable(), [])  # vLLM's block is never listed
        self.table.observe_dropped(handle, gpu)
        self.assertEqual(self.table.lookup("k"), handle)  # SSD still holds it
        self.table.retire(handle, ssd)
        self.assertIsNone(self.table.lookup("k"))
        self.drain_reclaimable()
        self.assertFalse(self.table.is_live(handle))

    def test_framework_drop_during_a_read_is_never_published(self):
        handle = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        cpu = self.table.observe_replica(handle, tier=Tier.CPU, owner=Owner.VLLM_CPU_MANAGER,
                                         location=("slot", 7, 0), allocated_bytes=FULL)
        self.table.append(handle, cpu, 16)
        tid = self.table.begin_copy(handle, cpu, **self.place(Tier.SSD))
        self.table.submitted(tid)
        # vLLM reuses the slot while the SSD store still reads it: a fact, not refusable.
        self.table.observe_dropped(handle, cpu)
        (dropped,) = [r for r in self.table.info(handle).replicas if r.rid == cpu]
        self.assertEqual((dropped.state, dropped.reason), (S.RETIRING, "dropped_by_owner"))
        self.assertEqual(self.table.reclaimable(), [])  # never core's to free
        with self.assertRaises(LifecycleError):
            self.table.observe_dropped(handle, cpu)
        result = self.table.complete(tid)
        self.assertEqual((result.state, result.reason), (TS.DISCARDED, "source_dropped"))
        self.assertNotIn(cpu, [r.rid for r in self.table.info(handle).replicas])
        self.assertEqual({i.rid for i in self.drain_reclaimable()}, {result.target})
        self.table.release(handle)
        self.assertFalse(self.table.is_live(handle))

    def test_dropping_the_only_framework_copy_unindexes(self):
        handle = self.table.create(NS, capacity_tokens=16, bytes_per_token=BPT)
        gpu = self.table.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                         location=("block", 1, 0), allocated_bytes=FULL)
        self.table.append(handle, gpu, 16)
        self.table.seal(handle, "k")
        self.table.observe_dropped(handle, gpu)
        self.assertIsNone(self.table.lookup("k"))
        self.assertTrue(self.table.is_live(handle))  # still referenced
        self.table.release(handle)
        self.assertFalse(self.table.is_live(handle))
        with self.assertRaises(OwnershipError):
            self.table.observe_refs(*self.filled(), 1)


class BackendCompletions(LifecycleTest):
    def submitted_copy(self, op_id=11):
        handle, gpu = self.filled()
        tid = self.table.begin_copy(handle, gpu, **self.place(Tier.CPU))
        self.table.submitted(tid, op_id=op_id)
        return handle, tid

    def test_done_time_is_the_backend_time(self):
        handle, tid = self.submitted_copy()
        polled_at = self.table._clock.now  # the poll happens later than the I/O finished
        done = Completion(11, IoKind.WRITE, IoStatus.DONE, FULL, submit_time=0.5, done_time=0.75)
        result = self.table.complete_from(tid, done)
        self.assertEqual((result.state, result.done_at), (TS.PUBLISHED, 0.75))
        self.assertGreater(result.ready_at, polled_at)  # table clock: when it became visible
        handle, tid = self.submitted_copy()
        self.assertEqual(self.table.complete(tid, done_time=7.25, publish=False).done_at, 7.25)
        self.table.publish(tid)

    def test_backend_failure_and_cancellation_are_kept_apart(self):
        _, failed = self.submitted_copy()
        bad = Completion(11, IoKind.WRITE, IoStatus.FAILED, FULL, 0.0, 1.0, "short write")
        self.assertEqual((self.table.complete_from(failed, bad).state, ), (TS.FAILED,))
        _, withdrawn = self.submitted_copy()
        gone = Completion(11, IoKind.WRITE, IoStatus.CANCELLED, FULL, 0.0, 1.0)
        result = self.table.complete_from(withdrawn, gone)
        self.assertEqual((result.state, result.reason), (TS.CANCELLED, "cancelled_by_backend"))
        reasons = sorted(i.reason for i in self.drain_reclaimable())
        self.assertEqual(reasons, ["cancelled_by_backend", "short write"])

    def test_internal_cancellations_are_reported_once(self):
        handle, gpu = self.filled()
        reserved = self.table.begin_copy(handle, gpu, **self.place(Tier.CPU))
        inflight = self.table.begin_copy(handle, gpu, **self.place(Tier.SSD))
        self.table.submitted(inflight, op_id=42)
        self.assertEqual(self.table.take_cancel_requests(), [])
        self.table.release(handle)  # destroys the block: cancels both transfers
        (pending,) = self.table.take_cancel_requests()
        self.assertEqual((pending.tid, pending.op_id, pending.reason), (inflight, 42, "block_destroyed"))
        self.assertEqual(self.table.take_cancel_requests(), [])
        with self.assertRaises(UnknownTransferError):
            self.table.transfer(reserved)  # finished at once, nothing to tell a backend
        self.table.complete(inflight)
        self.drain_reclaimable()

    def test_usage_by_owner_separates_observed_space(self):
        handle, gpu = self.filled()
        observed = self.table.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                              location=("block", 0, 0), allocated_bytes=FULL)
        by_owner = self.table.usage_by_owner()
        self.assertEqual(set(by_owner), {(Tier.GPU, Owner.HF_LAYER_SLOTS), (Tier.GPU, Owner.VLLM_BLOCK_POOL)})
        self.assertEqual(by_owner[(Tier.GPU, Owner.VLLM_BLOCK_POOL)].allocated_bytes, FULL)
        self.assertEqual(self.table.usage()[Tier.GPU].allocated_bytes, 2 * FULL)
        self.table.observe_dropped(handle, observed)


class Destruction(LifecycleTest):
    def test_destroy_cancels_transfers_into_the_block(self):
        handle, gpu = self.filled()
        reserved = self.table.begin_copy(handle, gpu, **self.place(Tier.CPU))
        inflight = self.table.begin_copy(handle, gpu, **self.place(Tier.SSD))
        self.table.submitted(inflight)
        self.table.release(handle)
        with self.assertRaises(UnknownTransferError):
            self.table.transfer(reserved)
        self.assertIs(self.table.transfer(inflight).state, TS.CANCEL_REQUESTED)
        self.assertEqual({i.reason for i in self.table.reclaimable()}, {"block_destroyed"})
        self.drain_reclaimable()
        self.assertTrue(self.table.is_live(handle))  # the SSD write may still land
        self.assertIs(self.table.complete(inflight).state, TS.CANCELLED)
        self.assertEqual(len(self.drain_reclaimable()), 2)  # SSD target and the GPU source
        self.assertFalse(self.table.is_live(handle))

    def test_accounting_is_conserved(self):
        handle, gpu = self.filled(tokens=10)
        self.migrate(handle, gpu, Tier.CPU, move=False)
        usage = self.table.usage()
        self.assertEqual((usage[Tier.GPU].allocated_bytes, usage[Tier.GPU].valid_bytes), (FULL, 10 * BPT))
        self.assertEqual((usage[Tier.CPU].allocated_bytes, usage[Tier.CPU].replicas), (FULL, 1))
        self.table.release(handle)
        self.drain_reclaimable()
        self.assertEqual(sum(a.allocated_bytes for a in self.table.usage().values()), 0)
        self.assertEqual(len(self.freed), 2)
        self.assertEqual(len(self.table), 0)


class TransferUpdates(unittest.TestCase):
    def test_evolve_matches_dataclasses_replace(self):
        from dataclasses import replace

        from proj21_core.lifecycle import Transfer, _evolve
        t = Transfer(7, TransferKind.COPY, None, 1, None, 2, 0, 16, 4096, 0, 0, True,
                     TransferState.RESERVED, reserved_at=1.0)
        changes = dict(state=TransferState.SUBMITTED, op_id=3, submitted_at=2.0)
        self.assertEqual(_evolve(t, **changes), replace(t, **changes))
        self.assertEqual(_evolve(t), t)
        with self.assertRaises(TypeError):
            _evolve(t, nope=1)


if __name__ == "__main__":
    unittest.main()
