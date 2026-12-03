"""Unified logical allocation interface over the tier backends.

DEVELOPMENT.md section 3.1 asks for one logical interface covering
``allocate``, ``append``, ``lookup``, ``retain/release``, ``pin/unpin``,
``submit_migration`` and ``poll_completions``, with the caller, ownership,
failure semantics and release responsibility of each spelled out. This module
is that interface. It drives two things together:

* ``lifecycle.BlockTable`` -- core's records: logical blocks, replicas,
  references and the six-step migration state machine;
* one ``TierBackend`` per tier -- the physical space, owned by
  ``proj21_storage`` or an adapter (never by a framework: vLLM-owned space is
  only observed, see ``observe_replica``).

Ownership and release responsibility. The allocator is the only caller of
``reserve`` and ``release`` on its backends. Space is reserved by
``allocate``, ``add_replica`` and ``submit_migration``; it is released only
in the reclaim step, after ``BlockTable`` lists the replica reclaimable
(no reference needs it, no reader, no transfer in flight). Every public
call that can make space reclaimable ends by releasing it, so callers never
free physical space themselves.

Failure semantics.

* Not enough space is not an error: ``allocate``, ``add_replica`` and
  ``submit_migration`` return ``None`` and change nothing. The caller (a
  replacement policy) may evict and retry.
* A refused logical operation raises ``LifecycleError`` (or a subclass) and
  changes nothing.
* A backend that refuses a submission (for example an out-of-range I/O)
  raises; the reservation made for it is cancelled and released first.
* A completion the allocator did not submit, or a backend that refuses a
  release core considers safe, means the two sides disagree about ownership:
  ``AllocatorError`` is raised and the state must not be trusted.

Data paths. A copy needs at least one host-addressable side
(``AddressableTier``): the non-addressable side performs the operation (an
SSD writes from or reads into a view of the CPU reservation); when both are
addressable the target performs it. GPU <-> SSD therefore goes through the
CPU tier, as vLLM's GPU -> CPU primary -> SSD path does. Staging buffers and
I/O scheduling (``scheduling/``, ``aio.py``) sit above or below this layer.

Not thread-safe: one serial caller, completions obtained by polling.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from .identity import BlockHandle, CoreError, Namespace
from .lifecycle import (BlockTable, BusyError, LifecycleError, OwnershipError, ReadLease, TierAccount,
                        Transfer, TransferState)
from .metadata import BlockInfo, BlockMeta, Replica, ReplicaInfo, ReplicaState
from .tiers import AddressableTier, Completion, Owner, Reservation, Tier, TierBackend, UncertainSubmissionError, default_clock

__all__ = ["Allocator", "AllocatorError", "Placement"]


class AllocatorError(CoreError):
    """Core and a backend disagree; the state must not be trusted."""


@dataclass(frozen=True, slots=True)
class Placement:
    """Where one submitted operation runs: the backend's tier and its op id."""

    tier: Tier
    op_id: int


class Allocator:
    """The unified logical allocation interface (see the module docstring).

    ``backends`` maps each tier this allocator places data in to its backend.
    Callers: the replay/simulation drivers, ``proj21_hf`` (CPU master copies,
    write-back) and ``proj21_vllm`` (SSD tier, observed GPU/CPU blocks).
    """

    def __init__(self, backends: Mapping[Tier, TierBackend], *,
                 clock: Callable[[], float] = default_clock) -> None:
        for tier, backend in backends.items():
            if not isinstance(backend, TierBackend):
                raise TypeError(f"{backend!r} does not implement TierBackend")
            if backend.tier != tier:
                raise ValueError(f"backend for {tier.name} reports tier {backend.tier.name}")
            if backend.owner.framework_owned:
                raise ValueError(f"{backend.owner.value} space is framework-owned; core only observes it")
            if tier not in backend.owner.tiers:
                raise ValueError(f"{backend.owner.value} holds no {tier.name} resources")
        self.clock = clock  # the table's clock: transfer times and adapters' demand times
        self.table = BlockTable(clock=clock)
        self._backends: dict[Tier, TierBackend] = dict(backends)
        # runtime Protocol checks cost microseconds each; the backends never change
        self._addressable = {tier: isinstance(b, AddressableTier) for tier, b in self._backends.items()}
        self._ops: dict[Placement, int] = {}   # submitted operation -> transfer id
        self._placements: dict[int, Placement] = {}  # transfer id -> its operation
        self._backlog: deque[tuple[Tier, Completion]] = deque()  # polled, not yet applied

    # ------------------------------------------------------------------ blocks

    def allocate(self, namespace: Namespace, *, tier: Tier, capacity_tokens: int,
                 bytes_per_token: int, token_start: int = 0,
                 parent: BlockHandle | None = None) -> BlockHandle | None:
        """Create a block with room for ``capacity_tokens`` on ``tier``.

        The caller holds the one reference and must ``release`` it. The block
        starts empty; write KV into its replica (``view`` or the producing
        framework) and record it with ``append``. Returns ``None`` and changes
        nothing when ``tier`` has no room.
        """
        backend = self._backend(tier)
        if capacity_tokens <= 0 or bytes_per_token <= 0:
            raise ValueError("capacity_tokens and bytes_per_token must be positive")
        reservation = backend.reserve(capacity_tokens * bytes_per_token)
        if reservation is None:
            return None
        try:
            handle = self.table.create(namespace, capacity_tokens=capacity_tokens,
                                       bytes_per_token=bytes_per_token, token_start=token_start,
                                       parent=parent)
        except BaseException:
            backend.release(reservation)
            raise
        try:
            self.table.add_replica(handle, tier=tier, owner=backend.owner, reservation=reservation)
        except BaseException:
            self.table.release(handle)  # still empty: the block goes away at once
            backend.release(reservation)
            raise
        return handle

    def create_block(self, namespace: Namespace, *, capacity_tokens: int, bytes_per_token: int,
                     token_start: int = 0, parent: BlockHandle | None = None) -> BlockHandle:
        """A logical block without any space, for data a framework holds
        (mode A: record vLLM's copy with ``observe_replica``)."""
        return self.table.create(namespace, capacity_tokens=capacity_tokens,
                                 bytes_per_token=bytes_per_token, token_start=token_start,
                                 parent=parent)

    def add_replica(self, handle: BlockHandle, tier: Tier) -> int | None:
        """Reserve an empty full-capacity replica of ``handle`` on ``tier``
        (for example mode B's CPU master copy); fill it with
        ``submit_writeback``. Refused when ``tier`` already has a copy.
        Returns the replica id, or ``None`` when ``tier`` has no room."""
        backend = self._backend(tier)
        meta = self.table.record(handle)
        self._check_no_copy_on(meta, tier)
        reservation = backend.reserve(meta.capacity_tokens * meta.bytes_per_token)
        if reservation is None:
            return None
        try:
            return self.table.add_replica(handle, tier=tier, owner=backend.owner,
                                          reservation=reservation)
        except LifecycleError:
            backend.release(reservation)
            raise

    def append(self, handle: BlockHandle, n_tokens: int, *, tier: Tier) -> None:
        """Record ``n_tokens`` new tokens already written into the current
        replica on ``tier``. Other replicas keep their tokens and lag until a
        write-back. Raises ``SharedBlockError`` for a shared or sealed block
        (use ``cow``)."""
        self.table.append(handle, self._on_tier(self.table.record(handle), tier, "current").rid, n_tokens)

    def modify(self, handle: BlockHandle, *, tier: Tier) -> None:
        """Announce an in-place change of existing tokens in the current
        replica on ``tier``. Call it before overwriting: it refuses
        (``BusyError``) while that replica is read or transferred, and once it
        returns every other copy is stale and is reclaimed."""
        self.table.modify(handle, self._on_tier(self.table.record(handle), tier, "current").rid)
        self._settle()

    def cow(self, handle: BlockHandle, *, tier: Tier, source: Tier | None = None) -> tuple[BlockHandle, int] | None:
        """Copy-on-write: a private copy of a shared or sealed block on ``tier``.

        The caller's reference moves from ``handle`` to the returned block,
        which becomes writable once the returned transfer is published.
        Returns ``None`` (nothing changed) when ``tier`` has no room. If the
        backend refuses the copy, the private block is dropped and the
        reference returns to ``handle`` (unless that was the last reference
        of a sealed duplicate, which is then gone; ``lookup`` finds the
        indexed original).
        """
        meta = self.table.record(handle)
        src = self._pick_source(meta, tier, source, None)
        backend = self._backend(tier)
        reservation = backend.reserve(meta.capacity_tokens * meta.bytes_per_token)
        if reservation is None:
            return None
        try:
            new, tid = self.table.cow(handle, src.rid, tier=tier, owner=backend.owner,
                                      reservation=reservation)
        except LifecycleError:
            backend.release(reservation)
            raise
        try:
            self._start(tid, None)
        except BaseException:
            self.table.release(new)  # abandon the private copy
            if self.table.is_live(handle):
                try:
                    self.table.retain(handle)  # and give the caller its reference back
                except LifecycleError:
                    pass
            self._settle()
            raise
        self._settle()  # the original may have lost its last reference
        return new, tid

    def info(self, handle: BlockHandle) -> BlockInfo:
        return self.table.info(handle)

    def replicas(self, handle: BlockHandle, tier: Tier | None = None) -> tuple[ReplicaInfo, ...]:
        """``info(handle).replicas`` (on ``tier`` if given) without
        snapshotting the whole block: adapters call it once per block moved."""
        return self.table.replicas(handle, tier)

    def current(self, handle: BlockHandle, tier: Tier | None = None) -> tuple[ReplicaInfo, ...]:
        """``info(handle).current(tier)``, cheaper (see ``replicas``)."""
        return self.table.current(handle, tier)

    def token_range(self, handle: BlockHandle) -> tuple[int, int]:
        """The block's valid tokens ``(token_start, token_end)``."""
        return self.table.token_range(handle)

    def view(self, handle: BlockHandle, *, tier: Tier, token_start: int | None = None,
             token_end: int | None = None) -> memoryview:
        """Host view of tokens ``[token_start, token_end)`` of the replica on
        ``tier`` (an addressable backend), e.g. to write freshly produced KV
        before ``append``. Default: the whole capacity of the block.

        The view points into this replica's physical space and is valid only
        until the replica is reclaimed. A logical reference (``retain``) does
        not protect it: it keeps the block, not this copy, which can still be
        evicted while another current copy exists, moved by a migration or
        retired when superseded, and its space reused. Across any
        asynchronous step (an I/O, a GPU stream, a later poll) the caller
        must keep the replica itself until it stops using the view: hold a
        read lease (``acquire_read``; it also blocks ``modify``) or a pin
        (``pin``) on ``tier``, or run the copy as a registered in-flight
        transfer of this replica (``submit_migration``/``submit_writeback``).
        Never write tokens that other copies or transfers may hold: new
        tokens go past ``token_end`` before ``append``, in-place changes come
        after ``modify``."""
        meta = self.table.record(handle)
        replica = self._on_tier(meta, tier, "readable", managed=True)
        if not self._addressable.get(tier, False):
            self._backend(tier)  # raises when nothing places data in ``tier``
            raise AllocatorError(f"the {tier.name} backend is not host-addressable")
        backend = cast(AddressableTier, self._backends[tier])
        start = meta.token_start if token_start is None else token_start
        end = meta.token_start + meta.capacity_tokens if token_end is None else token_end
        if not meta.token_start <= start <= end <= meta.token_start + meta.capacity_tokens:
            raise ValueError(f"tokens [{start}, {end}) outside the block")
        return backend.view(_reservation(replica.location),
                            (start - meta.token_start) * meta.bytes_per_token,
                            (end - start) * meta.bytes_per_token)

    # ----------------------------------------------------- sharing and lookup

    def seal(self, handle: BlockHandle, prefix_key: str) -> BlockHandle:
        """Make the block immutable and findable by ``lookup``; returns the
        handle the key maps to (an earlier identical block wins)."""
        return self.table.seal(handle, prefix_key)

    def lookup(self, prefix_key: str) -> BlockHandle | None:
        """A cached block for the key, without a reference: ``retain`` it to use it."""
        return self.table.lookup(prefix_key)

    def lookup_prefix(self, keys: Iterable[str]) -> list[BlockHandle]:
        """Cached blocks of a prefix chain, truncated at the first miss."""
        return self.table.lookup_prefix(keys)

    def retain(self, handle: BlockHandle) -> None:
        """Take another logical reference; each one is released by its holder."""
        self.table.retain(handle)

    def release(self, handle: BlockHandle) -> None:
        """Drop a logical reference. Unindexed blocks are destroyed and their
        space is released as soon as nothing reads or transfers it."""
        self.table.release(handle)
        self._settle()

    def pin(self, handle: BlockHandle, tier: Tier) -> None:
        """Keep the readable replica on ``tier`` resident (needs a reference)."""
        self.table.pin(handle, self._on_tier(self.table.record(handle), tier, "readable", managed=True).rid)

    def unpin(self, handle: BlockHandle, tier: Tier) -> None:
        meta = self.table.record(handle)
        self.table.unpin(handle, self._on_tier(meta, tier, "pinned").rid)

    def acquire_read(self, handle: BlockHandle, tier: Tier, upto: int | None = None) -> ReadLease:
        """Lease the replica on ``tier`` for reading; it is not reclaimed or
        modified until ``release_read``."""
        meta = self.table.record(handle)
        end = meta.token_end if upto is None else upto
        replica = self._on_tier(meta, tier, "readable", managed=True)
        if replica.token_end < end:
            raise LifecycleError(f"the copy of {handle} on {tier.name} holds tokens up to "
                                 f"{replica.token_end}, not {end}")
        return self.table.acquire_read(handle, replica.rid, upto)

    def release_read(self, lease: ReadLease) -> None:
        self.table.release_read(lease)
        self._settle()

    def evict(self, handle: BlockHandle, tier: Tier) -> None:
        """Drop the copy on ``tier``. Refused for the last current copy of a
        referenced block; for an unreferenced cached block it evicts the block.
        The space is released once readers and transfers are done."""
        meta = self.table.record(handle)
        replica = self._on_tier(meta, tier, "readable", managed=True)
        self.table.retire(handle, replica.rid)
        self._settle()

    # -------------------------------------------------------------- migration

    def submit_migration(self, handle: BlockHandle, *, to: Tier, move: bool = True,
                         source: Tier | None = None, source_buffer: Any = None) -> int | None:
        """Copy (``move=False``) or move a block's data to ``to``.

        Steps 1-2 of a migration: reserve the target, record it, submit the
        I/O. The copy becomes readable when ``poll_completions`` sees the I/O
        finish (steps 3-4); a moved source is released after its readers are
        done (steps 5-6). ``source`` picks the source tier (default: the
        nearest tier with a current copy). A framework-owned source (mode A's
        vLLM CPU primary) is read from ``source_buffer``, which the adapter
        keeps valid until the transfer completes. It must support the buffer
        protocol (bytes, bytearray, memoryview, a NumPy array); a torch tensor
        does not, so pass ``tensor.numpy()`` for a CPU tensor or a view built
        with ``proj21_storage.cpu_pool.memoryview_at``.

        Each tier holds at most one copy: a tier that already has a readable
        copy (current or lagging) or one being filled is refused; bring a
        lagging copy up to date with ``submit_writeback``. Only an explicit
        ``source == to`` with ``move=True`` relocates the copy within its tier
        (for example to defragment).

        Returns the transfer id, or ``None`` with nothing changed when ``to``
        has no room.
        """
        meta = self.table.record(handle)
        src = self._pick_source(meta, to, source, source_buffer)
        if source == to and not move:
            raise LifecycleError("a copy within one tier relocates the data; pass move=True")
        self._check_no_copy_on(meta, to, relocating=source == to)
        backend = self._backend(to)
        reservation = backend.reserve(meta.capacity_tokens * meta.bytes_per_token)
        if reservation is None:
            return None
        try:
            tid = self.table.begin_copy(handle, src.rid, tier=to, owner=backend.owner,
                                        reservation=reservation, move=move)
        except LifecycleError:
            backend.release(reservation)
            raise
        self._start(tid, source_buffer)
        return tid

    def submit_writeback(self, handle: BlockHandle, *, to: Tier, source: Tier | None = None,
                         source_buffer: Any = None) -> int | None:
        """Incremental write-back: copy only the tokens the replica on ``to``
        is missing (mode B's B1). Its old tokens stay readable meanwhile.
        Needs an existing replica on ``to`` (``allocate`` or ``add_replica``).
        Returns the transfer id, or ``None`` when that replica is already
        current."""
        meta = self.table.record(handle)
        target = self._on_tier(meta, to, "readable", managed=True)
        if target.token_end == meta.token_end:
            return None
        src = self._pick_source(meta, to, source, source_buffer)
        tid = self.table.begin_extend(handle, src.rid, target.rid)
        self._start(tid, source_buffer)
        return tid

    def cancel_migration(self, tid: int) -> bool:
        """Cancel a transfer. True: finished now and its space released.
        False: the I/O was already submitted; the backend is asked to cancel
        it, and the transfer ends (never published) at a later poll."""
        finished = self.table.cancel(tid)
        self._settle()
        return finished

    def poll_completions(self) -> list[Transfer]:
        """Collect finished I/O from every backend and advance the matching
        transfers (verify, publish or discard), then release whatever became
        reclaimable. Returns the transfers that ended, in completion order.

        Completions are taken from all backends before any is applied. If
        applying one raises (a bug: the state is then suspect), the ones not
        yet applied stay queued and the next call applies them first, so no
        transfer is left waiting for a completion its backend already gave.
        Each backend's poll runs whatever I/O it executes synchronously
        (P1's ``SsdBackend``); budgeting that is the I/O scheduler's job.
        """
        ended: list[Transfer] = []
        strays = []
        for tier, backend in self._backends.items():
            self._backlog.extend((tier, completion) for completion in backend.poll_completions())
        while self._backlog:
            tier, completion = self._backlog.popleft()
            placement = Placement(tier, completion.op_id)
            tid = self._ops.pop(placement, None)
            if tid is None:
                strays.append(placement)
                continue
            del self._placements[tid]
            ended.append(self.table.complete_from(tid, completion))
        self._settle()
        if strays:
            raise AllocatorError(f"completions for operations the allocator did not submit: {strays}")
        return ended

    def backend(self, tier: Tier) -> TierBackend:
        """The backend placing data in ``tier`` (``AllocatorError`` if none).
        Adapters use it to reach memory their own backend owns; they never
        reserve or release through it."""
        return self._backend(tier)

    def placement(self, tid: int) -> Placement | None:
        """The backend operation running for transfer ``tid``, if submitted."""
        return self._placements.get(tid)

    # ------------------------------------------------- framework observations

    def observe_replica(self, handle: BlockHandle, *, tier: Tier, owner: Owner, location: Hashable,
                        allocated_bytes: int, token_end: int | None = None,
                        refs: int | None = None) -> int:
        """Record a copy a framework owns (vLLM GPU block, CPU primary slot)."""
        return self.table.observe_replica(handle, tier=tier, owner=owner, location=location,
                                          allocated_bytes=allocated_bytes, token_end=token_end,
                                          refs=refs)

    def observe_dropped(self, handle: BlockHandle, rid: int) -> None:
        """The framework freed or reused that copy's space."""
        self.table.observe_dropped(handle, rid)
        self._settle()

    # ------------------------------------------------------------- accounting

    def usage(self) -> dict[Tier, TierAccount]:
        return self.table.usage()

    def check_invariants(self) -> None:
        """Table invariants, plus: every backend's allocated bytes equal what the
        table records for it, and submitted operations match active transfers."""
        self.table.check_invariants()
        recorded = self.table.usage_by_owner()
        for tier, backend in self._backends.items():
            account = recorded.get((tier, backend.owner))
            mine = account.allocated_bytes if account else 0
            theirs = backend.usage().allocated_bytes
            if mine != theirs:
                raise AllocatorError(f"{tier.name}: table records {mine} allocated bytes, "
                                     f"backend reports {theirs}")
        submitted = {t.tid for t in self.table.transfers()
                     if t.state in (TransferState.SUBMITTED, TransferState.CANCEL_REQUESTED)}
        if submitted != set(self._placements) or len(self._ops) != len(self._placements):
            raise AllocatorError("submitted operations and active transfers disagree")

    # --------------------------------------------------------------- internals

    def _backend(self, tier: Tier) -> TierBackend:
        backend = self._backends.get(tier)
        if backend is None:
            raise AllocatorError(f"no backend places data in {tier.name}")
        return backend

    @staticmethod
    def _on_tier(meta: BlockMeta, tier: Tier, want: str, *, managed: bool = False) -> Replica:
        """Resolve ``tier`` to one replica: ``want`` is "current" (all tokens),
        "readable" (current data version, possibly lagging) or "pinned".
        Core-managed copies come first, then lower replica ids; ``managed``
        excludes framework-owned ones."""
        def accept(r: Replica) -> bool:
            if want == "pinned":
                return r.pins > 0
            ok = r.state is ReplicaState.READY and r.version == meta.version
            return ok and (want == "readable" or r.token_end == meta.token_end)

        found = sorted((r for r in meta.replicas.values() if r.tier == tier and accept(r)),
                       key=lambda r: (r.framework_owned, r.rid))
        if found and managed and found[0].framework_owned:
            raise OwnershipError(f"the {want} copy of {meta.handle} on {tier.name} belongs to "
                                 f"{found[0].owner.value}; core only observes it")
        if not found:
            raise LifecycleError(f"{meta.handle} has no {want} copy on {tier.name}")
        return found[0]

    @staticmethod
    def _check_no_copy_on(meta: BlockMeta, tier: Tier, *, relocating: bool = False) -> None:
        """One copy per tier: refuse a tier with a readable copy (unless that
        copy is being relocated) or with a copy being filled."""
        for r in meta.replicas.values():
            if r.tier != tier:
                continue
            if r.state in (ReplicaState.RESERVED, ReplicaState.INFLIGHT, ReplicaState.COMPLETED):
                raise BusyError(f"{meta.handle} is already being copied to {tier.name}")
            if r.state is ReplicaState.READY and r.version == meta.version and not relocating:
                raise LifecycleError(f"{meta.handle} already has a copy on {tier.name}")

    def _pick_source(self, meta: BlockMeta, target: Tier, source: Tier | None,
                     source_buffer: Any) -> Replica:
        """The current replica to copy from, on ``source`` if given, else the
        one nearest to ``target`` (ties go to the faster tier). A framework-owned
        copy is used exactly when the caller passes ``source_buffer``, and the
        path to ``target`` must have a host-addressable side."""
        if source is None:
            candidates = [r for r in meta.current_replicas() if r.tier != target]
        else:
            candidates = [r for r in meta.current_replicas(source)]
        candidates = [r for r in candidates
                      if r.framework_owned == (source_buffer is not None)
                      and self._reachable(r, target)]
        if not candidates:
            where = source.name if source is not None else "another tier"
            kind = "framework-owned" if source_buffer is not None else "core-managed"
            raise LifecycleError(f"{meta.handle} has no current {kind} replica on {where} "
                                 f"that can be copied to {target.name}")
        return min(candidates, key=lambda r: (abs(r.tier - target), r.tier, r.rid))

    def _reachable(self, replica: Replica, target: Tier) -> bool:
        if replica.framework_owned:
            return True  # the adapter hands over a host buffer
        if replica.tier not in self._backends:
            return False
        if self._addressable[replica.tier]:
            return True
        self._backend(target)  # raises when nothing places data in ``target``
        return self._addressable[target]

    def _start(self, tid: int, source_buffer: Any) -> None:
        """Step 2: submit the I/O of a recorded transfer. If the backend refuses,
        the transfer is cancelled and its target space released before the
        error propagates."""
        started = self.clock()
        try:
            placement = self._submit(self.table.transfer(tid), source_buffer)
        except UncertainSubmissionError as error:
            # Unlike a refused submission, DMA might still read or write these
            # reservations. Keep the logical source lease and target in flight.
            self._track_submission(tid, Placement(error.tier, error.op_id), started)
            raise
        except BaseException:
            self.table.cancel(tid, "submit_refused")
            self._settle()
            raise
        self._track_submission(tid, placement, started)

    def _track_submission(self, tid: int, placement: Placement, started: float) -> None:
        self.table.submitted(tid, placement.op_id, at=started)
        self._ops[placement] = tid
        self._placements[tid] = placement

    def _submit(self, transfer: Transfer, source_buffer: Any) -> Placement:
        meta = self.table.record(transfer.block)
        source_meta = meta if transfer.source_block == transfer.block else self.table.record(transfer.source_block)
        src = source_meta.replicas[transfer.source]
        dst = meta.replicas[transfer.target]
        offset = (transfer.token_start - meta.token_start) * meta.bytes_per_token
        nbytes = transfer.nbytes
        dst_backend = self._backend(dst.tier)
        dst_res = _reservation(dst.location)
        if src.framework_owned:
            if source_buffer is None:
                raise AllocatorError(f"{src.owner.value} data must be passed as source_buffer")
            data = memoryview(source_buffer).cast("B")
            if data.nbytes < offset + nbytes:
                raise ValueError("source_buffer is shorter than the data to copy")
            op = dst_backend.submit_write(dst_res, data[offset:offset + nbytes], offset)
            return Placement(dst.tier, op)
        src_backend = self._backend(src.tier)
        src_res = _reservation(src.location)
        if self._addressable[dst.tier] and not self._addressable[src.tier]:
            op = src_backend.submit_read(src_res, cast(AddressableTier, dst_backend).view(dst_res, offset, nbytes),
                                         offset, nbytes)
            return Placement(src.tier, op)
        if self._addressable[src.tier]:
            op = dst_backend.submit_write(dst_res, cast(AddressableTier, src_backend).view(src_res, offset, nbytes),
                                          offset)
            return Placement(dst.tier, op)
        raise AllocatorError(f"no direct path {src.tier.name} -> {dst.tier.name}: "
                             "neither side is host-addressable; go through the CPU tier")

    def _settle(self) -> None:
        """Forward cancellations to backends and release reclaimable space."""
        for transfer in self.table.take_cancel_requests():
            placement = self._placements.get(transfer.tid)
            if placement is not None:
                self._backends[placement.tier].cancel(placement.op_id)
        for item in self.table.reclaimable():
            backend = self._backend(item.tier)
            if backend.owner is not item.owner:
                raise AllocatorError(f"replica {item.rid} belongs to {item.owner.value}, "
                                     f"not to the {item.tier.name} backend")
            try:
                backend.release(_reservation(item.location))
            except CoreError as error:
                raise AllocatorError(f"{item.tier.name} backend refused to release "
                                     f"replica {item.rid}: {error}") from error
            self.table.released(item.block, item.rid)


def _reservation(location: Hashable) -> Reservation:
    """A core-managed replica's location is the reservation its backend issued."""
    if not isinstance(location, Reservation):
        raise AllocatorError(f"{location!r} is not a backend reservation")
    return location
