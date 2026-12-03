"""Replica state machine, references, copy-on-write and migration transactions.

DEVELOPMENT.md section 3.2. Every migration goes through six steps:

1. reserve   -- ``begin_copy`` / ``begin_extend`` record target space the
               owner already reserved (``RESERVED``);
2. submit    -- ``submitted`` once the backend accepted the I/O (``INFLIGHT``);
3. complete  -- ``complete`` checks the outcome and that neither data version
               changed meanwhile (``COMPLETED``; else ``FAILED``/``CANCELLED``);
4. publish   -- ``publish`` makes the copy readable (``READY``) and, for a
               move, retires the source;
5. drain     -- a retired replica stays ``RETIRING`` until its readers and
               in-flight operations are gone, then becomes ``RECLAIMABLE``;
6. reclaim   -- ``reclaimable`` lists what the owners may free; the caller
               frees it through the owner and reports ``released``.

``BlockTable`` is bookkeeping only: it never calls a backend. The unified
allocator (``allocator.py``) drives backends and this table together.

Rules enforced here:

* Every check happens before any mutation, so a raised ``LifecycleError``
  leaves the table unchanged. An ``InvariantError`` from
  ``check_invariants`` means the state is unknown and must not be used.
* Core never reclaims what it does not own: framework-owned replicas (vLLM
  BlockPool, vLLM CPU manager) are only observed (``observe_replica`` /
  ``observe_dropped``) and never pinned, leased, moved or listed reclaimable.
  They are never the target of a core transfer either, since a failed or
  cancelled target would have to be freed by core. A load into framework
  memory (mode A: SSD -> vLLM CPU primary) holds a read lease on the source
  while the I/O runs and is recorded with ``observe_replica`` once the
  framework reports it finished.
* A pin belongs to a holder of a logical reference: pinning needs ``refs >
  0`` and the last reference cannot be released while a replica is pinned,
  so no unreferenced block can stay pinned (section 4.2: no long-lived pins).
* Nothing in use is overwritten or reclaimed early: read leases, pins and
  in-flight transfers keep a replica; ``modify`` refuses a replica that is
  read or transferred; shared or sealed blocks are written via ``cow``.
* Submitted I/O is not assumed cancellable: ``cancel`` on a submitted
  transfer only records the request, and the target space stays unreclaimable
  until the backend reports the operation finished.
* A completion that arrives after the data changed (stale version), after
  its block was destroyed, or after the framework reused the framework-owned
  source it was reading is discarded; it only cleans up its own target.
* Times: ``submit`` is when the submission started (``submitted(at=...)``),
  ``done`` the backend's completion time (``complete_from`` /
  ``done_time``), not the moment core polled it; ``ready`` is when core
  published (ARCHITECTURE section 5).

Not thread-safe: call it from one serial path (the scheduler callback or the
main loop) and feed it completions obtained by polling.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Iterator
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any
import itertools

from .identity import BlockHandle, CoreError, HandleTable, Namespace
from .metadata import (
    BlockInfo, BlockMeta, InvariantError, Replica, ReplicaInfo, ReplicaState,
)
from .tiers import Completion, IoStatus, Owner, Reservation, Tier, default_clock

__all__ = [
    "TRANSITIONS", "LifecycleError", "InvalidTransitionError", "BusyError", "SharedBlockError",
    "DataLossError", "BlockFullError", "OwnershipError", "UnknownTransferError",
    "TransferKind", "TransferState", "Transfer", "ReadLease", "ReclaimItem", "TierAccount",
    "BlockTable", "ReplicaState",
]

S = ReplicaState

#: Allowed replica state changes. Reclaimable states are left only through
#: ``released`` (the record is dropped); a framework-owned replica is only ever
#: READY and leaves through ``observe_dropped``.
TRANSITIONS: dict[ReplicaState, frozenset[ReplicaState]] = {
    S.RESERVED: frozenset({S.INFLIGHT, S.CANCELLED}),
    S.INFLIGHT: frozenset({S.COMPLETED, S.FAILED, S.CANCELLED}),
    S.COMPLETED: frozenset({S.READY, S.FAILED, S.CANCELLED}),
    S.READY: frozenset({S.RETIRING}),
    S.RETIRING: frozenset({S.RECLAIMABLE}),
    S.RECLAIMABLE: frozenset(),
    S.FAILED: frozenset(),
    S.CANCELLED: frozenset(),
}


class LifecycleError(CoreError):
    """An operation was refused; the table is unchanged."""


class InvalidTransitionError(LifecycleError):
    pass


class BusyError(LifecycleError):
    """The replica is pinned, read, transferred or being moved."""


class SharedBlockError(LifecycleError):
    """The block is shared or sealed; write through ``cow`` instead."""


class DataLossError(LifecycleError):
    """Would drop the last current copy of a block that is still referenced."""


class BlockFullError(LifecycleError):
    """The block or the replica's allocation cannot hold more tokens."""


class OwnershipError(LifecycleError):
    """Core may only observe this resource, or only its framework may report it."""


class UnknownTransferError(LifecycleError, LookupError):
    """No such active transfer: unknown, duplicated or already finished."""


class TransferKind(Enum):
    COPY = "copy"      # into new target space; covers [token_start, token_end)
    EXTEND = "extend"  # appends missing tokens to an existing lagging replica


class TransferState(Enum):
    RESERVED = "reserved"
    SUBMITTED = "submitted"
    CANCEL_REQUESTED = "cancel_requested"
    COMPLETED = "completed"
    PUBLISHED = "published"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DISCARDED = "discarded"  # finished, but the data changed meanwhile


ACTIVE_TRANSFER_STATES = frozenset({
    TransferState.RESERVED, TransferState.SUBMITTED, TransferState.CANCEL_REQUESTED,
    TransferState.COMPLETED,
})

# State of a COPY target while its transfer is active.
_COPY_TARGET_STATE = {
    TransferState.RESERVED: S.RESERVED,
    TransferState.SUBMITTED: S.INFLIGHT,
    TransferState.CANCEL_REQUESTED: S.INFLIGHT,
    TransferState.COMPLETED: S.COMPLETED,
}


@dataclass(frozen=True, slots=True)
class Transfer:
    """A migration, copy-on-write copy or incremental write-back.

    ``block``/``target`` receive tokens ``[token_start, token_end)`` read from
    ``source_block``/``source`` (different blocks only for copy-on-write).
    ``source_version`` and ``target_version`` are the data versions when the
    transfer was planned; ``complete`` and ``publish`` re-check both. Times
    follow the table clock: reserved, submitted, done, ready.
    """

    tid: int
    kind: TransferKind
    block: BlockHandle
    target: int
    source_block: BlockHandle
    source: int
    token_start: int
    token_end: int
    nbytes: int
    source_version: int
    target_version: int
    move: bool
    state: TransferState
    op_id: int | None = None
    reserved_at: float | None = None
    submitted_at: float | None = None
    done_at: float | None = None
    ready_at: float | None = None
    reason: str | None = None


_TRANSFER_FIELDS = tuple(f.name for f in fields(Transfer))
_TRANSFER_FIELD_SET = frozenset(_TRANSFER_FIELDS)


def _evolve(transfer: Transfer, **changes: Any) -> Transfer:
    """``dataclasses.replace`` for ``Transfer``, without its per-call field
    introspection (a transfer is updated four times on its way to publication,
    once per block moved, so this sits on mode B's per-block host cost)."""
    if not changes.keys() <= _TRANSFER_FIELD_SET:
        raise TypeError(f"Transfer has no field {sorted(changes.keys() - _TRANSFER_FIELD_SET)}")
    return Transfer(*[changes[name] if name in changes else getattr(transfer, name)
                      for name in _TRANSFER_FIELDS])


@dataclass(frozen=True, slots=True)
class ReadLease:
    lease_id: int
    block: BlockHandle
    rid: int


@dataclass(frozen=True, slots=True)
class ReclaimItem:
    """A replica whose owner may now free ``location``; report ``released`` after."""

    block: BlockHandle
    rid: int
    tier: Tier
    owner: Owner
    location: Hashable
    allocated_bytes: int
    state: ReplicaState
    reason: str | None


@dataclass(frozen=True, slots=True)
class TierAccount:
    """Bytes recorded in one tier: every replica record still present, and the
    valid KV bytes of readable (READY, current-version) replicas."""

    allocated_bytes: int
    valid_bytes: int
    replicas: int


class BlockTable:
    """Authoritative table of logical blocks, replicas, references and transfers."""

    def __init__(self, clock: Callable[[], float] = default_clock) -> None:
        self._clock = clock
        self._blocks: HandleTable[BlockMeta] = HandleTable()
        self._index: dict[str, BlockHandle] = {}
        self._transfers: dict[int, Transfer] = {}
        self._leases: dict[int, ReadLease] = {}
        self._reclaim: dict[int, BlockHandle] = {}
        self._allocated: dict[Tier, int] = {tier: 0 for tier in Tier}
        self._rids = itertools.count(1)
        self._tids = itertools.count(1)
        self._lease_ids = itertools.count(1)
        self._cancel_requests: list[int] = []

    # ------------------------------------------------------------------ blocks

    def create(self, namespace: Namespace, *, capacity_tokens: int, bytes_per_token: int,
               token_start: int = 0, parent: BlockHandle | None = None) -> BlockHandle:
        """A new empty, unsealed block with one reference held by the caller.

        A ``parent`` (previous block of the same prefix chain) must be live, in
        the same namespace and full, and this block starts where it ends.
        """
        if capacity_tokens <= 0 or bytes_per_token <= 0 or token_start < 0:
            raise ValueError("capacity_tokens and bytes_per_token must be positive, token_start >= 0")
        if parent is not None:
            up = self._block(parent)
            if up.namespace != namespace:
                raise LifecycleError(f"parent {parent} is in another namespace")
            if up.valid_tokens != up.capacity_tokens:
                raise LifecycleError(f"parent {parent} is not full")
            if token_start != up.token_end:
                raise LifecycleError(f"block must start at its parent's end {up.token_end}")
            if not self._alive(up):
                raise LifecycleError(f"parent {parent} is being destroyed")
        meta = BlockMeta(handle=None, namespace=namespace, capacity_tokens=capacity_tokens,  # type: ignore[arg-type]
                         bytes_per_token=bytes_per_token, token_start=token_start,
                         token_end=token_start, parent=parent)
        meta.handle = self._blocks.issue(namespace.key, meta)
        return meta.handle

    def retain(self, handle: BlockHandle) -> None:
        """Add a logical reference (another request shares the block)."""
        meta = self._block(handle)
        if not self._alive(meta):
            raise LifecycleError(f"{handle} is being destroyed")
        meta.refs += 1

    def release(self, handle: BlockHandle) -> None:
        """Drop a logical reference. An unreferenced block stays cached while it
        is indexed; otherwise it is destroyed: its replicas retire and its
        handle becomes stale once every replica has been released."""
        meta = self._block(handle)
        if meta.refs <= 0:
            raise LifecycleError(f"{handle} has no reference to release")
        if meta.refs == 1:
            self._check_unpinned(meta)
        meta.refs -= 1
        if meta.refs == 0 and not meta.indexed:
            self._destroy(meta)

    def info(self, handle: BlockHandle) -> BlockInfo:
        return self._block(handle).snapshot()

    def replicas(self, handle: BlockHandle, tier: Tier | None = None) -> tuple[ReplicaInfo, ...]:
        """Snapshots of the block's replicas (on ``tier`` if given), in any
        state: ``info(handle).replicas`` without copying the whole block."""
        return tuple(r.snapshot() for r in self._block(handle).replicas.values()
                     if tier is None or r.tier == tier)

    def current(self, handle: BlockHandle, tier: Tier | None = None) -> tuple[ReplicaInfo, ...]:
        """``info(handle).current(tier)`` without copying the whole block."""
        return tuple(r.snapshot() for r in self._block(handle).current_replicas(tier))

    def token_range(self, handle: BlockHandle) -> tuple[int, int]:
        """The block's valid tokens ``(token_start, token_end)``."""
        meta = self._block(handle)
        return meta.token_start, meta.token_end

    def record(self, handle: BlockHandle) -> BlockMeta:
        """The live record, for core's ``Allocator`` on its hot paths where a
        snapshot per call costs more than the work. Read it at once and never
        keep or mutate it: only this table changes it."""
        return self._block(handle)

    def is_live(self, handle: BlockHandle) -> bool:
        return self._blocks.is_live(handle)

    def handles(self) -> Iterator[BlockHandle]:
        return self._blocks.handles()

    def __len__(self) -> int:
        return len(self._blocks)

    # ------------------------------------------------------------ prefix index

    def seal(self, handle: BlockHandle, prefix_key: str) -> BlockHandle:
        """Make the block immutable under ``prefix_key`` and offer it to lookups.

        Returns the handle the index now maps the key to: this block, or an
        earlier live block with the same key (this one then stays unindexed
        and dies with its last reference).
        """
        meta = self._block(handle)
        if not prefix_key:
            raise ValueError("prefix_key must be non-empty")
        if meta.sealed:
            raise LifecycleError(f"{handle} is already sealed")
        if meta.refs == 0:
            raise LifecycleError(f"{handle} is being destroyed")
        if not meta.has_current():
            raise LifecycleError(f"{handle} has no current replica to seal")
        meta.sealed = True
        meta.prefix_key = prefix_key
        existing = self._index.get(prefix_key)
        if existing is not None:
            return existing
        self._index[prefix_key] = handle
        meta.indexed = True
        return handle

    def lookup(self, prefix_key: str) -> BlockHandle | None:
        """The cached block for a prefix key, without taking a reference."""
        return self._index.get(prefix_key)

    def lookup_prefix(self, keys: Iterable[str]) -> list[BlockHandle]:
        """Cached blocks of a prefix chain, truncated at the first miss."""
        found = []
        for key in keys:
            handle = self._index.get(key)
            if handle is None:
                break
            found.append(handle)
        return found

    # ---------------------------------------------------------------- writing

    def add_replica(self, handle: BlockHandle, *, tier: Tier, owner: Owner,
                    reservation: Reservation) -> int:
        """Record empty, writable space the owner reserved for this block.

        The replica is READY holding no tokens: ``append`` fills it when the
        block is empty, ``begin_extend`` copies the missing tokens otherwise.
        """
        meta = self._block(handle)
        self._check_managed_target(meta, tier, owner)
        replica = Replica(next(self._rids), tier, owner, reservation, reservation.nbytes,
                          S.READY, meta.version, meta.token_start)
        self._add(meta, replica)
        return replica.rid

    def append(self, handle: BlockHandle, rid: int, n_tokens: int) -> None:
        """Record ``n_tokens`` new tokens written into current replica ``rid``.

        Appending never overwrites existing tokens, so readers of the replica
        are unaffected. Other replicas keep their tokens and become lagging.
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        if n_tokens <= 0:
            raise ValueError("n_tokens must be positive")
        self._check_writable(meta)
        if not meta.is_current(replica):
            raise LifecycleError(f"replica {rid} of {handle} is not current")
        if replica.moving is not None:
            raise BusyError(f"replica {rid} of {handle} is being moved")
        new_end = meta.token_end + n_tokens
        if new_end > meta.token_start + meta.capacity_tokens:
            raise BlockFullError(f"{handle} holds at most {meta.capacity_tokens} tokens")
        if replica.allocated_bytes < meta.bytes_for(new_end):
            raise BlockFullError(f"replica {rid} of {handle} has {replica.allocated_bytes} bytes")
        meta.token_end = new_end
        replica.token_end = new_end

    def modify(self, handle: BlockHandle, rid: int) -> None:
        """Record an in-place change of existing tokens in current replica ``rid``.

        The data version grows: every other replica becomes stale (core retires
        the ones it manages) and transfers still copying the old version are
        discarded on completion.
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        self._check_writable(meta)
        if not meta.is_current(replica):
            raise LifecycleError(f"replica {rid} of {handle} is not current")
        if replica.readers or replica.inflight or replica.moving is not None:
            raise BusyError(f"replica {rid} of {handle} is being read or transferred")
        for other in meta.replicas.values():
            if other is not replica and other.pins:
                raise BusyError(f"replica {other.rid} of {handle} is pinned")
        meta.version += 1
        replica.version = meta.version
        for other in list(meta.replicas.values()):
            if other is not replica and other.state is S.READY and not other.framework_owned:
                self._retire(meta, other, "stale_version")

    def cow(self, handle: BlockHandle, source: int, *, tier: Tier, owner: Owner,
            reservation: Reservation) -> tuple[BlockHandle, int]:
        """Copy-on-write: give the caller a private copy of a shared or sealed block.

        Creates a new unsealed block (one reference, same tokens, same parent),
        plans a copy from ``source`` into ``reservation``, then drops the
        caller's reference to the original. The private block becomes writable
        when that transfer is published. Returns ``(new_handle, transfer_id)``.
        """
        meta = self._block(handle)
        src = self._replica(meta, source)
        if meta.refs == 0:
            raise LifecycleError(f"{handle} holds no reference to copy from")
        if meta.refs == 1 and not meta.sealed:
            raise LifecycleError(f"{handle} is not shared; write it in place")
        if not meta.is_current(src):
            raise LifecycleError(f"replica {source} of {handle} is not current")
        self._check_managed_target(meta, tier, owner)
        self._check_fits(meta, reservation, meta.token_end)
        if meta.refs == 1:
            self._check_unpinned(meta)
        new = self.create(meta.namespace, capacity_tokens=meta.capacity_tokens,
                          bytes_per_token=meta.bytes_per_token, token_start=meta.token_start)
        copy = self._blocks.get(new)
        copy.parent = meta.parent
        copy.cow_of = handle
        copy.token_end = meta.token_end
        tid = self._plan_copy(meta, src, copy, tier, owner, reservation, move=False)
        meta.refs -= 1
        if meta.refs == 0 and not meta.indexed:
            self._destroy(meta)
        return new, tid

    # --------------------------------------------------------------- replicas

    def retire(self, handle: BlockHandle, rid: int, reason: str = "evicted") -> None:
        """Evict a core-managed replica. It becomes reclaimable once drained.

        Dropping the last current copy is refused while the block is
        referenced; for an unreferenced cached block it evicts the block.
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        self._check_managed(replica)
        if replica.state is not S.READY:
            raise InvalidTransitionError(f"replica {rid} of {handle} is {replica.state.name}")
        if replica.pins:
            raise BusyError(f"replica {rid} of {handle} is pinned")
        if replica.moving is not None:
            raise BusyError(f"replica {rid} of {handle} is being moved; cancel the move instead")
        last = meta.is_current(replica) and sum(1 for _ in meta.current_replicas()) == 1
        if last and meta.refs > 0:
            raise DataLossError(f"replica {rid} is the last current copy of referenced {handle}")
        self._retire(meta, replica, reason)
        self._after_current_lost(meta)

    def pin(self, handle: BlockHandle, rid: int) -> None:
        """Keep replica ``rid`` resident: it cannot be retired or moved while pinned.

        Pinning needs a logical reference, and the last reference cannot be
        released while any replica of the block is pinned.
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        self._check_managed(replica)
        if meta.refs == 0:
            raise LifecycleError(f"{handle} is unreferenced; take a reference before pinning")
        if replica.state is not S.READY or replica.version != meta.version:
            raise LifecycleError(f"replica {rid} of {handle} is not readable")
        if replica.moving is not None:
            raise BusyError(f"replica {rid} of {handle} is being moved")
        replica.pins += 1

    def unpin(self, handle: BlockHandle, rid: int) -> None:
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        if replica.pins <= 0:
            raise LifecycleError(f"replica {rid} of {handle} is not pinned")
        replica.pins -= 1

    def acquire_read(self, handle: BlockHandle, rid: int, upto: int | None = None) -> ReadLease:
        """Lease replica ``rid`` for reading tokens up to ``upto`` (default: all).

        While leased the replica is never reclaimed or modified in place.
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        self._check_managed(replica)
        end = meta.token_end if upto is None else upto
        if not meta.token_start <= end <= meta.token_end:
            raise ValueError(f"upto {end} outside [{meta.token_start}, {meta.token_end}]")
        if replica.state is not S.READY or replica.version != meta.version or replica.token_end < end:
            raise LifecycleError(f"replica {rid} of {handle} does not hold tokens up to {end}")
        replica.readers += 1
        lease = ReadLease(next(self._lease_ids), handle, rid)
        self._leases[lease.lease_id] = lease
        return lease

    def release_read(self, lease: ReadLease) -> None:
        if self._leases.get(lease.lease_id) != lease:
            raise LifecycleError(f"read lease {lease.lease_id} is unknown or already released")
        del self._leases[lease.lease_id]
        meta = self._blocks.get(lease.block)
        replica = meta.replicas[lease.rid]
        replica.readers -= 1
        self._drain(meta, replica)

    # ------------------------------------------------- framework observations

    def observe_replica(self, handle: BlockHandle, *, tier: Tier, owner: Owner, location: Hashable,
                        allocated_bytes: int, token_end: int | None = None,
                        refs: int | None = None) -> int:
        """Record a readable copy that a framework owns (vLLM BlockPool, CPU
        manager). Core never pins, leases, moves or reclaims it."""
        meta = self._block(handle)
        if not owner.framework_owned:
            raise OwnershipError(f"{owner.value} is managed by core; use add_replica or begin_copy")
        if tier not in owner.tiers:
            raise OwnershipError(f"{owner.value} holds no {tier.name} resources")
        if not self._alive(meta):
            raise LifecycleError(f"{handle} is being destroyed")
        end = meta.token_end if token_end is None else token_end
        if not meta.token_start <= end <= meta.token_end:
            raise ValueError(f"token_end {end} outside [{meta.token_start}, {meta.token_end}]")
        if allocated_bytes < meta.bytes_for(end):
            raise ValueError("allocated_bytes cannot hold the observed tokens")
        replica = Replica(next(self._rids), tier, owner, location, allocated_bytes, S.READY,
                          meta.version, end, observed_refs=refs)
        self._add(meta, replica)
        return replica.rid

    def observe_refs(self, handle: BlockHandle, rid: int, refs: int) -> None:
        """Record the framework's own reference count (core never changes it)."""
        replica = self._replica(self._block(handle), rid)
        if not replica.framework_owned:
            raise OwnershipError("only framework-owned replicas have observed references")
        if refs < 0:
            raise ValueError("observed reference counts are nonnegative")
        replica.observed_refs = refs

    def observe_dropped(self, handle: BlockHandle, rid: int) -> None:
        """The framework freed or reassigned the physical space of ``rid``.

        This is a fact core cannot refuse. If core transfers are still reading
        the replica, it stays listed as RETIRING (reason ``dropped_by_owner``)
        until they finish, and none of them publishes: what they read may come
        from reused space (completion ends as DISCARDED, ``source_dropped``).
        """
        meta = self._block(handle)
        replica = self._replica(meta, rid)
        if not replica.framework_owned:
            raise OwnershipError("core-managed replicas leave through retire and released")
        if replica.state is not S.READY:
            raise LifecycleError(f"replica {rid} of {handle} was already dropped")
        self._retire(meta, replica, "dropped_by_owner")
        self._after_current_lost(meta)
        self._maybe_retire_handle(meta)

    # -------------------------------------------------------------- transfers

    def begin_copy(self, handle: BlockHandle, source: int, *, tier: Tier, owner: Owner,
                   reservation: Reservation, move: bool = False) -> int:
        """Step 1 of a migration: record reserved target space for a copy of
        ``source``. With ``move`` the source retires when the copy is published.
        Returns the transfer id."""
        meta = self._block(handle)
        src = self._replica(meta, source)
        if not self._alive(meta):
            raise LifecycleError(f"{handle} is being destroyed")
        if src.state is not S.READY or src.version != meta.version:
            raise LifecycleError(f"replica {source} of {handle} is not readable")
        self._check_managed_target(meta, tier, owner)
        self._check_fits(meta, reservation, src.token_end)
        if move:
            self._check_managed(src)
            if src.pins:
                raise BusyError(f"replica {source} of {handle} is pinned")
            if src.moving is not None:
                raise BusyError(f"replica {source} of {handle} is already being moved")
        return self._plan_copy(meta, src, meta, tier, owner, reservation, move)

    def begin_extend(self, handle: BlockHandle, source: int, target: int) -> int:
        """Step 1 of an incremental write-back: copy only the tokens lagging
        replica ``target`` is missing from ``source``. The target stays
        readable for the tokens it already holds. Returns the transfer id."""
        meta = self._block(handle)
        src = self._replica(meta, source)
        dst = self._replica(meta, target)
        if not self._alive(meta):
            raise LifecycleError(f"{handle} is being destroyed")
        if src is dst:
            raise ValueError("source and target are the same replica")
        if src.state is not S.READY or src.version != meta.version:
            raise LifecycleError(f"replica {source} of {handle} is not readable")
        self._check_managed(dst)
        if dst.state is not S.READY or dst.version != meta.version:
            raise LifecycleError(f"replica {target} of {handle} is not a readable prefix")
        if dst.token_end >= src.token_end:
            raise LifecycleError(f"replica {target} is not behind replica {source}")
        if dst.writer is not None or dst.moving is not None:
            raise BusyError(f"replica {target} of {handle} is already being written or moved")
        if dst.allocated_bytes < meta.bytes_for(src.token_end):
            raise BlockFullError(f"replica {target} of {handle} has {dst.allocated_bytes} bytes")
        tid = next(self._tids)
        self._transfers[tid] = Transfer(
            tid, TransferKind.EXTEND, meta.handle, dst.rid, meta.handle, src.rid,
            dst.token_end, src.token_end, (src.token_end - dst.token_end) * meta.bytes_per_token,
            meta.version, meta.version, False, TransferState.RESERVED, reserved_at=self._clock())
        src.inflight += 1
        dst.inflight += 1
        dst.writer = tid
        return tid

    def submitted(self, tid: int, op_id: int | None = None, *, at: float | None = None) -> None:
        """Step 2: the backend accepted the I/O. ``at`` is when the submission
        started (default: now); a synchronous backend may finish before the
        call returns, so callers pass the time taken before submitting."""
        transfer = self._transfer(tid)
        if transfer.state is not TransferState.RESERVED:
            raise InvalidTransitionError(f"transfer {tid} is {transfer.state.name}, not RESERVED")
        if transfer.kind is TransferKind.COPY:
            meta = self._blocks.get(transfer.block)
            self._set_state(meta.replicas[transfer.target], S.INFLIGHT)
        self._transfers[tid] = _evolve(transfer, state=TransferState.SUBMITTED, op_id=op_id,
                                       submitted_at=self._clock() if at is None else at)

    def complete(self, tid: int, ok: bool = True, *, error: str | None = None,
                 publish: bool = True, done_time: float | None = None,
                 cancelled: bool = False) -> Transfer:
        """Step 3: the backend reported the I/O finished (exactly once).

        ``done_time`` is when the device or I/O actually finished (the backend's
        ``Completion.done_time``, or a CUDA event read later); only when it is
        not given does the table clock stand in for it. ``cancelled`` means the
        backend withdrew the operation. A cancelled, failed or stale transfer
        never publishes; its target space becomes reclaimable. Otherwise the
        transfer is COMPLETED and, unless ``publish`` is false, immediately
        published (step 4). ``complete_from`` takes a ``Completion`` directly.
        """
        transfer = self._transfer(tid)
        if transfer.state not in (TransferState.SUBMITTED, TransferState.CANCEL_REQUESTED):
            raise InvalidTransitionError(f"transfer {tid} is {transfer.state.name}; "
                                         "only submitted transfers complete")
        done_at = self._clock() if done_time is None else done_time
        if transfer.state is TransferState.CANCEL_REQUESTED:
            return self._finish(transfer, TransferState.CANCELLED, transfer.reason or "cancelled",
                                done_at=done_at)
        if cancelled:
            return self._finish(transfer, TransferState.CANCELLED, "cancelled_by_backend", done_at=done_at)
        if not ok:
            return self._finish(transfer, TransferState.FAILED, error or "io_error", done_at=done_at)
        stale = self._staleness(transfer)
        if stale is not None:
            return self._finish(transfer, TransferState.DISCARDED, stale, done_at=done_at)
        if transfer.kind is TransferKind.COPY:
            meta = self._blocks.get(transfer.block)
            self._set_state(meta.replicas[transfer.target], S.COMPLETED)
        transfer = _evolve(transfer, state=TransferState.COMPLETED, done_at=done_at)
        self._transfers[tid] = transfer
        return self.publish(tid) if publish else transfer

    def complete_from(self, tid: int, completion: Completion, *, publish: bool = True) -> Transfer:
        """``complete`` driven by a backend ``Completion``: dispatches on its
        status and carries its ``done_time`` and ``error``."""
        return self.complete(tid, completion.status is IoStatus.DONE, error=completion.error,
                             publish=publish, done_time=completion.done_time,
                             cancelled=completion.status is IoStatus.CANCELLED)

    def publish(self, tid: int) -> Transfer:
        """Step 4: make the completed copy readable; a move retires its source."""
        transfer = self._transfer(tid)
        if transfer.state is not TransferState.COMPLETED:
            raise InvalidTransitionError(f"transfer {tid} is {transfer.state.name}, not COMPLETED")
        stale = self._staleness(transfer)
        if stale is not None:
            return self._finish(transfer, TransferState.DISCARDED, stale)
        meta = self._blocks.get(transfer.block)
        dst = meta.replicas[transfer.target]
        if transfer.kind is TransferKind.COPY:
            self._set_state(dst, S.READY)
        dst.token_end = transfer.token_end
        return self._finish(transfer, TransferState.PUBLISHED, None, ready_at=self._clock())

    def cancel(self, tid: int, reason: str = "cancelled") -> bool:
        """Cancel a transfer. Returns True when it is finished now; False when it
        was already submitted, so its target stays unreclaimable until
        ``complete`` reports the I/O finished (it is then never published)."""
        transfer = self._transfer(tid)
        if transfer.state in (TransferState.RESERVED, TransferState.COMPLETED):
            self._finish(transfer, TransferState.CANCELLED, reason)
            return True
        if transfer.state is TransferState.SUBMITTED:
            self._transfers[tid] = _evolve(transfer, state=TransferState.CANCEL_REQUESTED, reason=reason)
            self._cancel_requests.append(tid)
        return False

    def take_cancel_requests(self) -> list[Transfer]:
        """Transfers that entered CANCEL_REQUESTED since the last call, each
        reported once, including those cancelled internally when a block was
        destroyed. The caller may try ``backend.cancel(op_id)`` for each; the
        transfer still ends only through ``complete``."""
        pending, self._cancel_requests = self._cancel_requests, []
        return [self._transfers[tid] for tid in pending
                if tid in self._transfers
                and self._transfers[tid].state is TransferState.CANCEL_REQUESTED]

    def transfer(self, tid: int) -> Transfer:
        return self._transfer(tid)

    def transfers(self) -> list[Transfer]:
        """Active (unfinished) transfers."""
        return list(self._transfers.values())

    # ---------------------------------------------------------------- reclaim

    def reclaimable(self, owner: Owner | None = None) -> list[ReclaimItem]:
        """Step 6: core-managed replicas the owner may free now."""
        items = []
        for rid, handle in self._reclaim.items():
            replica = self._blocks.get(handle).replicas[rid]
            if owner is None or replica.owner is owner:
                items.append(ReclaimItem(handle, rid, replica.tier, replica.owner, replica.location,
                                         replica.allocated_bytes, replica.state, replica.reason))
        return items

    def released(self, handle: BlockHandle, rid: int) -> None:
        """The owner freed the space of reclaimable replica ``rid``."""
        meta = self._block(handle)
        replica = meta.replicas.get(rid)
        if replica is None or rid not in self._reclaim:
            raise LifecycleError(f"replica {rid} of {handle} is not reclaimable (double release?)")
        self._remove(meta, replica)
        self._maybe_retire_handle(meta)

    # ------------------------------------------------------------- accounting

    def usage(self) -> dict[Tier, TierAccount]:
        """Totals per tier over every owner, core-managed and framework-owned."""
        totals = {tier: [0, 0, 0] for tier in Tier}
        for (tier, _), account in self.usage_by_owner().items():
            row = totals[tier]
            row[0] += account.allocated_bytes
            row[1] += account.valid_bytes
            row[2] += account.replicas
        return {tier: TierAccount(*row) for tier, row in totals.items()}

    def usage_by_owner(self) -> dict[tuple[Tier, Owner], TierAccount]:
        """Totals per (tier, owner), so that core-managed space can be checked
        against its backend's ``usage()`` and kept apart from framework-owned
        space core only observes. Only pairs with a replica are listed."""
        rows: dict[tuple[Tier, Owner], list[int]] = {}
        for handle in self._blocks.handles():
            meta = self._blocks.get(handle)
            for r in meta.replicas.values():
                row = rows.setdefault((r.tier, r.owner), [0, 0, 0])
                row[0] += r.allocated_bytes
                row[2] += 1
                if r.state is S.READY and r.version == meta.version:
                    row[1] += meta.bytes_for(r.token_end)
        return {key: TierAccount(*row) for key, row in rows.items()}

    def check_invariants(self) -> None:
        """Cross-check every record; raises ``InvariantError`` on the first problem."""
        inflight: dict[int, int] = {}
        writers: dict[int, int] = {}
        moving: dict[int, int] = {}
        for t in self._transfers.values():
            if t.state not in ACTIVE_TRANSFER_STATES:
                raise InvariantError(f"finished transfer {t.tid} still listed")
            for block, rid in ((t.block, t.target), (t.source_block, t.source)):
                if not self._blocks.is_live(block) or rid not in self._blocks.get(block).replicas:
                    raise InvariantError(f"transfer {t.tid} refers to a missing replica {rid}")
                inflight[rid] = inflight.get(rid, 0) + 1
            target = self._blocks.get(t.block).replicas[t.target]
            if t.kind is TransferKind.EXTEND:
                writers[t.target] = t.tid
            elif target.state is not _COPY_TARGET_STATE[t.state]:
                raise InvariantError(f"transfer {t.tid} is {t.state.name} but its target "
                                     f"is {target.state.name}")
            if t.move:
                moving[t.source] = t.tid
        readers: dict[int, int] = {}
        for lease in self._leases.values():
            readers[lease.rid] = readers.get(lease.rid, 0) + 1
        allocated = {tier: 0 for tier in Tier}
        seen_rids: set[int] = set()
        for handle in self._blocks.handles():
            meta = self._blocks.get(handle)
            if meta.handle != handle:
                raise InvariantError(f"{handle} is filed under the wrong handle")
            meta.check()
            if meta.indexed and self._index.get(meta.prefix_key) != handle:  # type: ignore[arg-type]
                raise InvariantError(f"{handle} is marked indexed but the index disagrees")
            if meta.indexed and not meta.has_current():
                raise InvariantError(f"indexed {handle} has no current replica")
            if not self._alive(meta) and not meta.replicas:
                raise InvariantError(f"dead {handle} has no replicas but was not retired")
            for rid, r in meta.replicas.items():
                if rid in seen_rids:
                    raise InvariantError(f"replica id {rid} appears twice")
                seen_rids.add(rid)
                allocated[r.tier] += r.allocated_bytes
                if r.inflight != inflight.get(rid, 0):
                    raise InvariantError(f"replica {rid}: inflight {r.inflight} but "
                                         f"{inflight.get(rid, 0)} active transfers")
                if r.readers != readers.get(rid, 0):
                    raise InvariantError(f"replica {rid}: readers {r.readers} but "
                                         f"{readers.get(rid, 0)} leases")
                if r.writer != writers.get(rid) or r.moving != moving.get(rid):
                    raise InvariantError(f"replica {rid}: writer/moving disagree with transfers")
                if (rid in self._reclaim) != (r.reclaimable and not r.framework_owned):
                    raise InvariantError(f"replica {rid}: reclaim list disagrees with state {r.state.name}")
                if r.state is S.RETIRING and r.drained and r.writer is None:
                    raise InvariantError(f"replica {rid} drained but still RETIRING")
                if r.state in (S.RESERVED, S.INFLIGHT, S.COMPLETED) and r.inflight != 1:
                    raise InvariantError(f"replica {rid} is {r.state.name} without exactly "
                                         "one transfer filling it")
                if not self._alive(meta) and r.state is S.READY and not r.framework_owned:
                    raise InvariantError(f"dead {handle} keeps READY replica {rid}")
        for key, handle in self._index.items():
            if not self._blocks.is_live(handle) or self._blocks.get(handle).prefix_key != key:
                raise InvariantError(f"index entry {key[:12]} points at a wrong block")
        if allocated != self._allocated:
            raise InvariantError(f"allocated bytes {allocated} != running totals {self._allocated}")

    # --------------------------------------------------------------- internals

    def _block(self, handle: BlockHandle) -> BlockMeta:
        return self._blocks.get(handle)

    @staticmethod
    def _replica(meta: BlockMeta, rid: int) -> Replica:
        replica = meta.replicas.get(rid)
        if replica is None:
            raise LifecycleError(f"{meta.handle} has no replica {rid}")
        return replica

    def _transfer(self, tid: int) -> Transfer:
        transfer = self._transfers.get(tid)
        if transfer is None:
            raise UnknownTransferError(f"transfer {tid} is unknown or already finished")
        return transfer

    @staticmethod
    def _alive(meta: BlockMeta) -> bool:
        return meta.refs > 0 or meta.indexed

    @staticmethod
    def _check_managed(replica: Replica) -> None:
        if replica.framework_owned:
            raise OwnershipError(f"replica {replica.rid} is owned by {replica.owner.value}; "
                                 "core only observes it")

    def _check_managed_target(self, meta: BlockMeta, tier: Tier, owner: Owner) -> None:
        if owner.framework_owned:
            raise OwnershipError(f"core cannot place data in {owner.value} space")
        if tier not in owner.tiers:
            raise OwnershipError(f"{owner.value} holds no {tier.name} resources")
        if not self._alive(meta):
            raise LifecycleError(f"{meta.handle} is being destroyed")

    @staticmethod
    def _check_fits(meta: BlockMeta, reservation: Reservation, token_end: int) -> None:
        if reservation.nbytes < meta.bytes_for(token_end):
            raise BlockFullError(f"reservation of {reservation.nbytes} bytes cannot hold "
                                 f"{meta.bytes_for(token_end)} bytes of {meta.handle}")

    @staticmethod
    def _check_writable(meta: BlockMeta) -> None:
        if meta.sealed:
            raise SharedBlockError(f"{meta.handle} is sealed; use cow")
        if meta.refs != 1:
            raise SharedBlockError(f"{meta.handle} has {meta.refs} references; use cow")

    @staticmethod
    def _check_unpinned(meta: BlockMeta) -> None:
        for replica in meta.replicas.values():
            if replica.pins:
                raise BusyError(f"cannot drop the last reference of {meta.handle}: "
                                f"replica {replica.rid} is pinned")

    def _set_state(self, replica: Replica, state: ReplicaState) -> None:
        if state not in TRANSITIONS[replica.state]:
            raise InvalidTransitionError(f"replica {replica.rid}: {replica.state.name} -> {state.name}")
        replica.state = state

    def _add(self, meta: BlockMeta, replica: Replica) -> None:
        meta.replicas[replica.rid] = replica
        self._allocated[replica.tier] += replica.allocated_bytes

    def _remove(self, meta: BlockMeta, replica: Replica) -> None:
        del meta.replicas[replica.rid]
        self._reclaim.pop(replica.rid, None)
        self._allocated[replica.tier] -= replica.allocated_bytes

    def _plan_copy(self, src_meta: BlockMeta, src: Replica, dst_meta: BlockMeta, tier: Tier,
                   owner: Owner, reservation: Reservation, move: bool) -> int:
        target = Replica(next(self._rids), tier, owner, reservation, reservation.nbytes,
                         S.RESERVED, dst_meta.version, src.token_end)
        self._add(dst_meta, target)
        tid = next(self._tids)
        self._transfers[tid] = Transfer(
            tid, TransferKind.COPY, dst_meta.handle, target.rid, src_meta.handle, src.rid,
            src_meta.token_start, src.token_end, src_meta.bytes_for(src.token_end),
            src_meta.version, dst_meta.version, move, TransferState.RESERVED,
            reserved_at=self._clock())
        src.inflight += 1
        target.inflight += 1
        if move:
            src.moving = tid
        return tid

    def _staleness(self, transfer: Transfer) -> str | None:
        meta = self._blocks.get(transfer.block)
        source_meta = self._blocks.get(transfer.source_block)
        if not self._alive(meta):
            return "block_destroyed"
        src = source_meta.replicas[transfer.source]
        if src.framework_owned and src.state is not S.READY:
            return "source_dropped"
        if source_meta.version != transfer.source_version or meta.version != transfer.target_version:
            return "stale_version"
        if transfer.kind is TransferKind.EXTEND:
            dst = meta.replicas[transfer.target]
            if dst.state is not S.READY or dst.token_end != transfer.token_start:
                return "target_changed"
        return None

    def _finish(self, transfer: Transfer, state: TransferState, reason: str | None,
                **times: float | None) -> Transfer:
        """End a transfer: release its in-flight counts and settle both replicas.
        ``times`` (``done_at``, ``ready_at``) are recorded on the returned transfer."""
        meta = self._blocks.get(transfer.block)
        source_meta = self._blocks.get(transfer.source_block)
        dst = meta.replicas[transfer.target]
        src = source_meta.replicas[transfer.source]
        del self._transfers[transfer.tid]
        dst.inflight -= 1
        src.inflight -= 1
        if transfer.kind is TransferKind.EXTEND:
            dst.writer = None
        elif state is not TransferState.PUBLISHED:
            self._set_state(dst, S.CANCELLED if state is TransferState.CANCELLED else S.FAILED)
            dst.reason = reason
            self._reclaim[dst.rid] = meta.handle
        if transfer.move:
            src.moving = None
            if state is TransferState.PUBLISHED and src.state is S.READY:
                self._retire(source_meta, src, "moved")
        self._drain(meta, dst)
        self._drain(source_meta, src)
        if state is TransferState.PUBLISHED and not self._alive(meta):
            raise InvariantError(f"published into destroyed {meta.handle}")  # _staleness prevents it
        self._maybe_retire_handle(source_meta)
        self._maybe_retire_handle(meta)
        return _evolve(transfer, state=state, reason=reason, **times)

    def _retire(self, meta: BlockMeta, replica: Replica, reason: str) -> None:
        self._set_state(replica, S.RETIRING)
        replica.reason = reason
        self._drain(meta, replica)

    def _drain(self, meta: BlockMeta, replica: Replica) -> None:
        if replica.state is S.RETIRING and replica.drained and replica.writer is None:
            if replica.framework_owned:
                # Its owner already freed the space; only the record remains.
                self._remove(meta, replica)
                return
            self._set_state(replica, S.RECLAIMABLE)
            self._reclaim[replica.rid] = meta.handle

    def _after_current_lost(self, meta: BlockMeta) -> None:
        """An indexed block without a current replica can no longer serve lookups."""
        if meta.indexed and not meta.has_current():
            del self._index[meta.prefix_key]  # type: ignore[arg-type]
            meta.indexed = False
            if meta.refs == 0:
                self._destroy(meta)

    def _destroy(self, meta: BlockMeta) -> None:
        """Retire every core-managed replica and cancel transfers into the block."""
        for transfer in list(self._transfers.values()):
            if transfer.block == meta.handle and transfer.tid in self._transfers:
                self.cancel(transfer.tid, "block_destroyed")
        for replica in list(meta.replicas.values()):
            if replica.state is S.READY and not replica.framework_owned:
                self._retire(meta, replica, "destroyed")
        self._maybe_retire_handle(meta)

    def _maybe_retire_handle(self, meta: BlockMeta) -> None:
        if not self._alive(meta) and not meta.replicas and self._blocks.is_live(meta.handle):
            self._blocks.retire(meta.handle)
