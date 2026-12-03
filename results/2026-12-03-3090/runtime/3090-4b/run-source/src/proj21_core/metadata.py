"""Logical block metadata and the replica table.

DEVELOPMENT.md sections 3.1 and 3.2: a logical block records its valid token
range, valid and allocated bytes, its replicas (one logical block may have
several physical copies, so a single tier field cannot describe it), and its
reference and pin counts.

These records are core's own state ("logical identity, replica table and
reference records" in the ownership table): only ``lifecycle.BlockTable``
mutates them, and it hands out frozen ``BlockInfo`` / ``ReplicaInfo``
snapshots. The allowed state transitions live in ``lifecycle`` (which also
re-exports ``ReplicaState``); the states are defined here, next to the
invariants that use them, so that neither module imports the other in a
cycle.

Data versions. ``BlockMeta.version`` grows on every in-place modification;
appending tokens does not change it. A replica holds tokens
``[block.token_start, replica.token_end)`` of data version
``replica.version``:

* current -- READY, same version, same ``token_end`` as the block;
* lagging -- READY, same version, shorter: a valid prefix that an incremental
  (``extend``) transfer can top up without rewriting old tokens;
* stale   -- older version: no valid data. Core retires stale replicas it
  manages; a framework-owned one stays until the framework drops it.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from dataclasses import dataclass, field
from enum import Enum

from .identity import BlockHandle, CoreError, Namespace
from .tiers import Owner, Tier

__all__ = [
    "InvariantError", "ReplicaState", "Replica", "ReplicaInfo", "BlockMeta", "BlockInfo",
    "RECLAIMABLE_STATES",
]


class InvariantError(CoreError):
    """Core metadata violates an invariant; the state can no longer be trusted."""


class ReplicaState(Enum):
    RESERVED = "reserved"        # target space recorded, nothing submitted yet
    INFLIGHT = "inflight"        # transfer into it submitted, not finished
    COMPLETED = "completed"      # transfer finished and verified, not yet published
    READY = "ready"              # published: readable up to ``token_end``
    RETIRING = "retiring"        # superseded or evicted; waits for readers and in-flight ops
    RECLAIMABLE = "reclaimable"  # drained; the owner may release it
    FAILED = "failed"            # transfer failed or landed stale; never published
    CANCELLED = "cancelled"      # cancelled before publication; never published


RECLAIMABLE_STATES = frozenset({ReplicaState.RECLAIMABLE, ReplicaState.FAILED, ReplicaState.CANCELLED})


@dataclass(frozen=True, slots=True)
class ReplicaInfo:
    """Read-only snapshot of a replica."""

    rid: int
    tier: Tier
    owner: Owner
    location: Hashable
    allocated_bytes: int
    state: ReplicaState
    version: int
    token_end: int
    readers: int
    inflight: int
    pins: int
    observed_refs: int | None
    reason: str | None

    @property
    def framework_owned(self) -> bool:
        return self.owner.framework_owned


@dataclass(slots=True, eq=False)
class Replica:
    """One physical copy of a logical block. Mutated only by ``BlockTable``.

    ``location`` is the backend ``Reservation`` for replicas core manages and
    the owner's slot tag for framework-owned ones. ``readers`` counts read
    leases, ``inflight`` counts unfinished transfers using this replica as
    source or target, ``writer`` is the extend transfer writing into it and
    ``moving`` the move transfer that will retire it.
    """

    rid: int
    tier: Tier
    owner: Owner
    location: Hashable
    allocated_bytes: int
    state: ReplicaState
    version: int
    token_end: int
    readers: int = 0
    inflight: int = 0
    pins: int = 0
    writer: int | None = None
    moving: int | None = None
    observed_refs: int | None = None
    reason: str | None = None

    @property
    def framework_owned(self) -> bool:
        return self.owner.framework_owned

    @property
    def reclaimable(self) -> bool:
        return self.state in RECLAIMABLE_STATES

    @property
    def drained(self) -> bool:
        return self.readers == 0 and self.inflight == 0

    def snapshot(self) -> ReplicaInfo:
        return ReplicaInfo(self.rid, self.tier, self.owner, self.location, self.allocated_bytes,
                           self.state, self.version, self.token_end, self.readers, self.inflight,
                           self.pins, self.observed_refs, self.reason)


@dataclass(frozen=True, slots=True)
class BlockInfo:
    """Read-only snapshot of a logical block and its replicas."""

    handle: BlockHandle
    namespace: Namespace
    parent: BlockHandle | None
    token_start: int
    token_end: int
    capacity_tokens: int
    bytes_per_token: int
    version: int
    refs: int
    sealed: bool
    prefix_key: str | None
    indexed: bool
    cow_of: BlockHandle | None
    replicas: tuple[ReplicaInfo, ...]

    @property
    def valid_tokens(self) -> int:
        return self.token_end - self.token_start

    @property
    def valid_bytes(self) -> int:
        return self.valid_tokens * self.bytes_per_token

    @property
    def allocated_bytes(self) -> int:
        return sum(r.allocated_bytes for r in self.replicas)

    def current(self, tier: Tier | None = None) -> tuple[ReplicaInfo, ...]:
        return tuple(r for r in self.replicas
                     if r.state is ReplicaState.READY and r.version == self.version
                     and r.token_end == self.token_end and (tier is None or r.tier == tier))


@dataclass(slots=True, eq=False)
class BlockMeta:
    """Metadata of one logical block. Mutated only by ``BlockTable``.

    ``refs`` counts logical references held through core (requests sharing
    the block); it is not a framework's reference count. ``sealed`` blocks are
    immutable and carry their ``prefix_key``; ``indexed`` means ``lookup`` can
    find them. ``parent`` is the previous block of the same prefix chain.
    """

    handle: BlockHandle
    namespace: Namespace
    capacity_tokens: int
    bytes_per_token: int
    token_start: int
    token_end: int
    parent: BlockHandle | None = None
    refs: int = 1
    version: int = 0
    sealed: bool = False
    prefix_key: str | None = None
    indexed: bool = False
    cow_of: BlockHandle | None = None
    replicas: dict[int, Replica] = field(default_factory=dict)

    @property
    def valid_tokens(self) -> int:
        return self.token_end - self.token_start

    @property
    def valid_bytes(self) -> int:
        return self.valid_tokens * self.bytes_per_token

    @property
    def allocated_bytes(self) -> int:
        return sum(r.allocated_bytes for r in self.replicas.values())

    def bytes_for(self, token_end: int) -> int:
        """Bytes needed to hold tokens ``[token_start, token_end)``."""
        return (token_end - self.token_start) * self.bytes_per_token

    def is_current(self, replica: Replica) -> bool:
        return (replica.state is ReplicaState.READY and replica.version == self.version
                and replica.token_end == self.token_end)

    def current_replicas(self, tier: Tier | None = None) -> Iterator[Replica]:
        for replica in self.replicas.values():
            if self.is_current(replica) and (tier is None or replica.tier == tier):
                yield replica

    def has_current(self) -> bool:
        return any(self.is_current(r) for r in self.replicas.values())

    def snapshot(self) -> BlockInfo:
        return BlockInfo(self.handle, self.namespace, self.parent, self.token_start, self.token_end,
                         self.capacity_tokens, self.bytes_per_token, self.version, self.refs,
                         self.sealed, self.prefix_key, self.indexed, self.cow_of,
                         tuple(r.snapshot() for r in self.replicas.values()))

    def check(self) -> None:
        """Raise ``InvariantError`` if this block's own records are inconsistent."""

        def fail(message: str) -> None:
            raise InvariantError(f"{self.handle}: {message}")

        if self.refs < 0:
            fail(f"negative refs {self.refs}")
        if self.version < 0 or self.capacity_tokens <= 0 or self.bytes_per_token <= 0:
            fail("version, capacity_tokens or bytes_per_token out of range")
        if not 0 <= self.token_start <= self.token_end <= self.token_start + self.capacity_tokens:
            fail(f"token range [{self.token_start}, {self.token_end}) outside capacity "
                 f"{self.capacity_tokens}")
        if self.sealed != (self.prefix_key is not None):
            fail("sealed blocks, and only they, carry a prefix key")
        if self.indexed and not self.sealed:
            fail("indexed block is not sealed")
        if self.handle.namespace != self.namespace.key:
            fail("handle namespace differs from the block namespace")
        for rid, r in self.replicas.items():
            where = f"replica {rid}"
            if r.rid != rid:
                fail(f"{where} is filed under the wrong id")
            if r.tier not in r.owner.tiers:
                fail(f"{where}: owner {r.owner.value} holds no {r.tier.name} resources")
            if min(r.readers, r.inflight, r.pins, r.allocated_bytes) < 0:
                fail(f"{where}: negative counter")
            if r.version > self.version:
                fail(f"{where}: version {r.version} newer than the block's {self.version}")
            if not self.token_start <= r.token_end:
                fail(f"{where}: token_end {r.token_end} before token_start")
            if r.version == self.version and r.token_end > self.token_end:
                fail(f"{where}: holds tokens beyond the block's token_end")
            if r.allocated_bytes < self.bytes_for(r.token_end):
                fail(f"{where}: {r.allocated_bytes} allocated bytes cannot hold its tokens")
            if r.pins and not (r.state is ReplicaState.READY and r.version == self.version
                               and not r.framework_owned):
                fail(f"{where}: pinned but not a readable core-managed replica")
            if r.pins and self.refs == 0:
                fail(f"{where}: pinned in an unreferenced block")
            if r.readers and r.state not in (ReplicaState.READY, ReplicaState.RETIRING):
                fail(f"{where}: has readers in state {r.state.name}")
            if r.reclaimable and not (r.drained and r.pins == 0 and r.writer is None and r.moving is None):
                fail(f"{where}: reclaimable while still in use")
            if r.framework_owned and not (r.state is ReplicaState.READY or (
                    r.state is ReplicaState.RETIRING and r.inflight)):
                # A dropped framework replica stays only while core transfers read it.
                fail(f"{where}: framework-owned replica in state {r.state.name}")
            if r.writer is not None and r.state not in (ReplicaState.READY, ReplicaState.RETIRING):
                fail(f"{where}: extended while {r.state.name}")
            if r.state is ReplicaState.READY and r.version != self.version and not r.framework_owned:
                fail(f"{where}: stale core-managed replica still READY")
