"""Storage tiers, resource owners and the ``TierBackend`` protocol.

``Owner`` mirrors the resource ownership table of docs/ARCHITECTURE.md
section 3: each physical resource has exactly one owner, and only that owner
allocates and frees it. For framework-owned resources (vLLM's GPU BlockPool
and, provisionally, its CPU offloading manager) core only observes and keeps
accounts: it never reserves, releases or changes their references. Adding an
owner means changing that table first.

``TierBackend`` is what ``proj21_storage`` (memory, CPU pool, SSD extents) and
the adapters implement. Core decides *when* a replica may be released
(``lifecycle``); the backend performs the release. A backend knows nothing of
logical blocks: generation checks and the mapping from an I/O operation to a
logical block live in core.

Contract shared by every backend:

* ``reserve`` returns ``None`` with no side effect when space is short; a
  size that is not a positive int raises ``ValueError``.
* ``submit_read`` / ``submit_write`` return an operation id immediately. The
  caller keeps the buffer alive and unchanged until that operation completes.
* Every submitted operation yields exactly one ``Completion`` from
  ``poll_completions``: ``DONE`` only when every requested byte moved (a short
  read or write that cannot be finished is ``FAILED``), ``CANCELLED`` only
  after ``cancel`` returned ``True``.
* ``cancel`` is best effort. ``True`` guarantees the operation will not touch
  memory any more; ``False`` means it will still complete normally.
* ``release`` raises ``TierError`` for a repeated or stale release and while
  an operation on that reservation is still in flight.
* Backends are not required to be thread-safe; completions are delivered by
  polling, never by callbacks into core.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from enum import Enum, IntEnum
import time
from typing import Any, Callable, Protocol, runtime_checkable

from .identity import CoreError

__all__ = [
    "Tier", "Owner", "Reservation", "IoKind", "IoStatus", "Completion", "TierUsage",
    "TierBackend", "AddressableTier", "TierError", "UncertainSubmissionError", "StaleReservationError", "default_clock",
]

#: The default clock of the block table and of every tier backend. They must
#: share one time base so a backend's ``done_time`` compares with the table's
#: submit and ready times. ``perf_counter`` is CLOCK_MONOTONIC on Linux and
#: QueryPerformanceCounter (100 ns) on Windows, where ``time.monotonic`` only
#: advances in 15.6 ms ticks. Defaults bind when the functions are defined, so
#: reassigning this name changes nothing: to use another clock (tests,
#: simulation), pass the same one to the table and to every backend.
default_clock: Callable[[], float] = time.perf_counter


class Tier(IntEnum):
    """Storage tiers, fastest first."""

    GPU = 0
    CPU = 1
    SSD = 2

    # Enum hashes members by name in Python code; tiers key the allocator's
    # dicts on every block moved, so hash like the int they equal (C speed).
    __hash__ = int.__hash__


class Owner(Enum):
    """The single owner allowed to allocate and free a physical resource."""

    VLLM_BLOCK_POOL = "vllm.block_pool"
    VLLM_CPU_MANAGER = "vllm.kv_offload.cpu"  # provisional: probe_cpu_primary_ownership
    HF_LAYER_SLOTS = "proj21_hf.layer_slots"
    STORAGE_CPU_POOL = "proj21_storage.cpu_pool"
    STORAGE_EXTENT = "proj21_storage.extent"
    STORAGE_MEMORY = "proj21_storage.memory"  # test and simulation backend

    # members are singletons compared by identity: hash them the same way
    # (C speed) instead of Enum's by-name hash in Python
    __hash__ = object.__hash__

    @property
    def framework_owned(self) -> bool:
        """True when core may only observe the resource, never reclaim it."""
        return self in _FRAMEWORK_OWNED

    @property
    def tiers(self) -> frozenset[Tier]:
        """Tiers this owner may hold resources in."""
        return _OWNER_TIERS[self]


_FRAMEWORK_OWNED = frozenset({Owner.VLLM_BLOCK_POOL, Owner.VLLM_CPU_MANAGER})
_OWNER_TIERS = {
    Owner.VLLM_BLOCK_POOL: frozenset({Tier.GPU}),
    Owner.VLLM_CPU_MANAGER: frozenset({Tier.CPU}),
    Owner.HF_LAYER_SLOTS: frozenset({Tier.GPU}),
    Owner.STORAGE_CPU_POOL: frozenset({Tier.CPU}),
    Owner.STORAGE_EXTENT: frozenset({Tier.SSD}),
    Owner.STORAGE_MEMORY: frozenset(Tier),
}


class TierError(CoreError):
    """A backend refused an operation (double release, busy, bad range...)."""


class UncertainSubmissionError(TierError):
    """Work may have reached the device; retain both replicas until proven complete."""

    def __init__(self, tier: Tier, op_id: int, reason: str) -> None:
        super().__init__(reason)
        self.tier = tier
        self.op_id = op_id


class StaleReservationError(TierError):
    """A reservation whose location has since been released or reused."""


@dataclass(frozen=True, slots=True)
class Reservation:
    """Physical space handed out by a backend; carries no logical identity.

    ``location`` is backend-private (an extent offset, page ids, a slot);
    ``nbytes`` is what was actually allocated, including size-class or extent
    rounding; ``serial`` is the backend's allocation sequence number, so a
    release of an old reservation at a reused location is detected.
    """

    location: Hashable
    nbytes: int
    serial: int

    def __post_init__(self) -> None:
        if self.nbytes < 0:
            raise ValueError("Reservation.nbytes must be nonnegative")


class IoKind(Enum):
    READ = "read"
    WRITE = "write"


class IoStatus(Enum):
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Completion:
    """The one completion record of a submitted operation.

    ``nbytes`` is the length the operation asked for, whatever its status;
    only ``DONE`` says all of it actually moved.
    Times come from the backend's injected clock: ``submit_time`` when the
    operation was accepted, ``done_time`` when the device or I/O actually
    finished (the ``submit`` and ``done`` instants of ARCHITECTURE section 5).
    """

    op_id: int
    kind: IoKind
    status: IoStatus
    nbytes: int
    submit_time: float
    done_time: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.status is IoStatus.DONE


@dataclass(frozen=True, slots=True)
class TierUsage:
    """Byte accounting of one backend.

    ``free_bytes`` is always ``capacity_bytes - allocated_bytes``.
    Fragmentation (extent gaps, slots of another size class) can make a
    single ``reserve`` fail below that; ``largest_free`` is the largest size
    one ``reserve`` would get right now, or ``None`` if the backend cannot
    tell cheaply.
    """

    capacity_bytes: int
    allocated_bytes: int
    free_bytes: int
    largest_free: int | None = None


@runtime_checkable
class TierBackend(Protocol):
    """Physical storage of one tier, owned by ``owner``."""

    tier: Tier
    owner: Owner

    def reserve(self, nbytes: int) -> Reservation | None:
        """Reserve at least ``nbytes`` (> 0); ``None`` without side effects if short."""
        ...

    def release(self, reservation: Reservation) -> None:
        """Free a reservation. Raises ``TierError`` if repeated, stale or busy."""
        ...

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0) -> int:
        """Copy bytes-like ``src`` into the reservation at ``offset``."""
        ...

    def submit_read(self, reservation: Reservation, dst: Any, offset: int = 0,
                    nbytes: int | None = None) -> int:
        """Copy from the reservation at ``offset`` into writable ``dst``."""
        ...

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        """Completions not yet reported, oldest first; never blocks."""
        ...

    def cancel(self, op_id: int) -> bool:
        """Best-effort cancel; see the module contract."""
        ...

    def usage(self) -> TierUsage:
        ...

    def close(self) -> None:
        """Wait for or safely retire in-flight operations, then stop."""
        ...


@runtime_checkable
class AddressableTier(TierBackend, Protocol):
    """A backend whose reservations are directly addressable host memory, so
    another tier can read from or write into them (CPU pool, memory backend)."""

    def view(self, reservation: Reservation, offset: int = 0,
             nbytes: int | None = None) -> memoryview:
        ...
