"""CPU ``TierBackend`` over ``CpuPagePool``: the CPU tier owned by proj21_storage.

Implements ``proj21_core.tiers.AddressableTier`` with ``Owner.STORAGE_CPU_POOL``
(docs/ARCHITECTURE.md section 3): mode B's CPU master copies live here. In mode
A the CPU primary tier belongs to vLLM and this backend is not used for it.

Timing. Host copies are synchronous: ``submit_write`` / ``submit_read`` copy
before they return and queue the completion, which the next
``poll_completions`` reports. ``done_time`` is the clock reading right after
the copy. Hence ``cancel`` always returns ``False`` (the operation has already
completed normally) and no operation is ever in flight once ``submit_*``
returns, so ``release`` is never refused as busy.

Range. ``Reservation.nbytes`` is the full slot or slab run, size-class rounding
included, and core may fill all of it (``lifecycle`` checks fits against
``nbytes``). I/O and ``view`` therefore cover ``[0, nbytes)``; the pool still
keeps the requested size for its internal-fragmentation statistics.

Compaction. ``drain_slab`` takes a sparsely used slab of the page pool out of
service (``SizeClassAllocator.drain``) and returns the reservations still in
it; the caller relocates each one with a same-tier move
(``Allocator.submit_migration(handle, to=Tier.CPU, source=Tier.CPU,
move=True)``), and the slab returns to the shared pool once the last old
reservation is released. ``compaction_candidates`` lists the slabs worth it.
Drain one slab at a time (or keep a fuller slab of the class in service), so
the relocated pages have a partial slab to go to instead of needing fresh ones.

Thread safety: one internal lock; copies run under it.
"""

from __future__ import annotations

from collections import deque
import itertools
import threading
from typing import Any, Callable

from proj21_core.tiers import (
    Completion,
    IoKind,
    IoStatus,
    Owner,
    Reservation,
    StaleReservationError,
    Tier,
    TierError,
    TierUsage,
    default_clock,
)

from ._buffers import as_bytes
from .cpu_pool import CpuPagePool
from .size_class import PageHandle


class CpuPoolBackend:
    """``AddressableTier`` for the CPU page pool; see the module docstring."""

    tier = Tier.CPU
    owner = Owner.STORAGE_CPU_POOL

    def __init__(self, pool: CpuPagePool, *, clock: Callable[[], float] = default_clock) -> None:
        self.pool = pool
        self._clock = clock
        self._lock = threading.Lock()
        self._live: dict[int, PageHandle] = {}  # page offset -> handle
        self._ready: deque[Completion] = deque()
        self._op_ids = itertools.count(1)
        self._closed = False

    @classmethod
    def create(
        cls, capacity_bytes: int, *, clock: Callable[[], float] = default_clock, **pool_options: Any
    ) -> CpuPoolBackend:
        """Build the backend and its pool (``pool_options`` go to ``CpuPagePool``).

        ``capacity_bytes`` must be a positive multiple of the pool's
        ``slab_bytes`` (2 MiB unless given), or ``ValueError`` is raised.
        """
        return cls(CpuPagePool(capacity_bytes, **pool_options), clock=clock)

    # ------------------------------------------------------- TierBackend API

    def reserve(self, nbytes: int) -> Reservation | None:
        with self._lock:
            self._require_open()
            handle = self.pool.allocate(nbytes)
            if handle is None:
                return None
            self._live[handle.offset] = handle
            return Reservation(location=handle.offset, nbytes=handle.capacity, serial=handle.serial)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            handle = self._handle(reservation, "release")
            self.pool.free(handle)
            del self._live[handle.offset]

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0) -> int:
        source = as_bytes(src)
        with self._lock:
            self._require_open()
            handle = self._handle(reservation, "write to")
            start = self._span(handle, offset, source.nbytes)
            submitted = self._clock()
            self.pool.arena.memory[start : start + source.nbytes] = source
            return self._done(IoKind.WRITE, source.nbytes, submitted)

    def submit_read(
        self, reservation: Reservation, dst: Any, offset: int = 0, nbytes: int | None = None
    ) -> int:
        target = as_bytes(dst)
        if target.readonly:
            raise TypeError("the read destination must be writable")
        if nbytes is None:
            nbytes = target.nbytes
        if not 0 <= nbytes <= target.nbytes:
            raise ValueError(f"destination holds {target.nbytes} bytes, {nbytes} requested")
        with self._lock:
            self._require_open()
            handle = self._handle(reservation, "read from")
            start = self._span(handle, offset, nbytes)
            submitted = self._clock()
            target[:nbytes] = self.pool.arena.memory[start : start + nbytes]
            return self._done(IoKind.READ, nbytes, submitted)

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        with self._lock:
            out: list[Completion] = []
            while self._ready and (max_items is None or len(out) < max_items):
                out.append(self._ready.popleft())
            return out

    def cancel(self, op_id: int) -> bool:
        """Always ``False``: every copy has finished by the time ``submit_*`` returns."""
        return False

    def usage(self) -> TierUsage:
        stats = self.pool.stats()
        return TierUsage(
            capacity_bytes=stats.arena_bytes,
            allocated_bytes=stats.allocated_bytes,
            free_bytes=stats.arena_bytes - stats.allocated_bytes,
            largest_free=self.pool.allocator.largest_free(),
        )

    def close(self) -> None:
        """Refuse new reservations and I/O. Nothing is ever in flight, so nothing waits.

        Queued completions can still be polled and reservations released.
        """
        with self._lock:
            self._closed = True

    # ------------------------------------------------------------ compaction

    def compaction_candidates(self, max_occupancy: float = 0.5) -> list[int]:
        """Offsets of partly used slabs at or below ``max_occupancy``, sparsest first."""
        return [offset for offset, *_ in self.pool.allocator.compaction_candidates(max_occupancy)]

    def drain_slab(self, slab_offset: int) -> list[Reservation]:
        """Stop placing new reservations in the slab at ``slab_offset`` and
        return the live reservations in it (see the module docstring)."""
        with self._lock:
            handles = self.pool.allocator.drain(slab_offset)
            return [Reservation(location=h.offset, nbytes=h.capacity, serial=h.serial)
                    for h in handles]

    def undrain_slab(self, slab_offset: int) -> None:
        """Put a draining slab back in service, e.g. when relocation ran out of room."""
        with self._lock:
            self.pool.allocator.undrain(slab_offset)

    # ---------------------------------------------------- AddressableTier API

    def view(self, reservation: Reservation, offset: int = 0, nbytes: int | None = None) -> memoryview:
        """Writable zero-copy view of ``[offset, offset + nbytes)`` of the reservation."""
        with self._lock:
            handle = self._handle(reservation, "view")
            if nbytes is None:
                nbytes = handle.capacity - offset
            start = self._span(handle, offset, nbytes)
            return self.pool.arena.view(start, nbytes)

    def tensor(self, reservation: Reservation, offset: int = 0, nbytes: int | None = None) -> Any:
        """``torch.uint8`` slice of the reservation (torch-backed pools only)."""
        with self._lock:
            handle = self._handle(reservation, "view")
            if nbytes is None:
                nbytes = handle.capacity - offset
            start = self._span(handle, offset, nbytes)
            return self.pool.arena.tensor_view(start, nbytes)

    # ------------------------------------------------------------- internal

    def _handle(self, reservation: Reservation, action: str) -> PageHandle:
        handle = None
        if isinstance(reservation, Reservation) and isinstance(reservation.location, int):
            handle = self._live.get(reservation.location)
        if handle is None or (handle.capacity, handle.serial) != (reservation.nbytes, reservation.serial):
            raise StaleReservationError(f"cannot {action} {reservation!r}: not a live reservation")
        return handle

    @staticmethod
    def _span(handle: PageHandle, offset: int, nbytes: int) -> int:
        if offset < 0 or nbytes < 0 or offset + nbytes > handle.capacity:
            raise ValueError(
                f"range [{offset}, {offset + nbytes}) is outside the reservation [0, {handle.capacity})"
            )
        return handle.offset + offset

    def _done(self, kind: IoKind, nbytes: int, submitted: float) -> int:
        op_id = next(self._op_ids)
        self._ready.append(
            Completion(op_id, kind, IoStatus.DONE, nbytes, submitted, self._clock())
        )
        return op_id

    def _require_open(self) -> None:
        if self._closed:
            raise TierError("the CPU backend is closed")
