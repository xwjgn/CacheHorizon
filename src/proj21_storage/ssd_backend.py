"""SSD ``TierBackend`` over ``SsdExtentStore``: the SSD tier owned by proj21_storage.

Implements ``proj21_core.tiers.TierBackend`` with ``Owner.STORAGE_EXTENT``
(docs/ARCHITECTURE.md section 3). It is not addressable: data moves only
through ``submit_read`` / ``submit_write`` against host buffers, typically a
``CpuPoolBackend.view`` or a pinned staging buffer.

Timing (P1). ``submit_*`` only validates and queues the operation. The I/O
runs synchronously inside ``poll_completions``, oldest first, so a poll takes
as long as the I/O it performs; a truly asynchronous engine with priorities
and an in-flight budget is ``aio.py`` (P2). ``done_time`` is the clock reading
right after the I/O returned. An operation still queued can be cancelled: it
never touches the file or the buffer and reports one ``CANCELLED``
completion. Once a poll has started it, ``cancel`` returns ``False``.

Failures. An ``OSError`` from the file (I/O error, disk full, premature end of
file) turns into one ``FAILED`` completion whose ``error`` names it; the
target range of a failed write is undefined and must not be published
(DEVELOPMENT.md section 3.2). Invalid arguments still raise at submit time.
Any other exception during the I/O is a bug, not a device failure, so
``poll_completions`` re-raises it; first it still settles that operation with
one ``FAILED`` completion and returns the completions it had already
collected to the queue, so nothing is lost and the reservation can be
released.

Range. ``Reservation.nbytes`` is the whole extent, alignment included, and
I/O may cover all of it.

Thread safety: bookkeeping is under one lock and the file I/O runs outside
it, so ``submit_*`` and ``cancel`` are not blocked by a poll in progress.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import os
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
from .extent import Extent
from .ssd_file import SsdExtentStore


@dataclass(slots=True)
class _Op:
    op_id: int
    kind: IoKind
    extent: Extent
    start: int
    buffer: memoryview
    submit_time: float
    priority: int = 0


class SsdBackend:
    """``TierBackend`` for SSD extents; see the module docstring."""

    tier = Tier.SSD
    owner = Owner.STORAGE_EXTENT

    def __init__(
        self,
        store: SsdExtentStore,
        *,
        clock: Callable[[], float] = default_clock,
        close_store: bool = True,
    ) -> None:
        self.store = store
        self.close_store = close_store
        self._clock = clock
        self._lock = threading.Lock()
        self._live: dict[int, Extent] = {}  # extent offset -> extent
        self._pending: dict[int, _Op] = {}  # queued, not started
        self._order: deque[int] = deque()  # submission order; cancelled ids are skipped
        self._in_flight: dict[int, int] = {}  # extent offset -> queued or running ops
        self._ready: deque[Completion] = deque()
        self._op_ids = itertools.count(1)
        self._closed = False

    @classmethod
    def create(
        cls,
        path: str | os.PathLike[str],
        capacity: int,
        *,
        clock: Callable[[], float] = default_clock,
        **store_options: Any,
    ) -> SsdBackend:
        """Build the backend and its store (``store_options`` go to ``SsdExtentStore``)."""
        return cls(SsdExtentStore(path, capacity, **store_options), clock=clock)

    # ------------------------------------------------------- TierBackend API

    def reserve(self, nbytes: int) -> Reservation | None:
        with self._lock:
            self._require_open()
            extent = self.store.allocate(nbytes)
            if extent is None:
                return None
            self._live[extent.offset] = extent
            return Reservation(location=extent.offset, nbytes=extent.length, serial=extent.serial)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            extent = self._extent(reservation, "release")
            if self._in_flight.get(extent.offset):
                raise TierError(f"{reservation!r} still has operations in flight")
            self.store.free(extent)
            del self._live[extent.offset]

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0, *, priority: int = 0) -> int:
        return self._submit(IoKind.WRITE, reservation, as_bytes(src), offset, priority)

    def submit_read(
        self, reservation: Reservation, dst: Any, offset: int = 0, nbytes: int | None = None, *, priority: int = 0
    ) -> int:
        target = as_bytes(dst)
        if target.readonly:
            raise TypeError("the read destination must be writable")
        if nbytes is None:
            nbytes = target.nbytes
        if not 0 <= nbytes <= target.nbytes:
            raise ValueError(f"destination holds {target.nbytes} bytes, {nbytes} requested")
        return self._submit(IoKind.READ, reservation, target[:nbytes], offset, priority)

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        """Report finished operations, running queued I/O as needed, oldest first."""
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        out: list[Completion] = []
        while max_items is None or len(out) < max_items:
            with self._lock:
                if self._ready:
                    out.append(self._ready.popleft())
                    continue
                op = self._next_pending()
                if op is None:
                    break
            try:
                error = self._run(op)
            except BaseException as unexpected:
                # Not an I/O failure (e.g. the store was closed under us). Keep
                # the contract anyway: the op is settled, reports one FAILED,
                # and what this call already collected is put back, oldest
                # first, for the next poll. Then the exception propagates.
                with self._lock:
                    self._settle(op)
                    self._ready.extendleft(reversed(out))
                    self._ready.append(Completion(op.op_id, op.kind, IoStatus.FAILED,
                                                  op.buffer.nbytes, op.submit_time, self._clock(),
                                                  f"{type(unexpected).__name__}: {unexpected}"))
                raise
            done = self._clock()
            with self._lock:
                self._settle(op)
                status = IoStatus.DONE if error is None else IoStatus.FAILED
                out.append(Completion(op.op_id, op.kind, status, op.buffer.nbytes,
                                      op.submit_time, done, error))
        return out

    def cancel(self, op_id: int) -> bool:
        with self._lock:
            return self._cancel_locked(op_id, "cancelled")

    def _cancel_locked(self, op_id: int, reason: str) -> bool:
        op = self._pending.pop(op_id, None)
        if op is None:
            return False
        self._settle(op)
        self._ready.append(Completion(op.op_id, op.kind, IoStatus.CANCELLED, op.buffer.nbytes,
                                      op.submit_time, self._clock(), reason))
        return True

    def usage(self) -> TierUsage:
        stats = self.store.allocator.stats()
        return TierUsage(
            capacity_bytes=stats.capacity,
            allocated_bytes=stats.allocated_bytes,
            free_bytes=stats.free_bytes,
            largest_free=stats.largest_free,
        )

    def close(self) -> None:
        """Refuse new work, cancel queued operations, then close the file.

        Queued operations never started, so cancelling them is safe; each
        reports one ``CANCELLED`` completion that can still be polled.
        Reservations can still be released afterwards. Call it while no
        poll is running.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for op_id in list(self._pending):
                self._cancel_locked(op_id, "backend closed")
            self._order.clear()
        if self.close_store:
            self.store.close()

    # ------------------------------------------------------------- internal

    def _submit(self, kind: IoKind, reservation: Reservation, buffer: memoryview, offset: int, priority: int) -> int:
        with self._lock:
            self._require_open()
            extent = self._extent(reservation, f"submit a {kind.value} to")
            if offset < 0 or offset + buffer.nbytes > extent.length:
                raise ValueError(
                    f"range [{offset}, {offset + buffer.nbytes}) is outside the reservation "
                    f"[0, {extent.length})"
                )
            op_id = next(self._op_ids)
            op = _Op(op_id, kind, extent, offset, buffer, self._clock(), priority)
            self._enqueue_locked(op)
            self._pending[op_id] = op
            self._in_flight[extent.offset] = self._in_flight.get(extent.offset, 0) + 1
            return op_id

    def _enqueue_locked(self, op: _Op) -> None:
        self._order.append(op.op_id)  # this polling backend always uses submission order

    def _next_pending(self) -> _Op | None:
        while self._order:
            op = self._pending.pop(self._order.popleft(), None)
            if op is not None:
                return op
        return None

    def _run(self, op: _Op) -> str | None:
        position = op.extent.offset + op.start
        try:
            if op.kind is IoKind.WRITE:
                self.store.file.write_at(position, op.buffer)
            else:
                self.store.file.readinto_at(position, op.buffer)
        except OSError as error:
            return f"{type(error).__name__}: {error}"
        return None

    def _settle(self, op: _Op) -> None:
        remaining = self._in_flight[op.extent.offset] - 1
        if remaining:
            self._in_flight[op.extent.offset] = remaining
        else:
            del self._in_flight[op.extent.offset]

    def _extent(self, reservation: Reservation, action: str) -> Extent:
        extent = None
        if isinstance(reservation, Reservation) and isinstance(reservation.location, int):
            extent = self._live.get(reservation.location)
        if extent is None or (extent.length, extent.serial) != (reservation.nbytes, reservation.serial):
            raise StaleReservationError(f"cannot {action} {reservation!r}: not a live reservation")
        return extent

    def _require_open(self) -> None:
        if self._closed:
            raise TierError("the SSD backend is closed")
