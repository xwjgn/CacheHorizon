"""Pure in-memory ``TierBackend`` with injectable latency, failure and cancellation.

The unified allocation interface and the migration transaction are validated
against this backend before the real CPU and SSD backends are plugged in
(docs/ARCHITECTURE.md section 9). It implements ``proj21_core.tiers.TierBackend``
and ``AddressableTier``. Space comes from one ``bytearray`` arena managed by an
``ExtentAllocator``, so capacity limits and fragmentation behave like a real
tier; ``tier`` only says which level the backend stands in for.

Timing model. Every operation gets ``due = submit_time + latency(kind, nbytes)``
from the injected ``clock``. Its data moves and its ``Completion`` appears at
the first ``poll_completions`` whose clock reading is at or after ``due``;
``done_time`` is ``due``. With ``ManualClock`` a run is fully deterministic.
Like real asynchronous I/O, a write reads ``src`` only when it completes and a
read writes ``dst`` only when it completes: both buffers must stay valid and
untouched until then. Reusing them early shows up as wrong data in tests.

Failure model. ``fail(kind, op_id, nbytes)`` decides at submit time whether an
operation will fail. A failed operation still completes at ``due`` with status
``FAILED``, and its destination range is overwritten with ``POISON`` bytes, so
code that publishes the result of a failed transfer reads garbage instead of
plausible stale data.

Cancellation. ``cancel`` succeeds only before ``due`` and only when
``can_cancel(kind, op_id)`` allows it; then the operation never touches
memory and reports one ``CANCELLED`` completion at the next poll. Otherwise it
returns ``False`` and the operation completes normally, which models submitted
I/O that cannot be withdrawn (DEVELOPMENT.md section 3.2). Every operation
reports exactly one completion; its ``nbytes`` is the requested length
whatever the status, and only ``DONE`` means those bytes moved.

Ownership: ``Owner.STORAGE_MEMORY``. A reservation is released only by
``release``, which refuses double, stale or foreign reservations
(``StaleReservationError``) and reservations with operations in flight
(``TierError``). Thread safety: one internal lock.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import threading
import time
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
)

from .extent import Extent, ExtentAllocator

POISON = 0xDB
"""Byte written over the destination of a failed transfer."""

Latency = Callable[[IoKind, int], float]
FailurePredicate = Callable[[IoKind, int, int], bool]
CancelPredicate = Callable[[IoKind, int], bool]


class ManualClock:
    """A clock that moves only when told to, for deterministic tests and simulation."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("a clock cannot move backwards")
        self.now += seconds
        return self.now


def linear_latency(
    fixed_seconds: float = 0.0,
    bytes_per_second: float | None = None,
    *,
    read_bytes_per_second: float | None = None,
    write_bytes_per_second: float | None = None,
) -> Latency:
    """``fixed + nbytes / bandwidth``; per-direction bandwidth overrides the shared one.

    The numbers are assumptions until calibrated by the P0 link
    microbenchmarks; label any result produced with them accordingly.
    """
    if fixed_seconds < 0:
        raise ValueError("fixed_seconds must be nonnegative")
    rates = {
        IoKind.READ: read_bytes_per_second or bytes_per_second,
        IoKind.WRITE: write_bytes_per_second or bytes_per_second,
    }
    for rate in rates.values():
        if rate is not None and rate <= 0:
            raise ValueError("bandwidth must be positive")

    def latency(kind: IoKind, nbytes: int) -> float:
        rate = rates[kind]
        return fixed_seconds + (nbytes / rate if rate else 0.0)

    return latency


def _no_latency(kind: IoKind, nbytes: int) -> float:
    return 0.0


def _never_fail(kind: IoKind, op_id: int, nbytes: int) -> bool:
    return False


def _always_cancellable(kind: IoKind, op_id: int) -> bool:
    return True


@dataclass(slots=True)
class _Op:
    op_id: int
    kind: IoKind
    extent: Extent
    start: int  # byte offset inside the reservation
    nbytes: int
    buffer: memoryview  # src of a write, dst of a read
    submit_time: float
    due: float
    fails: bool


@dataclass(frozen=True, slots=True)
class MemoryBackendStats:
    submitted: int
    done: int
    failed: int
    cancelled: int
    cancel_refused: int
    in_flight: int
    bytes_read: int
    bytes_written: int


def _as_bytes(data: Any) -> memoryview:
    view = memoryview(data)
    return view if view.format == "B" and view.ndim == 1 else view.cast("B")


class MemoryBackend:
    """``TierBackend`` over a ``bytearray``; see the module docstring for the model."""

    owner = Owner.STORAGE_MEMORY

    def __init__(
        self,
        capacity_bytes: int,
        *,
        tier: Tier = Tier.CPU,
        alignment: int = 64,
        clock: Callable[[], float] = time.monotonic,
        latency: Latency | None = None,
        fail: FailurePredicate | None = None,
        can_cancel: CancelPredicate | None = None,
    ) -> None:
        self.tier = tier
        self._allocator = ExtentAllocator(capacity_bytes, alignment=alignment)
        self._arena = memoryview(bytearray(capacity_bytes))
        self._clock = clock
        self._latency = latency or _no_latency
        self._fail = fail or _never_fail
        self._can_cancel = can_cancel or _always_cancellable
        self._lock = threading.Lock()
        self._live: dict[int, Extent] = {}  # extent offset -> live extent
        self._ops: dict[int, _Op] = {}
        self._due: list[tuple[float, int]] = []  # heap of (due, op_id); cancelled ops stay as tombstones
        self._ready: deque[Completion] = deque()  # completions waiting to be polled
        self._in_flight: dict[int, int] = {}  # extent offset -> pending operations
        self._next_op = 1
        self._closed = False
        self._submitted = self._done = self._failed = self._cancelled = 0
        self._cancel_refused = 0
        self._bytes_read = self._bytes_written = 0

    # ------------------------------------------------------- TierBackend API

    def reserve(self, nbytes: int) -> Reservation | None:
        with self._lock:
            self._require_open()
            extent = self._allocator.allocate(nbytes)
            if extent is None:
                return None
            self._live[extent.offset] = extent
            return Reservation(location=extent.offset, nbytes=extent.length, serial=extent.serial)

    def release(self, reservation: Reservation) -> None:
        with self._lock:
            extent = self._live_extent(reservation, "release")
            if self._in_flight.get(extent.offset):
                raise TierError(f"{reservation!r} still has operations in flight")
            self._allocator.free(extent)
            del self._live[extent.offset]

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0) -> int:
        source = _as_bytes(src)
        return self._submit(IoKind.WRITE, reservation, source, offset, source.nbytes)

    def submit_read(
        self, reservation: Reservation, dst: Any, offset: int = 0, nbytes: int | None = None
    ) -> int:
        target = _as_bytes(dst)
        if target.readonly:
            raise TypeError("the read destination must be writable")
        if nbytes is None:
            nbytes = target.nbytes
        if nbytes > target.nbytes:
            raise ValueError(f"destination holds {target.nbytes} bytes, {nbytes} requested")
        return self._submit(IoKind.READ, reservation, target[:nbytes], offset, nbytes)

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        with self._lock:
            self._complete_due(self._clock())
            out: list[Completion] = []
            while self._ready and (max_items is None or len(out) < max_items):
                out.append(self._ready.popleft())
            return out

    def cancel(self, op_id: int) -> bool:
        with self._lock:
            op = self._ops.get(op_id)
            if op is None:
                return False
            now = self._clock()
            if now >= op.due or not self._can_cancel(op.kind, op_id):
                self._cancel_refused += 1
                return False
            del self._ops[op_id]  # its heap entry becomes a tombstone
            self._finish(op, IoStatus.CANCELLED, now, None)
            return True

    def usage(self) -> TierUsage:
        stats = self._allocator.stats()
        return TierUsage(
            capacity_bytes=stats.capacity,
            allocated_bytes=stats.allocated_bytes,
            free_bytes=stats.free_bytes,
        )

    def close(self) -> None:
        """Refuse new work and finish every operation in flight immediately.

        Their completions (``done_time`` is still each operation's ``due``)
        stay available to ``poll_completions``; reservations stay allocated
        until released.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._complete_due(float("inf"))

    # ---------------------------------------------------- AddressableTier API

    def view(self, reservation: Reservation, offset: int = 0, nbytes: int | None = None) -> memoryview:
        """Writable view of reserved bytes for synchronous cross-tier copies.

        The view bypasses the operation queue; the caller must not use it on a
        range with operations in flight.
        """
        with self._lock:
            extent = self._live_extent(reservation, "view")
            if nbytes is None:
                nbytes = extent.length - offset
            self._check_range(extent, offset, nbytes)
            return self._arena[extent.offset + offset : extent.offset + offset + nbytes]

    # ----------------------------------------------------------- diagnostics

    def stats(self) -> MemoryBackendStats:
        with self._lock:
            return MemoryBackendStats(
                submitted=self._submitted,
                done=self._done,
                failed=self._failed,
                cancelled=self._cancelled,
                cancel_refused=self._cancel_refused,
                in_flight=len(self._ops),
                bytes_read=self._bytes_read,
                bytes_written=self._bytes_written,
            )

    def check_invariants(self) -> None:
        with self._lock:
            self._allocator.check_invariants()
            pending: dict[int, int] = {}
            for op in self._ops.values():
                pending[op.extent.offset] = pending.get(op.extent.offset, 0) + 1
            if pending != {k: v for k, v in self._in_flight.items() if v}:
                raise TierError("in-flight counters disagree with pending operations")
            if self._live != {e.offset: e for e in self._allocator.live_extents()}:
                raise TierError("reservation table disagrees with the allocator")

    # ------------------------------------------------------------- internal

    def _submit(
        self, kind: IoKind, reservation: Reservation, buffer: memoryview, offset: int, nbytes: int
    ) -> int:
        with self._lock:
            self._require_open()
            extent = self._live_extent(reservation, f"submit a {kind.value} to")
            self._check_range(extent, offset, nbytes)
            op_id = self._next_op
            self._next_op += 1
            now = self._clock()
            delay = self._latency(kind, nbytes)
            if delay < 0:
                raise ValueError("latency must be nonnegative")
            op = _Op(
                op_id=op_id,
                kind=kind,
                extent=extent,
                start=offset,
                nbytes=nbytes,
                buffer=buffer,
                submit_time=now,
                due=now + delay,
                fails=bool(self._fail(kind, op_id, nbytes)),
            )
            self._ops[op_id] = op
            heapq.heappush(self._due, (op.due, op_id))
            self._in_flight[extent.offset] = self._in_flight.get(extent.offset, 0) + 1
            self._submitted += 1
            return op_id

    def _complete_due(self, now: float) -> None:
        while self._due and self._due[0][0] <= now:
            due, op_id = heapq.heappop(self._due)
            op = self._ops.pop(op_id, None)
            if op is None:
                continue  # cancelled earlier
            start = op.extent.offset + op.start
            stored = self._arena[start : start + op.nbytes]
            if op.fails:
                target = stored if op.kind is IoKind.WRITE else op.buffer
                target[:] = bytes([POISON]) * op.nbytes
                self._finish(op, IoStatus.FAILED, due, f"injected {op.kind.value} failure")
                continue
            if op.kind is IoKind.WRITE:
                stored[:] = op.buffer
                self._bytes_written += op.nbytes
            else:
                op.buffer[:] = stored
                self._bytes_read += op.nbytes
            self._finish(op, IoStatus.DONE, due, None)

    def _finish(self, op: _Op, status: IoStatus, done_time: float, error: str | None) -> None:
        remaining = self._in_flight[op.extent.offset] - 1
        if remaining:
            self._in_flight[op.extent.offset] = remaining
        else:
            del self._in_flight[op.extent.offset]
        if status is IoStatus.DONE:
            self._done += 1
        elif status is IoStatus.FAILED:
            self._failed += 1
        else:
            self._cancelled += 1
        self._ready.append(
            Completion(
                op_id=op.op_id,
                kind=op.kind,
                status=status,
                nbytes=op.nbytes,
                submit_time=op.submit_time,
                done_time=done_time,
                error=error,
            )
        )

    def _live_extent(self, reservation: Reservation, action: str) -> Extent:
        if not isinstance(reservation, Reservation) or not isinstance(reservation.location, int):
            raise StaleReservationError(f"cannot {action} {reservation!r}: not a memory reservation")
        live = self._live.get(reservation.location)
        if live is not None and (live.length, live.serial) == (reservation.nbytes, reservation.serial):
            return live
        raise StaleReservationError(f"cannot {action} {reservation!r}: not a live reservation")

    def _check_range(self, extent: Extent, offset: int, nbytes: int) -> None:
        if offset < 0 or nbytes < 0 or offset + nbytes > extent.length:
            raise ValueError(
                f"range [{offset}, {offset + nbytes}) is outside the reservation [0, {extent.length})"
            )

    def _require_open(self) -> None:
        if self._closed:
            raise TierError("the backend is closed")
