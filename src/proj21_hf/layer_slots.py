"""GPU layer slots for mode B: the GPU tier of the unified allocator.

``LayerSlotBackend`` implements ``proj21_core.tiers.TierBackend`` over one
device byte buffer, with ``Owner.HF_LAYER_SLOTS`` (docs/ARCHITECTURE.md
section 3: HF's GPU layer slots belong to ``proj21_hf``). The buffer is split
into ``slots`` equal slots, each with its own ``ExtentAllocator``, plus an
optional resident region of ``resident_bytes`` (B3's resident layers, index
``resident_slot``); ``reserve`` takes space from the region chosen with
``using`` (B0/B1 use one slot, B2/B3 two: the layer being computed and the
next one). The allocator's ``reserve`` / ``release`` rules and ``usage()``
work as for every other tier.

The backend is deliberately not host-addressable: the allocator then hands it
a host view of the CPU master copy and it performs the H2D (``submit_write``)
or D2H (``submit_read``) copy itself. The adapter that owns the slots reads
and writes its own device memory through ``tensor``.

Synchronous mode (B0/B1, ``asynchronous=False``). ``submit_*`` copies on the
current stream, waits for the device when it is a GPU, and queues a ``DONE``
completion for the next ``poll_completions``.

Asynchronous mode (B2). On CUDA, H2D copies run on one side stream and D2H
copies on another, each followed by a timing event; ``poll_completions``
reports an operation once its event has completed, without waiting, and
``wait(op_id)`` blocks until it has. Ordering rules (DEVELOPMENT.md section
5.1):

* A D2H first waits for an event recorded on the current (compute) stream at
  submission, so it reads what the compute stream wrote into the slot.
* ``release`` records an event on the current stream: everything the compute
  stream queued against the bytes so far. An H2D into those bytes waits for
  it, so a slot is not overwritten before its readers are done; ``tensor``
  makes the current stream wait for it too if the stream changed. The bytes
  are reusable at once on the host side. D2H readers need nothing extra: the
  allocator releases a source only after its copies completed.
* An H2D does not wait for other compute work: the allocator only writes into
  reservations nobody else uses. Consumers must not use the bytes before the
  operation completed (``poll_completions`` or ``wait``).

On a CPU device the asynchronous mode is emulated for development and tests:
each copy is queued and only runs when it is waited for (``wait`` runs it and
every earlier copy in the same direction) or, with ``run_on_poll``, at the
next ``poll_completions``. A consumer that skips a wait reads stale bytes, so
missing dependencies show up as wrong numbers.

Times. ``submit_time`` is the clock when the copy was submitted. ``done_time``
is when the copy actually finished: in synchronous mode and in the CPU
emulation the clock right after it ran; on CUDA the operation's event read
after the fact, as an offset from an anchor event whose clock reading was
taken when the backend was created (``recalibrate`` takes a new one; it
synchronizes, so call it outside timed regions). ``cancel`` always returns
``False``: a submitted copy cannot be taken back.

Counters. Every ``submit_*`` is one device copy; ``counters()`` gives the
copies, bytes and CUDA events (one per asynchronous copy, one per release
fence, one per D2H ordering point) submitted so far. Copies are per block, so
their number and size show the per-copy overhead next to the bandwidth.

Not thread-safe: one serial caller, like the allocator.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import itertools
from typing import Any, Callable, Iterator

import torch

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
from proj21_storage.extent import Extent, ExtentAllocator


def _host_bytes(data: Any, *, writable: bool) -> memoryview:
    view = memoryview(data)
    view = view if view.format == "B" and view.ndim == 1 else view.cast("B")
    if writable and view.readonly:
        raise TypeError("the read destination must be writable")
    return view


def _as_tensor(view: memoryview) -> torch.Tensor:
    """A uint8 CPU tensor sharing ``view``'s memory (pinned if the memory is)."""
    if view.readonly:
        view = memoryview(bytearray(view))  # torch.frombuffer wants writable memory
    return torch.frombuffer(view, dtype=torch.uint8)


@dataclass
class _Op:
    """A submitted asynchronous copy."""

    op_id: int
    kind: IoKind
    nbytes: int
    submit_time: float
    location: int                   # the reservation it copies into or out of
    run: Callable[[], None] | None  # CPU emulation: the copy still to run
    event: Any = None               # CUDA: completes when the copy has
    keep: Any = None                # host memory the copy uses, alive until done


@dataclass
class _Fence:
    """Compute work queued against device bytes ``[start, end)`` before release."""

    start: int
    end: int
    event: Any
    stream: Any


class LayerSlotBackend:
    """GPU tier of mode B; see the module docstring."""

    tier = Tier.GPU
    owner = Owner.HF_LAYER_SLOTS

    def __init__(self, capacity_bytes: int, *, device: str | torch.device = "cuda",
                 slots: int = 1, resident_bytes: int = 0, asynchronous: bool = False,
                 run_on_poll: bool = False, alignment: int = 256,
                 clock: Callable[[], float] = default_clock) -> None:
        if slots < 1:
            raise ValueError("slots must be at least 1")
        slot_bytes = capacity_bytes // slots // alignment * alignment
        if slot_bytes <= 0:
            raise ValueError(f"{capacity_bytes} bytes cannot hold {slots} slots of {alignment}-byte units")
        resident_bytes = resident_bytes // alignment * alignment
        sizes = [slot_bytes] * slots + ([resident_bytes] if resident_bytes > 0 else [])
        self.buffer = torch.zeros(sum(sizes), dtype=torch.uint8, device=torch.device(device))
        self.device = self.buffer.device  # concrete, e.g. cuda:0 rather than cuda
        self.slot_bytes = slot_bytes
        self.slot_count = slots
        self.resident_slot: int | None = slots if resident_bytes > 0 else None
        self.asynchronous = asynchronous
        self.run_on_poll = run_on_poll
        self.active = 0
        self._bases = [i * slot_bytes for i in range(len(sizes))]
        self._slots = [ExtentAllocator(size, alignment=alignment) for size in sizes]
        self._clock = clock
        self._live: dict[int, tuple[int, Extent]] = {}  # global offset -> (slot, extent)
        self._inflight: dict[int, int] = {}  # global offset -> asynchronous copies not yet finished
        self._ready: deque[Completion] = deque()
        self._queues: dict[IoKind, deque[_Op]] = {IoKind.WRITE: deque(), IoKind.READ: deque()}
        self._fences: list[_Fence] = []
        self._op_ids = itertools.count(1)
        self._closed = False
        self.bytes_h2d = 0
        self.bytes_d2h = 0
        self.copies_h2d = 0  # submitted copies (one device copy each)
        self.copies_d2h = 0
        self.events = 0      # CUDA events recorded for copies, fences and D2H ordering
        self._cuda_async = asynchronous and self.device.type == "cuda"
        if self._cuda_async:
            self._streams = {IoKind.WRITE: torch.cuda.Stream(self.device),
                             IoKind.READ: torch.cuda.Stream(self.device)}
            self.recalibrate()

    # ------------------------------------------------------- TierBackend API

    def reserve(self, nbytes: int) -> Reservation | None:
        """Space in the active slot (see ``using``), or ``None``."""
        self._require_open()
        extent = self._slots[self.active].allocate(nbytes)
        if extent is None:
            return None
        location = self._bases[self.active] + extent.offset
        self._live[location] = (self.active, extent)
        return Reservation(location=location, nbytes=extent.length, serial=extent.serial)

    def release(self, reservation: Reservation) -> None:
        """Free a reservation. ``TierError`` if a copy into or out of it has
        not finished (TierBackend contract): its space must not be handed to
        another owner while the copy can still write or read it."""
        slot, extent = self._extent(reservation, "release")
        start = self._bases[slot] + extent.offset
        if self._inflight.get(start):
            self._collect(run=False)  # CUDA: copies done on the device but not yet collected
            if self._inflight.get(start):
                raise TierError(f"cannot release {reservation!r}: {self._inflight[start]} copies in flight")
        if self._cuda_async:
            self._fence(start, extent.length)
        self._slots[slot].free(extent)
        del self._live[start]

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0) -> int:
        """H2D: copy host bytes ``src`` into the slot at ``offset``."""
        self._require_open()
        source = _host_bytes(src, writable=False)
        start = self._span(reservation, "write to", offset, source.nbytes)
        submitted = self._clock()
        self.bytes_h2d += source.nbytes
        self.copies_h2d += 1
        if not self.asynchronous:
            if source.nbytes:
                self.buffer[start:start + source.nbytes].copy_(_as_tensor(source))
                self._sync()
            return self._done(IoKind.WRITE, source.nbytes, submitted)
        if source.readonly:
            source = memoryview(bytearray(source))  # kept until the copy ran

        def copy() -> None:
            if source.nbytes:
                self.buffer[start:start + source.nbytes].copy_(_as_tensor(source), non_blocking=True)

        waits = [f.event for f in self._fences if f.start < start + source.nbytes and start < f.end]
        return self._launch(IoKind.WRITE, source.nbytes, submitted, copy, source, waits, start - offset)

    def submit_read(self, reservation: Reservation, dst: Any, offset: int = 0,
                    nbytes: int | None = None) -> int:
        """D2H: copy ``nbytes`` slot bytes from ``offset`` into host memory ``dst``."""
        self._require_open()
        target = _host_bytes(dst, writable=True)
        if nbytes is None:
            nbytes = target.nbytes
        if not 0 <= nbytes <= target.nbytes:
            raise ValueError(f"destination holds {target.nbytes} bytes, {nbytes} requested")
        start = self._span(reservation, "read from", offset, nbytes)
        submitted = self._clock()
        self.bytes_d2h += nbytes
        self.copies_d2h += 1

        def copy() -> None:
            if nbytes:
                torch.frombuffer(target[:nbytes], dtype=torch.uint8).copy_(
                    self.buffer[start:start + nbytes], non_blocking=self.asynchronous)

        if not self.asynchronous:
            copy()
            self._sync()
            return self._done(IoKind.READ, nbytes, submitted)

        waits = []
        if self._cuda_async:  # read what the compute stream wrote
            produced = torch.cuda.Event()
            produced.record(torch.cuda.current_stream(self.device))
            self.events += 1
            waits.append(produced)
        return self._launch(IoKind.READ, nbytes, submitted, copy, target, waits, start - offset)

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        self._collect(run=self.run_on_poll)
        out: list[Completion] = []
        while self._ready and (max_items is None or len(out) < max_items):
            out.append(self._ready.popleft())
        return out

    def cancel(self, op_id: int) -> bool:
        """Always ``False``: a submitted copy runs to the end."""
        return False

    def usage(self) -> TierUsage:
        stats = [slot.stats() for slot in self._slots]
        return TierUsage(capacity_bytes=sum(s.capacity for s in stats),
                         allocated_bytes=sum(s.allocated_bytes for s in stats),
                         free_bytes=sum(s.free_bytes for s in stats),
                         largest_free=stats[self.active].largest_free)  # what reserve can give

    def close(self) -> None:
        """Refuse new work; copies already submitted finish and can be polled."""
        self._closed = True

    # --------------------------------------------------------- owner access

    @contextmanager
    def using(self, slot: int) -> Iterator[None]:
        """Make ``reserve`` take space from ``slot`` (a slot index or
        ``resident_slot``) inside the block."""
        if not 0 <= slot < len(self._slots):
            raise ValueError(f"slot {slot} out of range [0, {len(self._slots)})")
        previous, self.active = self.active, slot
        try:
            yield
        finally:
            self.active = previous

    def slot_of(self, reservation: Reservation) -> int:
        """The slot ``reservation`` lies in."""
        return self._extent(reservation, "locate")[0]

    def tensor(self, reservation: Reservation, offset: int = 0, nbytes: int | None = None) -> torch.Tensor:
        """The slot bytes of ``reservation`` as a uint8 device tensor view, for
        the current stream (it waits for releases recorded on another stream)."""
        _, extent = self._extent(reservation, "view")
        if nbytes is None:
            nbytes = extent.length - offset
        start = self._span(reservation, "view", offset, nbytes)
        if self._cuda_async and self._fences:
            stream = torch.cuda.current_stream(self.device)
            for fence in self._fences:
                if fence.stream != stream and fence.start < start + nbytes and start < fence.end:
                    stream.wait_event(fence.event)
        return self.buffer[start:start + nbytes]

    def wait(self, op_id: int) -> None:
        """Block until operation ``op_id`` has finished (nothing if it has).
        Its completion is still reported by ``poll_completions``."""
        for queue in self._queues.values():
            for op in queue:
                if op.op_id == op_id:
                    if op.event is not None:
                        op.event.synchronize()
                    else:
                        while queue and queue[0].op_id != op_id:
                            self._finish(queue.popleft())
                        self._finish(queue.popleft())
                    self._collect(run=False)
                    return

    def synchronize(self) -> None:
        """Block until every submitted copy has finished."""
        for queue in self._queues.values():
            if queue:
                self.wait(queue[-1].op_id)

    def pending(self) -> int:
        """Copies submitted and not finished yet."""
        self._collect(run=False)
        return sum(len(queue) for queue in self._queues.values())

    def counters(self) -> dict[str, int]:
        """Copies, bytes and CUDA events submitted so far (the per-copy
        overhead the bench reports next to bandwidth)."""
        return dict(copies_h2d=self.copies_h2d, copies_d2h=self.copies_d2h, bytes_h2d=self.bytes_h2d,
                    bytes_d2h=self.bytes_d2h, events=self.events)

    def recalibrate(self) -> None:
        """Take a new CUDA time anchor (synchronizes; asynchronous CUDA only)."""
        if not self._cuda_async:
            return
        anchor = torch.cuda.Event(enable_timing=True)
        anchor.record(self._streams[IoKind.WRITE])
        anchor.synchronize()
        self._anchor, self._anchor_time = anchor, self._clock()

    # ------------------------------------------------------------- internal

    def _launch(self, kind: IoKind, nbytes: int, submitted: float, copy: Callable[[], None],
                keep: Any, waits: list[Any], location: int) -> int:
        op = _Op(next(self._op_ids), kind, nbytes, submitted, location, None, keep=keep)
        self._inflight[location] = self._inflight.get(location, 0) + 1
        if self._cuda_async:
            stream = self._streams[kind]
            with torch.cuda.stream(stream):
                for event in waits:
                    stream.wait_event(event)
                copy()
                op.event = torch.cuda.Event(enable_timing=True)
                op.event.record(stream)
                self.events += 1
        else:
            op.run = copy
        self._queues[kind].append(op)
        return op.op_id

    def _collect(self, *, run: bool) -> None:
        """Move finished copies (CUDA: completed events; CPU emulation: all
        queued ones when ``run``) to the completion queue, in order per stream."""
        for queue in self._queues.values():
            while queue and (queue[0].event.query() if queue[0].event is not None
                             else run or queue[0].run is None):
                self._finish(queue.popleft())

    def _finish(self, op: _Op) -> None:
        left = self._inflight[op.location] - 1
        if left:
            self._inflight[op.location] = left
        else:
            del self._inflight[op.location]
        if op.event is not None:
            op.event.synchronize()  # already complete when collected; cheap
            done = self._anchor_time + self._anchor.elapsed_time(op.event) / 1000.0
        else:
            if op.run is not None:
                with torch.inference_mode():  # tensors made there may be inference tensors
                    op.run()
                op.run = None
            done = self._clock()
        self._ready.append(Completion(op.op_id, op.kind, IoStatus.DONE, op.nbytes, op.submit_time, done))

    def _fence(self, start: int, nbytes: int) -> None:
        stream = torch.cuda.current_stream(self.device)
        event = torch.cuda.Event()
        event.record(stream)
        self.events += 1
        if len(self._fences) >= 64:
            self._fences = [f for f in self._fences if not f.event.query()]
        self._fences.append(_Fence(start, start + nbytes, event, stream))

    def _extent(self, reservation: Reservation, action: str) -> tuple[int, Extent]:
        entry = None
        if isinstance(reservation, Reservation) and isinstance(reservation.location, int):
            entry = self._live.get(reservation.location)
        if entry is None or (entry[1].length, entry[1].serial) != (reservation.nbytes, reservation.serial):
            raise StaleReservationError(f"cannot {action} {reservation!r}: not a live slot reservation")
        return entry

    def _span(self, reservation: Reservation, action: str, offset: int, nbytes: int) -> int:
        _, extent = self._extent(reservation, action)
        if offset < 0 or nbytes < 0 or offset + nbytes > extent.length:
            raise ValueError(f"range [{offset}, {offset + nbytes}) is outside the reservation "
                             f"[0, {extent.length})")
        return reservation.location + offset  # type: ignore[operator]

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    def _done(self, kind: IoKind, nbytes: int, submitted: float) -> int:
        op_id = next(self._op_ids)
        self._ready.append(Completion(op_id, kind, IoStatus.DONE, nbytes, submitted, self._clock()))
        return op_id

    def _require_open(self) -> None:
        if self._closed:
            raise TierError("the layer slot backend is closed")
