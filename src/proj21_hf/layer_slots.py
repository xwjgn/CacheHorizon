"""GPU layer slots for mode B: the GPU tier of the unified allocator.

``LayerSlotBackend`` implements ``proj21_core.tiers.TierBackend`` over one
device byte buffer, with ``Owner.HF_LAYER_SLOTS`` (docs/ARCHITECTURE.md
section 3: HF's GPU layer slots belong to ``proj21_hf``). Space comes from an
``ExtentAllocator``, so the allocator's ``reserve`` / ``release`` rules and
``usage()`` work as for every other tier.

The backend is deliberately not host-addressable: the allocator then hands it
a host view of the CPU master copy and it performs the H2D (``submit_write``)
or D2H (``submit_read``) copy itself, on CPU and CUDA alike. The adapter that
owns the slots reads and writes its own device memory through ``tensor``.

Timing (B0). Copies are synchronous: ``submit_*`` copies, waits for the device
when it is a GPU, and queues a ``DONE`` completion reported by the next
``poll_completions``; ``done_time`` is the clock reading after the copy.
``cancel`` therefore always returns ``False``. B2 replaces this with copies on
a side stream and completion by CUDA event.

Not thread-safe: one serial caller, like the allocator.
"""

from __future__ import annotations

from collections import deque
import itertools
import time
from typing import Any, Callable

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


class LayerSlotBackend:
    """GPU tier of mode B; see the module docstring."""

    tier = Tier.GPU
    owner = Owner.HF_LAYER_SLOTS

    def __init__(self, capacity_bytes: int, *, device: str | torch.device = "cuda",
                 alignment: int = 256, clock: Callable[[], float] = time.monotonic) -> None:
        self.buffer = torch.zeros(capacity_bytes, dtype=torch.uint8, device=torch.device(device))
        self.device = self.buffer.device  # concrete, e.g. cuda:0 rather than cuda
        self._allocator = ExtentAllocator(capacity_bytes, alignment=alignment)
        self._clock = clock
        self._live: dict[int, Extent] = {}
        self._ready: deque[Completion] = deque()
        self._op_ids = itertools.count(1)
        self._closed = False
        self.bytes_h2d = 0
        self.bytes_d2h = 0

    # ------------------------------------------------------- TierBackend API

    def reserve(self, nbytes: int) -> Reservation | None:
        self._require_open()
        extent = self._allocator.allocate(nbytes)
        if extent is None:
            return None
        self._live[extent.offset] = extent
        return Reservation(location=extent.offset, nbytes=extent.length, serial=extent.serial)

    def release(self, reservation: Reservation) -> None:
        extent = self._extent(reservation, "release")
        self._allocator.free(extent)
        del self._live[extent.offset]

    def submit_write(self, reservation: Reservation, src: Any, offset: int = 0) -> int:
        """H2D: copy host bytes ``src`` into the slot at ``offset``."""
        self._require_open()
        source = _host_bytes(src, writable=False)
        start = self._span(self._extent(reservation, "write to"), offset, source.nbytes)
        submitted = self._clock()
        if source.nbytes:
            self.buffer[start:start + source.nbytes].copy_(_as_tensor(source))
            self._sync()
        self.bytes_h2d += source.nbytes
        return self._done(IoKind.WRITE, source.nbytes, submitted)

    def submit_read(self, reservation: Reservation, dst: Any, offset: int = 0,
                    nbytes: int | None = None) -> int:
        """D2H: copy ``nbytes`` slot bytes from ``offset`` into host memory ``dst``."""
        self._require_open()
        target = _host_bytes(dst, writable=True)
        if nbytes is None:
            nbytes = target.nbytes
        if not 0 <= nbytes <= target.nbytes:
            raise ValueError(f"destination holds {target.nbytes} bytes, {nbytes} requested")
        start = self._span(self._extent(reservation, "read from"), offset, nbytes)
        submitted = self._clock()
        if nbytes:
            torch.frombuffer(target[:nbytes], dtype=torch.uint8).copy_(self.buffer[start:start + nbytes])
            self._sync()
        self.bytes_d2h += nbytes
        return self._done(IoKind.READ, nbytes, submitted)

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        out: list[Completion] = []
        while self._ready and (max_items is None or len(out) < max_items):
            out.append(self._ready.popleft())
        return out

    def cancel(self, op_id: int) -> bool:
        """Always ``False``: every copy has finished when ``submit_*`` returns."""
        return False

    def usage(self) -> TierUsage:
        stats = self._allocator.stats()
        return TierUsage(capacity_bytes=stats.capacity, allocated_bytes=stats.allocated_bytes,
                         free_bytes=stats.free_bytes, largest_free=stats.largest_free)

    def close(self) -> None:
        """Refuse new work; queued completions can still be polled."""
        self._closed = True

    # --------------------------------------------------------- owner access

    def tensor(self, reservation: Reservation, offset: int = 0, nbytes: int | None = None) -> torch.Tensor:
        """The slot bytes of ``reservation`` as a uint8 device tensor view."""
        extent = self._extent(reservation, "view")
        if nbytes is None:
            nbytes = extent.length - offset
        start = self._span(extent, offset, nbytes)
        return self.buffer[start:start + nbytes]

    # ------------------------------------------------------------- internal

    def _extent(self, reservation: Reservation, action: str) -> Extent:
        extent = None
        if isinstance(reservation, Reservation) and isinstance(reservation.location, int):
            extent = self._live.get(reservation.location)
        if extent is None or (extent.length, extent.serial) != (reservation.nbytes, reservation.serial):
            raise StaleReservationError(f"cannot {action} {reservation!r}: not a live slot reservation")
        return extent

    @staticmethod
    def _span(extent: Extent, offset: int, nbytes: int) -> int:
        if offset < 0 or nbytes < 0 or offset + nbytes > extent.length:
            raise ValueError(f"range [{offset}, {offset + nbytes}) is outside the reservation "
                             f"[0, {extent.length})")
        return extent.offset + offset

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
