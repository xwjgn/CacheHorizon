"""CPU physical page pool and bounded pinned staging pool.

``proj21_storage`` owns both (docs/ARCHITECTURE.md section 3). Mode B takes its
CPU master copies from ``CpuPagePool``. ``StagingPool`` is the bounded bounce
buffer for transfers whose host side is not pinned pool memory; nothing uses
it yet (mode B copies straight from its pinned pool, and the P1 SSD backend
reads into the CPU pool directly). In mode A the CPU primary tier belongs to
vLLM's CPU manager, and this pool does not allocate it.

Memory backends (``backend=``):

``"bytearray"``  plain Python memory; needs nothing, so allocator tests run
                 on any machine.
``"torch"``      one ``torch.uint8`` CPU tensor, not pinned.
``"pinned"``     one page-locked ``torch.uint8`` tensor (needs CUDA): plain
                 host memory registered with ``cudaHostRegister``, so exactly
                 the arena's pages are locked. (``pin_memory=True`` goes
                 through PyTorch's caching host allocator, which rounds every
                 allocation up to a power of two: a 4.75 GiB arena would lock
                 8 GiB.) If registration fails, it falls back to that.
``"auto"``       ``"pinned"`` when torch sees CUDA, ``"torch"`` when only torch
                 is installed, otherwise ``"bytearray"``.

torch is imported only inside functions, so importing this module never
requires it. Every backend exposes the arena as one writable ``memoryview``;
the torch backends also expose tensor slices for device copies.

Use-after-free: data access checks that the handle is still live, but a
``memoryview`` or tensor slice obtained earlier stays usable after ``free``.
The caller (the core lifecycle) must wait for readers and in-flight copies
before freeing, as DEVELOPMENT.md section 3.2 requires.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
import mmap
import threading
from typing import Any, Iterator
import weakref

from ._buffers import as_bytes
from .errors import InvalidFreeError, StaleAllocationError
from .size_class import (
    DEFAULT_SLAB_BYTES,
    PageHandle,
    SizeClassAllocator,
    SizeClassStats,
)

BACKENDS = ("auto", "bytearray", "torch", "pinned")


def resolve_backend(backend: str) -> str:
    """Turn ``"auto"`` into a concrete backend; validate the others."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "bytearray":
        return backend
    try:
        import torch
    except ImportError:
        if backend == "auto":
            return "bytearray"
        raise
    if backend == "auto":
        return "pinned" if torch.cuda.is_available() else "torch"
    return backend


def memoryview_at(address: int, nbytes: int, owner: Any = None) -> memoryview:
    """Writable byte ``memoryview`` over ``nbytes`` of host memory at ``address``.

    ``owner`` is kept alive for as long as the view (and its slices) exist.
    """
    array = (ctypes.c_ubyte * nbytes).from_address(address)
    # ctypes does not keep the real owner alive by itself.
    setattr(array, "_owner", owner)
    return memoryview(array).cast("B")


def _cudart() -> Any:
    import torch

    return torch.cuda.cudart()


def _clear_cuda_error() -> None:
    """Consume the error a failed runtime call left as the thread's last
    error; otherwise the next kernel launch check would raise it. (torch
    exposes no ``cudaGetLastError``; a launch check calls it.)"""
    import torch

    try:
        torch.empty(1, device="cuda").zero_()
    except RuntimeError:
        pass


def _unregister(raw: Any, address: int) -> None:
    """Unlock a registered range once its arena is gone (``weakref.finalize``
    keeps ``raw``, the memory, alive until this returns). Copies still in
    flight may read the range, so the device is synchronized first."""
    try:
        import torch

        torch.cuda.synchronize()
    except Exception:  # noqa: BLE001 - CUDA already gone (interpreter shutdown)
        pass
    try:
        if int(_cudart().cudaHostUnregister(address)) != 0:
            _clear_cuda_error()
    except Exception:  # noqa: BLE001 - nothing left to unlock
        pass


def _registered_tensor(torch: Any, nbytes: int) -> tuple[Any, Any, int, int] | None:
    """``nbytes`` of plain host memory, page-locked with ``cudaHostRegister``:
    (tensor, its backing allocation, registered address, registered bytes),
    or ``None`` if registration is unavailable or refused. The registered
    range is whole pages inside an allocation of its own, so it never
    overlaps another registered range."""
    page = mmap.PAGESIZE
    length = -(-nbytes // page) * page
    raw = torch.empty(length + page, dtype=torch.uint8)
    start = -raw.data_ptr() % page
    address = raw.data_ptr() + start
    # PyTorch checks the storage base for pinning, so start the storage at the registered page.
    buffer = memoryview_at(address, nbytes, raw)
    tensor = torch.frombuffer(buffer, dtype=torch.uint8)
    try:
        status = int(_cudart().cudaHostRegister(address, length, 0))
    except Exception:  # noqa: BLE001 - no CUDA runtime: let pin_memory report it
        return None
    if status != 0:
        _clear_cuda_error()
        return None
    return tensor, raw, address, length


class HostArena:
    """One contiguous host buffer exposed as a ``memoryview`` (and a tensor).

    ``locked_bytes`` is the page-locked memory the arena holds: 0 when not
    pinned, its pages when registered, the next power of two when it fell
    back to PyTorch's caching host allocator (``pin_method``)."""

    def __init__(self, nbytes: int, backend: str = "auto") -> None:
        if nbytes <= 0:
            raise ValueError("arena size must be positive")
        self.nbytes = nbytes
        self.backend = resolve_backend(backend)
        self.tensor: Any = None
        self.pin_method: str | None = None
        self.locked_bytes = 0
        if self.backend == "bytearray":
            self.memory = memoryview(bytearray(nbytes))
            return
        import torch

        registered = _registered_tensor(torch, nbytes) if self.backend == "pinned" else None
        if registered is not None:
            self.tensor, raw, address, self.locked_bytes = registered
            self.pin_method = "register"
            weakref.finalize(self, _unregister, raw, address)
        elif self.backend == "pinned":
            self.tensor = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            self.pin_method = "caching"
            self.locked_bytes = 1 << (nbytes - 1).bit_length()
        else:
            self.tensor = torch.empty(nbytes, dtype=torch.uint8)
        self.memory = memoryview_at(self.tensor.data_ptr(), nbytes, self.tensor)

    @property
    def pinned(self) -> bool:
        return self.tensor is not None and bool(self.tensor.is_pinned())

    def view(self, offset: int, nbytes: int) -> memoryview:
        return self.memory[offset : offset + nbytes]

    def tensor_view(self, offset: int, nbytes: int) -> Any:
        if self.tensor is None:
            raise RuntimeError("the bytearray backend has no tensor view; use a torch backend")
        return self.tensor.narrow(0, offset, nbytes)


class CpuPagePool:
    """Size-class CPU page pool backed by one host arena.

    Callers: the mode B cache (CPU master copies) and the core allocator
    through a CPU ``TierBackend``. Ownership: a ``PageHandle`` belongs to the
    caller until passed to ``free``. Failure semantics: ``allocate`` returns
    ``None`` when the pool is full; ``free`` of a non-live handle raises
    ``InvalidFreeError``; data access through a non-live handle raises
    ``StaleAllocationError``; access outside ``[0, requested)`` raises
    ``ValueError``, so padding is never read or written as payload.
    """

    def __init__(
        self,
        capacity_bytes: int,
        *,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        class_sizes: tuple[int, ...] | list[int] | None = None,
        min_class: int = 4096,
        keep_empty_slabs: int = 1,
        backend: str = "auto",
    ) -> None:
        self.allocator = SizeClassAllocator(
            capacity_bytes,
            slab_bytes=slab_bytes,
            class_sizes=class_sizes,
            min_class=min_class,
            keep_empty_slabs=keep_empty_slabs,
        )
        self.arena = HostArena(capacity_bytes, backend)

    @property
    def backend(self) -> str:
        return self.arena.backend

    @property
    def capacity_bytes(self) -> int:
        return self.arena.nbytes

    def allocate(self, nbytes: int) -> PageHandle | None:
        return self.allocator.allocate(nbytes)

    def free(self, handle: PageHandle) -> None:
        self.allocator.free(handle)

    def resize(self, handle: PageHandle, nbytes: int) -> PageHandle | None:
        """Grow or shrink in place; ``None`` when it does not fit in place."""
        return self.allocator.resize(handle, nbytes)

    def reallocate(self, handle: PageHandle, nbytes: int) -> PageHandle | None:
        """Resize, moving the payload to a new allocation if it cannot stay.

        Copies ``min(old, new)`` payload bytes and frees the old handle. Only
        for a caller with exclusive access: no reader and no in-flight copy
        may still use ``handle``. Returns ``None`` (``handle`` untouched)
        when no allocation of the new size is available.
        """
        resized = self.resize(handle, nbytes)
        if resized is not None:
            return resized
        moved = self.allocate(nbytes)
        if moved is None:
            return None
        keep = min(handle.requested, nbytes)
        memory = self.arena.memory
        memory[moved.offset : moved.offset + keep] = memory[handle.offset : handle.offset + keep]
        self.free(handle)
        return moved

    def view(self, handle: PageHandle, start: int = 0, nbytes: int | None = None) -> memoryview:
        """Zero-copy writable view of payload bytes ``[start, start + nbytes)``."""
        offset, length = self._span(handle, start, nbytes)
        return self.arena.view(offset, length)

    def tensor(self, handle: PageHandle, start: int = 0, nbytes: int | None = None) -> Any:
        """``torch.uint8`` slice of the payload (torch backends only)."""
        offset, length = self._span(handle, start, nbytes)
        return self.arena.tensor_view(offset, length)

    def write(self, handle: PageHandle, data: Any, start: int = 0) -> int:
        source = as_bytes(data)
        offset, length = self._span(handle, start, source.nbytes)
        self.arena.memory[offset : offset + length] = source
        return length

    def read(self, handle: PageHandle, start: int = 0, nbytes: int | None = None) -> bytes:
        offset, length = self._span(handle, start, nbytes)
        return self.arena.memory[offset : offset + length].tobytes()

    def stats(self) -> SizeClassStats:
        return self.allocator.stats()

    def check_invariants(self) -> None:
        self.allocator.check_invariants()

    def _span(self, handle: PageHandle, start: int, nbytes: int | None) -> tuple[int, int]:
        if not self.allocator.is_live(handle):
            raise StaleAllocationError(f"{handle!r} is not a live allocation of this pool")
        if nbytes is None:
            nbytes = handle.requested - start
        if start < 0 or nbytes < 0 or start + nbytes > handle.requested:
            raise ValueError(
                f"range [{start}, {start + nbytes}) is outside the payload [0, {handle.requested})"
            )
        return handle.offset + start, nbytes


@dataclass(frozen=True, slots=True)
class StagingLease:
    """Exclusive use of one staging buffer until ``StagingPool.release``."""

    index: int
    offset: int
    nbytes: int
    serial: int
    demand: bool


@dataclass(frozen=True, slots=True)
class StagingStats:
    buffers: int
    buffer_bytes: int
    reserved_for_demand: int
    in_use: int
    high_water: int
    demand_acquired: int
    prefetch_acquired: int
    waits: int
    timeouts: int


class StagingPool:
    """A fixed number of equal staging buffers (pinned when available).

    The bound is the point: transfers that need a bounce buffer wait for one
    instead of allocating more pinned memory. ``reserved_for_demand``
    buffers can only be taken by demand transfers, and a prefetch never
    overtakes a waiting demand acquisition, so speculative prefetch cannot
    starve demand I/O (docs/RESEARCH_PLAN.md section 2).

    Thread safety: acquire and release may be called from any thread.
    """

    def __init__(
        self,
        buffer_bytes: int,
        count: int,
        *,
        reserved_for_demand: int = 0,
        backend: str = "auto",
    ) -> None:
        if buffer_bytes <= 0 or count <= 0:
            raise ValueError("buffer_bytes and count must be positive")
        if not 0 <= reserved_for_demand <= count:
            raise ValueError("reserved_for_demand must be within [0, count]")
        self.buffer_bytes = buffer_bytes
        self.count = count
        self.reserved_for_demand = reserved_for_demand
        self.arena = HostArena(buffer_bytes * count, backend)
        self._free = list(range(count - 1, -1, -1))
        self._active: dict[int, StagingLease] = {}
        self._cond = threading.Condition()
        self._demand_waiting = 0
        self._serial = 0
        self._high_water = 0
        self._demand_acquired = 0
        self._prefetch_acquired = 0
        self._waits = 0
        self._timeouts = 0

    @property
    def backend(self) -> str:
        return self.arena.backend

    def acquire(self, *, demand: bool = True, timeout: float | None = None) -> StagingLease | None:
        """Take a buffer; ``None`` if none is available within ``timeout`` seconds.

        ``timeout=None`` waits indefinitely, ``timeout=0`` never blocks.
        """
        with self._cond:
            if demand:
                self._demand_waiting += 1
            try:
                if not self._can_take(demand):
                    self._waits += 1
                if not self._cond.wait_for(lambda: self._can_take(demand), timeout):
                    self._timeouts += 1
                    return None
            finally:
                if demand:
                    self._demand_waiting -= 1
                    # A prefetch may have been waiting only because of us.
                    self._cond.notify_all()
            index = self._free.pop()
            self._serial += 1
            offset = index * self.buffer_bytes
            lease = StagingLease(index, offset, self.buffer_bytes, self._serial, demand)
            self._active[index] = lease
            self._high_water = max(self._high_water, len(self._active))
            if demand:
                self._demand_acquired += 1
            else:
                self._prefetch_acquired += 1
            return lease

    def release(self, lease: StagingLease) -> None:
        with self._cond:
            if not isinstance(lease, StagingLease) or self._active.get(lease.index) != lease:
                raise InvalidFreeError(f"{lease!r} is not an active staging lease")
            del self._active[lease.index]
            self._free.append(lease.index)
            self._cond.notify_all()

    @contextmanager
    def lease(self, *, demand: bool = True, timeout: float | None = None) -> Iterator[StagingLease]:
        """``with pool.lease() as buf:``; raises ``TimeoutError`` if none is free in time."""
        acquired = self.acquire(demand=demand, timeout=timeout)
        if acquired is None:
            raise TimeoutError("no staging buffer became available")
        try:
            yield acquired
        finally:
            self.release(acquired)

    def view(self, lease: StagingLease) -> memoryview:
        self._require_active(lease)
        return self.arena.view(lease.offset, lease.nbytes)

    def tensor(self, lease: StagingLease) -> Any:
        self._require_active(lease)
        return self.arena.tensor_view(lease.offset, lease.nbytes)

    def stats(self) -> StagingStats:
        with self._cond:
            return StagingStats(
                buffers=self.count,
                buffer_bytes=self.buffer_bytes,
                reserved_for_demand=self.reserved_for_demand,
                in_use=len(self._active),
                high_water=self._high_water,
                demand_acquired=self._demand_acquired,
                prefetch_acquired=self._prefetch_acquired,
                waits=self._waits,
                timeouts=self._timeouts,
            )

    def _can_take(self, demand: bool) -> bool:
        free = len(self._free)
        if demand:
            return free > 0
        return free > self.reserved_for_demand and self._demand_waiting == 0

    def _require_active(self, lease: StagingLease) -> None:
        with self._cond:
            if self._active.get(lease.index) != lease:
                raise StaleAllocationError(f"{lease!r} is not an active staging lease")
