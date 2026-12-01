"""Size-class accounting for the CPU page pool. No memory is touched here.

Layout. The arena ``[0, arena_bytes)`` is cut into slabs of ``slab_bytes``,
handed out by an ``ExtentAllocator`` with ``alignment=slab_bytes``. A size
class owns whole slabs and splits each one into equal slots. A request larger
than the largest class takes a run of contiguous slabs (a *large*
allocation). ``CpuPagePool`` maps the resulting offsets onto real memory.

Choose ``class_sizes`` to match the KV page sizes in use (for example one
16-token block of one layer): an exact fit wastes nothing, while the default
power-of-two classes waste up to half a slot.

Balance between classes. A class takes slabs on demand, so a workload that
first fills small pages and then needs large ones could leave memory stranded
in the wrong class. Three rules keep this bounded:

* allocation prefers partly used slabs, lowest address first, so live pages
  pack into few slabs and the rest drain;
* a slab that becomes empty goes back to the shared slab pool, except that
  each class keeps at most ``keep_empty_slabs`` empty slabs as a cache
  against alloc/free thrash;
* when a class or a large request finds no free slab, every cached empty slab
  of every class is reclaimed first and the allocation is retried.

Compaction. Live pages are never moved here. ``compaction_candidates``
reports sparsely used slabs; ``drain`` takes one out of service: it gets no
new slots, and when its last live slot is freed it goes straight back to the
shared slab pool. The core migration transaction then relocates its pages
(a same-tier move) and frees the old handles, which releases the whole slab.
Without ``drain`` the relocated pages would land in the same slab again,
because allocation prefers the lowest-addressed partial slab. ``undrain``
puts a slab back in service (for example when relocation ran out of room).
Drain one slab at a time, or leave a fuller partial slab of the class in
service as the relocation target: if every candidate is drained at once, the
relocated pages need fresh slabs, and in a full pool relocation fails until a
slab is undrained.

Invariants (``check_invariants``): slot use counts match the slot tables;
every slab is held by exactly one class or one large allocation or is free in
the slab pool; a draining slab is in use and in neither the partial nor the
empty list; byte counters match; a slot is freed at most once
(``InvalidFreeError``). One internal lock makes every public method atomic.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, replace
import itertools
import sys
import threading

from .errors import InvalidFreeError, InvariantError, StaleAllocationError
from .extent import Extent, ExtentAllocator, ExtentStats

LARGE = -1
"""``PageHandle.size_class`` of an allocation made of whole slabs."""

MIN_ALIGNMENT = 64
"""Every slot size and slab size is a multiple of this (one cache line)."""

DEFAULT_SLAB_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class PageHandle:
    """One live allocation in the arena.

    ``capacity`` is the reserved size (slot size or slab run length);
    ``requested`` bounds the valid payload. ``serial`` is new for every
    allocation and every successful resize, so a handle kept after the slot
    was reused, or from before a resize, is detected.
    """

    offset: int
    capacity: int
    requested: int
    size_class: int
    serial: int

    @property
    def end(self) -> int:
        return self.offset + self.capacity


@dataclass(frozen=True, slots=True)
class ClassStats:
    slot_bytes: int
    slabs: int
    empty_slabs: int
    slots: int
    used_slots: int
    requested_bytes: int
    draining_slabs: int = 0

    @property
    def allocated_bytes(self) -> int:
        return self.used_slots * self.slot_bytes


@dataclass(frozen=True, slots=True)
class SizeClassStats:
    arena_bytes: int
    slab_bytes: int
    total_slabs: int
    free_slabs: int
    classes: tuple[ClassStats, ...]
    large_allocations: int
    large_bytes: int
    large_requested_bytes: int
    allocations: int
    failed_allocations: int
    frees: int
    reclaimed_slabs: int
    metadata_bytes: int
    slabs: ExtentStats

    @property
    def allocated_bytes(self) -> int:
        return self.large_bytes + sum(c.allocated_bytes for c in self.classes)

    @property
    def requested_bytes(self) -> int:
        return self.large_requested_bytes + sum(c.requested_bytes for c in self.classes)

    @property
    def free_bytes(self) -> int:
        """Bytes in slabs that no class or large allocation holds."""
        return self.free_slabs * self.slab_bytes

    @property
    def stranded_bytes(self) -> int:
        """Bytes held by a class but not in use: free slots, slab tails, cached empty slabs.

        These bytes are not available to other classes until reclaimed, so a
        large value signals class imbalance.
        """
        return sum(c.slabs * self.slab_bytes - c.allocated_bytes for c in self.classes)

    @property
    def internal_fragmentation(self) -> float:
        if self.allocated_bytes == 0:
            return 0.0
        return 1.0 - self.requested_bytes / self.allocated_bytes


class _Slab:
    __slots__ = ("extent", "size_class", "free", "serial", "requested", "used")

    def __init__(self, extent: Extent, size_class: int, nslots: int) -> None:
        self.extent = extent
        self.size_class = size_class
        self.free = list(range(nslots - 1, -1, -1))  # pop() yields the lowest slot
        self.serial = [0] * nslots  # 0 marks a free slot
        self.requested = [0] * nslots
        self.used = 0


class _Class:
    __slots__ = ("slot_bytes", "nslots", "slabs", "partial", "empty", "draining", "requested")

    def __init__(self, slot_bytes: int, slab_bytes: int) -> None:
        self.slot_bytes = slot_bytes
        self.nslots = slab_bytes // slot_bytes
        self.slabs: dict[int, _Slab] = {}
        self.partial: list[int] = []  # offsets of slabs with 0 < used < nslots, not draining
        self.empty: list[int] = []  # offsets of cached slabs with used == 0
        self.draining: set[int] = set()  # offsets of slabs that get no new slots
        self.requested = 0


def default_class_sizes(min_class: int, slab_bytes: int) -> tuple[int, ...]:
    sizes = []
    size = min_class
    while size <= slab_bytes:
        sizes.append(size)
        size *= 2
    return tuple(sizes)


class SizeClassAllocator:
    """Slab/size-class allocator over ``[0, arena_bytes)``.

    Callers: ``CpuPagePool`` (mode B CPU master copies and other CPU pages).
    Ownership: a ``PageHandle`` is held by the caller until passed to
    ``free``. Failure semantics match ``ExtentAllocator``: ``allocate``
    returns ``None`` without side effects when memory is exhausted, and an
    invalid ``free`` raises ``InvalidFreeError`` and changes nothing.
    """

    def __init__(
        self,
        arena_bytes: int,
        *,
        slab_bytes: int = DEFAULT_SLAB_BYTES,
        class_sizes: tuple[int, ...] | list[int] | None = None,
        min_class: int = 4096,
        keep_empty_slabs: int = 1,
    ) -> None:
        if slab_bytes <= 0 or slab_bytes % MIN_ALIGNMENT:
            raise ValueError(f"slab_bytes must be a positive multiple of {MIN_ALIGNMENT}")
        if arena_bytes <= 0 or arena_bytes % slab_bytes:
            raise ValueError("arena_bytes must be a positive multiple of slab_bytes")
        if keep_empty_slabs < 0:
            raise ValueError("keep_empty_slabs must be nonnegative")
        if class_sizes is None:
            if min_class <= 0 or min_class % MIN_ALIGNMENT:
                raise ValueError(f"min_class must be a positive multiple of {MIN_ALIGNMENT}")
            class_sizes = default_class_sizes(min_class, slab_bytes)
        sizes = tuple(class_sizes)
        if list(sizes) != sorted(set(sizes)):
            raise ValueError("class_sizes must be strictly increasing")
        for size in sizes:
            if not isinstance(size, int) or size <= 0 or size % MIN_ALIGNMENT or size > slab_bytes:
                raise ValueError(
                    f"class size {size!r} must be a multiple of {MIN_ALIGNMENT} "
                    f"in (0, slab_bytes={slab_bytes}]"
                )
        self.arena_bytes = arena_bytes
        self.slab_bytes = slab_bytes
        self.class_sizes = sizes
        self.keep_empty_slabs = keep_empty_slabs
        self._slab_pool = ExtentAllocator(arena_bytes, alignment=slab_bytes, fit="first")
        self._classes = [_Class(size, slab_bytes) for size in sizes]
        self._large: dict[int, Extent] = {}
        self._large_bytes = 0
        self._large_requested = 0
        self._serials = itertools.count(1)
        self._lock = threading.Lock()
        self._allocations = 0
        self._failed_allocations = 0
        self._frees = 0
        self._reclaimed = 0

    # ----------------------------------------------------------- public API

    def class_for(self, nbytes: int) -> int:
        """Index of the class serving ``nbytes``, or ``LARGE``."""
        index = bisect_left(self.class_sizes, nbytes)
        return index if index < len(self.class_sizes) else LARGE

    def allocate(self, nbytes: int) -> PageHandle | None:
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            raise ValueError(f"allocation size must be a positive int, got {nbytes!r}")
        index = self.class_for(nbytes)
        with self._lock:
            if index == LARGE:
                handle = self._allocate_large(nbytes)
            else:
                handle = self._allocate_slot(index, nbytes)
            if handle is None:
                self._failed_allocations += 1
            else:
                self._allocations += 1
            return handle

    def free(self, handle: PageHandle) -> None:
        with self._lock:
            if not isinstance(handle, PageHandle):
                raise InvalidFreeError(f"cannot free {handle!r}: not a PageHandle")
            if handle.size_class == LARGE:
                extent = self._live_large(handle, InvalidFreeError, "free")
                del self._large[handle.offset]
                self._slab_pool.free(extent)
                self._large_bytes -= extent.length
                self._large_requested -= extent.requested
            else:
                cls, slab, slot = self._live_slot(handle, InvalidFreeError, "free")
                self._release_slot(cls, slab, slot)
            self._frees += 1

    def resize(self, handle: PageHandle, nbytes: int) -> PageHandle | None:
        """Change the payload size in place; the offset never changes.

        Within a slot any size up to the slot capacity is accepted. A large
        allocation grows only if the slabs right after it are free. Returns
        ``None`` when the new size does not fit in place (``handle`` stays
        valid); on success the returned handle has a new ``serial`` and the
        old one is stale for good. Raises
        ``StaleAllocationError`` when ``handle`` is not live.
        """
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            raise ValueError(f"allocation size must be a positive int, got {nbytes!r}")
        with self._lock:
            if handle.size_class == LARGE:
                extent = self._live_large(handle, StaleAllocationError, "resize")
                updated = self._slab_pool.resize(extent, nbytes)
                if updated is None:
                    return None
                self._large[handle.offset] = updated
                self._large_bytes += updated.length - extent.length
                self._large_requested += nbytes - extent.requested
                return self._large_handle(updated)
            cls, slab, slot = self._live_slot(handle, StaleAllocationError, "resize")
            if nbytes > cls.slot_bytes:
                return None
            serial = next(self._serials)
            slab.serial[slot] = serial
            slab.requested[slot] = nbytes
            cls.requested += nbytes - handle.requested
            return replace(handle, requested=nbytes, serial=serial)

    def is_live(self, handle: PageHandle) -> bool:
        with self._lock:
            try:
                if handle.size_class == LARGE:
                    self._live_large(handle, StaleAllocationError, "check")
                else:
                    self._live_slot(handle, StaleAllocationError, "check")
            except StaleAllocationError:
                return False
            return True

    def reclaim(self) -> int:
        """Return every cached empty slab to the shared pool; returns bytes released."""
        with self._lock:
            return self._reclaim_empty() * self.slab_bytes

    def largest_free(self) -> int:
        """Capacity of the largest single ``allocate`` that would succeed now.

        It is the larger of a free slot in some class and the longest run of
        slabs that are free or would be freed by reclaiming cached empty
        slabs (which ``allocate`` does before giving up).
        """
        with self._lock:
            runs = list(self._slab_pool.free_runs())
            for cls in self._classes:
                runs.extend((offset, self.slab_bytes) for offset in cls.empty)
            runs.sort()
            best = run_start = run_end = 0
            for start, length in runs:
                if start != run_end:
                    run_start = start
                run_end = start + length
                best = max(best, run_end - run_start)
            for cls in self._classes:
                if cls.partial:
                    best = max(best, cls.slot_bytes)
            return best

    def compaction_candidates(self, max_occupancy: float = 0.5) -> list[tuple[int, int, int, int]]:
        """Partly used slabs at or below ``max_occupancy``, sparsest first.

        Each entry is ``(slab_offset, size_class, used_slots, slots)``.
        ``drain`` a candidate first, then relocate its pages (through the core
        migration transaction) and free the old handles: that releases the
        whole slab. Draining slabs are not listed.
        """
        with self._lock:
            found = []
            for index, cls in enumerate(self._classes):
                for offset in cls.partial:
                    used = cls.slabs[offset].used
                    if used <= max_occupancy * cls.nslots:
                        found.append((offset, index, used, cls.nslots))
            found.sort(key=lambda item: (item[2] / item[3], item[0]))
            return found

    def handles_in_slab(self, slab_offset: int) -> list[PageHandle]:
        """Live handles stored in the slab at ``slab_offset`` (for compaction)."""
        with self._lock:
            for cls in self._classes:
                slab = cls.slabs.get(slab_offset)
                if slab is not None:
                    return self._slab_handles(cls, slab)
            return []

    def drain(self, slab_offset: int) -> list[PageHandle]:
        """Take the slab at ``slab_offset`` out of service for compaction.

        The slab gets no new slots; once its last live slot is freed it goes
        back to the shared slab pool instead of the class's empty-slab cache.
        Returns its live handles, which the caller relocates (allocating the
        new pages now lands elsewhere) and then frees. Draining a slab that is
        already draining just returns its handles again. ``ValueError`` if no
        size class holds a slab with live slots at ``slab_offset``.
        """
        with self._lock:
            cls, slab = self._class_slab(slab_offset)
            if slab.used == 0:
                raise ValueError(f"slab {slab_offset} holds no live slots")
            if slab_offset not in cls.draining:
                if slab.used < cls.nslots:
                    cls.partial.remove(slab_offset)
                cls.draining.add(slab_offset)
            return self._slab_handles(cls, slab)

    def undrain(self, slab_offset: int) -> None:
        """Put a draining slab back in service (no-op if it is not draining)."""
        with self._lock:
            cls, slab = self._class_slab(slab_offset)
            if slab_offset in cls.draining:
                cls.draining.discard(slab_offset)
                if slab.used < cls.nslots:
                    insort(cls.partial, slab_offset)

    def draining(self) -> list[int]:
        """Offsets of the slabs currently draining, in address order."""
        with self._lock:
            return sorted(offset for cls in self._classes for offset in cls.draining)

    def stats(self) -> SizeClassStats:
        with self._lock:
            classes = tuple(
                ClassStats(
                    slot_bytes=cls.slot_bytes,
                    slabs=len(cls.slabs),
                    empty_slabs=len(cls.empty),
                    slots=len(cls.slabs) * cls.nslots,
                    used_slots=sum(slab.used for slab in cls.slabs.values()),
                    requested_bytes=cls.requested,
                    draining_slabs=len(cls.draining),
                )
                for cls in self._classes
            )
            slabs = self._slab_pool.stats()
            return SizeClassStats(
                arena_bytes=self.arena_bytes,
                slab_bytes=self.slab_bytes,
                total_slabs=self.arena_bytes // self.slab_bytes,
                free_slabs=slabs.free_bytes // self.slab_bytes,
                classes=classes,
                large_allocations=len(self._large),
                large_bytes=self._large_bytes,
                large_requested_bytes=self._large_requested,
                allocations=self._allocations,
                failed_allocations=self._failed_allocations,
                frees=self._frees,
                reclaimed_slabs=self._reclaimed,
                metadata_bytes=self._metadata_bytes() + slabs.metadata_bytes,
                slabs=slabs,
            )

    def check_invariants(self) -> None:
        with self._lock:
            self._slab_pool.check_invariants()
            held: dict[int, Extent] = {}
            for index, cls in enumerate(self._classes):
                requested = 0
                for offset, slab in cls.slabs.items():
                    if slab.size_class != index or slab.extent.offset != offset:
                        raise InvariantError(f"slab {offset} is filed under the wrong class")
                    if slab.extent.length != self.slab_bytes:
                        raise InvariantError(f"slab {offset} does not span one slab")
                    used = [i for i, serial in enumerate(slab.serial) if serial]
                    if slab.used != len(used) or slab.used + len(slab.free) != cls.nslots:
                        raise InvariantError(f"slab {offset} use count is out of sync")
                    if sorted(slab.free) != sorted(set(range(cls.nslots)) - set(used)):
                        raise InvariantError(f"slab {offset} free list is corrupt")
                    for slot in range(cls.nslots):
                        size = slab.requested[slot]
                        if slab.serial[slot] and not 0 < size <= cls.slot_bytes:
                            raise InvariantError(f"slab {offset} slot {slot} has bad payload size")
                        if not slab.serial[slot] and size:
                            raise InvariantError(f"slab {offset} free slot {slot} has a payload")
                        requested += size
                    expect_partial = 0 < slab.used < cls.nslots and offset not in cls.draining
                    if expect_partial != (offset in cls.partial):
                        raise InvariantError(f"slab {offset} partial-list membership is wrong")
                    if (slab.used == 0) != (offset in cls.empty):
                        raise InvariantError(f"slab {offset} empty-list membership is wrong")
                    held[offset] = slab.extent
                if cls.partial != sorted(cls.partial) or cls.empty != sorted(cls.empty):
                    raise InvariantError(f"class {index} slab lists are not address ordered")
                if not set(cls.partial) | set(cls.empty) | cls.draining <= cls.slabs.keys():
                    raise InvariantError(f"class {index} lists a slab it does not own")
                if any(cls.slabs[offset].used == 0 for offset in cls.draining):
                    raise InvariantError(f"class {index} keeps an empty draining slab")
                if len(cls.empty) > self.keep_empty_slabs:
                    raise InvariantError(f"class {index} caches too many empty slabs")
                if requested != cls.requested:
                    raise InvariantError(f"class {index} requested-byte counter is out of sync")
            for offset, extent in self._large.items():
                if offset in held:
                    raise InvariantError(f"slab {offset} is held twice")
                held[offset] = extent
            live = {e.offset: e for e in self._slab_pool.live_extents()}
            if live != held:
                raise InvariantError("slab pool and class tables disagree on held slabs")
            if self._large_bytes != sum(e.length for e in self._large.values()):
                raise InvariantError("large byte counter is out of sync")
            if self._large_requested != sum(e.requested for e in self._large.values()):
                raise InvariantError("large requested-byte counter is out of sync")

    # ------------------------------------------------------------- internal

    def _allocate_slot(self, index: int, nbytes: int) -> PageHandle | None:
        cls = self._classes[index]
        if cls.partial:
            slab = cls.slabs[cls.partial[0]]
        elif cls.empty:
            slab = cls.slabs[cls.empty.pop(0)]
        else:
            extent = self._take_slabs(self.slab_bytes)
            if extent is None:
                return None
            slab = _Slab(extent, index, cls.nslots)
            cls.slabs[extent.offset] = slab
        offset = slab.extent.offset
        was_empty = slab.used == 0
        slot = slab.free.pop()
        serial = next(self._serials)
        slab.serial[slot] = serial
        slab.requested[slot] = nbytes
        slab.used += 1
        cls.requested += nbytes
        if slab.used == cls.nslots:
            if not was_empty:
                cls.partial.remove(offset)
        elif was_empty:
            insort(cls.partial, offset)
        return PageHandle(offset + slot * cls.slot_bytes, cls.slot_bytes, nbytes, index, serial)

    def _allocate_large(self, nbytes: int) -> PageHandle | None:
        extent = self._take_slabs(nbytes)
        if extent is None:
            return None
        self._large[extent.offset] = extent
        self._large_bytes += extent.length
        self._large_requested += nbytes
        return self._large_handle(extent)

    def _take_slabs(self, nbytes: int) -> Extent | None:
        extent = self._slab_pool.allocate(nbytes)
        if extent is None and self._reclaim_empty():
            extent = self._slab_pool.allocate(nbytes)
        return extent

    def _release_slot(self, cls: _Class, slab: _Slab, slot: int) -> None:
        offset = slab.extent.offset
        was_full = slab.used == cls.nslots
        cls.requested -= slab.requested[slot]
        slab.serial[slot] = 0
        slab.requested[slot] = 0
        slab.free.append(slot)
        slab.used -= 1
        if offset in cls.draining:
            if slab.used == 0:
                cls.draining.discard(offset)
                del cls.slabs[offset]
                self._slab_pool.free(slab.extent)
            return
        if slab.used == 0:
            if not was_full:
                cls.partial.remove(offset)
            if len(cls.empty) < self.keep_empty_slabs:
                insort(cls.empty, offset)
            else:
                del cls.slabs[offset]
                self._slab_pool.free(slab.extent)
        elif was_full:
            insort(cls.partial, offset)

    def _reclaim_empty(self) -> int:
        released = 0
        for cls in self._classes:
            for offset in cls.empty:
                self._slab_pool.free(cls.slabs.pop(offset).extent)
                released += 1
            cls.empty.clear()
        self._reclaimed += released
        return released

    def _class_slab(self, slab_offset: int) -> tuple[_Class, _Slab]:
        for cls in self._classes:
            slab = cls.slabs.get(slab_offset)
            if slab is not None:
                return cls, slab
        raise ValueError(f"no size class holds a slab at {slab_offset}")

    @staticmethod
    def _slab_handles(cls: _Class, slab: _Slab) -> list[PageHandle]:
        base = slab.extent.offset
        return [
            PageHandle(base + slot * cls.slot_bytes, cls.slot_bytes, slab.requested[slot],
                       slab.size_class, serial)
            for slot, serial in enumerate(slab.serial)
            if serial
        ]

    def _large_handle(self, extent: Extent) -> PageHandle:
        return PageHandle(extent.offset, extent.length, extent.requested, LARGE, extent.serial)

    def _live_large(self, handle: PageHandle, error: type[Exception], action: str) -> Extent:
        extent = self._large.get(handle.offset)
        if extent is None or self._large_handle(extent) != handle:
            raise error(f"cannot {action} {handle!r}: not a live allocation")
        return extent

    def _live_slot(
        self, handle: PageHandle, error: type[Exception], action: str
    ) -> tuple[_Class, _Slab, int]:
        index = handle.size_class
        if not 0 <= index < len(self._classes):
            raise error(f"cannot {action} {handle!r}: unknown size class")
        cls = self._classes[index]
        slab_offset = handle.offset - handle.offset % self.slab_bytes
        slab = cls.slabs.get(slab_offset)
        within = handle.offset - slab_offset
        slot = within // cls.slot_bytes
        if (
            slab is None
            or handle.capacity != cls.slot_bytes
            or within % cls.slot_bytes
            or slot >= cls.nslots
            or slab.serial[slot] != handle.serial
            or slab.requested[slot] != handle.requested
        ):
            raise error(f"cannot {action} {handle!r}: not a live allocation")
        return cls, slab, slot

    def _metadata_bytes(self) -> int:
        size = sys.getsizeof
        total = size(self._classes) + size(self._large)
        for cls in self._classes:
            total += size(cls.slabs) + size(cls.partial) + size(cls.empty)
            for slab in cls.slabs.values():
                total += size(slab) + size(slab.free) + size(slab.serial) + size(slab.requested)
        return total
