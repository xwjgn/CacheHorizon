"""Extent allocator: a coalescing free list over one contiguous byte range.

``proj21_storage`` owns SSD extents (docs/ARCHITECTURE.md section 3): only this
allocator hands them out and takes them back. The core migration transaction
decides *when* an extent may be reclaimed and then calls ``free``.
``SizeClassAllocator`` reuses this class with ``alignment=slab_bytes`` to hand
out CPU slabs.

Invariants, checked by ``check_invariants`` (DEVELOPMENT.md section 3.2):

* free runs and live extents lie inside ``[base, base + capacity)``, are
  aligned, and do not overlap each other;
* free runs are fully coalesced: no two free runs touch;
* free bytes + allocated bytes == capacity (capacity is conserved);
* every live extent has ``length == round_up(requested)`` except the leading
  pieces of a scattered allocation, which are exactly full;
* an extent can be freed once: a second free, a stale handle left over from
  ``resize``, or a handle for an offset that has since been reused (detected
  through ``serial``, which is new for every allocation and every resize)
  raises ``InvalidFreeError`` and changes nothing.

Thread safety: every public method takes one internal lock, so the allocator
can be shared by the scheduler thread and I/O completion threads. Allocation
and free are O(n) in the number of free runs (list insertion); the free list
of a cache device stays short because neighbours are merged on every free.
"""

from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, replace
import itertools
import sys
import threading

from .errors import InvalidFreeError, InvariantError, StaleAllocationError

FIT_POLICIES = ("best", "first")


def round_up(nbytes: int, alignment: int) -> int:
    return -(-nbytes // alignment) * alignment


@dataclass(frozen=True, slots=True)
class Extent:
    """One live allocation.

    ``length`` is the allocated size (a multiple of the alignment). ``requested``
    is what the caller asked for and is the upper bound of valid payload; the
    tail ``[requested, length)`` is padding and must never be read as KV.
    ``serial`` is issued anew by every allocation and every successful
    ``resize``, so a handle for an offset that has been freed and handed out
    again, or one left over from before a resize, is recognised as stale.
    """

    offset: int
    length: int
    requested: int
    serial: int

    @property
    def end(self) -> int:
        return self.offset + self.length


@dataclass(frozen=True, slots=True)
class ExtentStats:
    capacity: int
    alignment: int
    allocated_bytes: int
    requested_bytes: int
    free_bytes: int
    largest_free: int
    free_runs: int
    live_extents: int
    allocations: int
    failed_allocations: int
    frees: int
    merges: int
    resizes: int
    failed_resizes: int
    metadata_bytes: int

    @property
    def external_fragmentation(self) -> float:
        """``1 - largest free run / free bytes``; 0 when free space is one run."""
        if self.free_bytes == 0:
            return 0.0
        return 1.0 - self.largest_free / self.free_bytes

    @property
    def internal_fragmentation(self) -> float:
        """Share of allocated bytes that is alignment padding."""
        if self.allocated_bytes == 0:
            return 0.0
        return 1.0 - self.requested_bytes / self.allocated_bytes


class ExtentAllocator:
    """Allocate aligned extents from ``[base, base + capacity)``.

    Callers: the SSD store (``ssd_file.SsdExtentStore``) and the slab layer of
    ``size_class``. Ownership: the caller holds an ``Extent`` until it passes
    it back to ``free``; nothing else releases it. Failure semantics:
    ``allocate`` returns ``None`` without side effects when no free run fits;
    invalid sizes raise ``ValueError``; see ``free`` and ``resize`` for the
    rest.

    ``fit="best"`` takes the smallest free run that fits (keeps large runs for
    large requests); ``fit="first"`` takes the lowest-addressed one.
    """

    def __init__(
        self, capacity: int, *, alignment: int = 4096, fit: str = "best", base: int = 0
    ) -> None:
        if alignment <= 0:
            raise ValueError("alignment must be positive")
        if capacity <= 0 or capacity % alignment:
            raise ValueError("capacity must be a positive multiple of alignment")
        if base < 0 or base % alignment:
            raise ValueError("base must be a nonnegative multiple of alignment")
        if fit not in FIT_POLICIES:
            raise ValueError(f"fit must be one of {FIT_POLICIES}")
        self.capacity = capacity
        self.alignment = alignment
        self.fit = fit
        self.base = base
        self._lock = threading.Lock()
        # Free runs, indexed by start (address order) and by (length, start).
        self._starts: list[int] = [base]
        self._free: dict[int, int] = {base: capacity}
        self._by_size: list[tuple[int, int]] = [(capacity, base)]
        self._live: dict[int, Extent] = {}
        self._serials = itertools.count(1)
        self._allocated = 0
        self._requested = 0
        self._allocations = 0
        self._failed_allocations = 0
        self._frees = 0
        self._merges = 0
        self._resizes = 0
        self._failed_resizes = 0

    # ----------------------------------------------------------- public API

    def allocate(self, nbytes: int) -> Extent | None:
        """Allocate one contiguous extent of at least ``nbytes``."""
        size = self._size_for(nbytes)
        with self._lock:
            start = self._find(size)
            if start is None:
                self._failed_allocations += 1
                return None
            self._carve(start, size)
            return self._record(start, size, nbytes)

    def allocate_scattered(self, nbytes: int, max_pieces: int) -> list[Extent] | None:
        """Allocate ``nbytes`` as at most ``max_pieces`` extents, all or nothing.

        A single extent is returned when one fits. Otherwise the largest free
        runs are used, largest first; the caller must keep the returned order,
        because payload offset ``k`` lives in the piece covering ``k``. Only
        the last piece carries alignment padding.
        """
        if max_pieces < 1:
            raise ValueError("max_pieces must be at least 1")
        size = self._size_for(nbytes)
        with self._lock:
            start = self._find(size)
            if start is not None:
                self._carve(start, size)
                return [self._record(start, size, nbytes)]
            plan: list[tuple[int, int]] = []
            remaining = size
            for length, run_start in reversed(self._by_size):
                if len(plan) == max_pieces:
                    break
                take = min(length, remaining)
                plan.append((run_start, take))
                remaining -= take
                if remaining == 0:
                    break
            if remaining:
                self._failed_allocations += 1
                return None
            pieces = []
            payload_left = nbytes
            for run_start, take in plan:
                # Each piece comes from a different free run, so carving one
                # never moves the start of another planned run.
                self._carve(run_start, take)
                piece_payload = min(take, payload_left)
                payload_left -= piece_payload
                pieces.append(self._record(run_start, take, piece_payload))
            return pieces

    def free(self, extent: Extent) -> None:
        """Return a live extent and merge it with its free neighbours.

        Raises ``InvalidFreeError`` (and changes nothing) unless ``extent`` is
        exactly the live allocation at its offset.
        """
        with self._lock:
            self._require_live(extent, InvalidFreeError, "free")
            del self._live[extent.offset]
            self._allocated -= extent.length
            self._requested -= extent.requested
            self._frees += 1
            self._release_range(extent.offset, extent.length)

    def resize(self, extent: Extent, nbytes: int) -> Extent | None:
        """Grow or shrink ``extent`` in place; the offset never changes.

        Growing succeeds only when the free run that starts at ``extent.end``
        is large enough; otherwise ``None`` is returned and ``extent`` stays
        valid. Shrinking returns the freed tail to the free list. On success
        the returned extent carries a new ``serial`` and the old handle is
        stale for good, even if a later resize restores the old size.
        Raises ``StaleAllocationError`` when ``extent`` is not live.
        """
        size = self._size_for(nbytes)
        with self._lock:
            self._require_live(extent, StaleAllocationError, "resize")
            if size > extent.length:
                need = size - extent.length
                run = self._free.get(extent.end)
                if run is None or run < need:
                    self._failed_resizes += 1
                    return None
                self._carve(extent.end, need)
            elif size < extent.length:
                self._release_range(extent.offset + size, extent.length - size)
            updated = replace(extent, length=size, requested=nbytes, serial=next(self._serials))
            self._live[extent.offset] = updated
            self._allocated += size - extent.length
            self._requested += nbytes - extent.requested
            self._resizes += 1
            return updated

    def is_live(self, extent: Extent) -> bool:
        with self._lock:
            return self._live.get(extent.offset) == extent

    def live_extents(self) -> list[Extent]:
        with self._lock:
            return sorted(self._live.values(), key=lambda e: e.offset)

    def free_runs(self) -> list[tuple[int, int]]:
        """Snapshot of ``(start, length)`` free runs in address order."""
        with self._lock:
            return [(start, self._free[start]) for start in self._starts]

    def stats(self) -> ExtentStats:
        with self._lock:
            free_bytes = self.capacity - self._allocated
            return ExtentStats(
                capacity=self.capacity,
                alignment=self.alignment,
                allocated_bytes=self._allocated,
                requested_bytes=self._requested,
                free_bytes=free_bytes,
                largest_free=self._by_size[-1][0] if self._by_size else 0,
                free_runs=len(self._starts),
                live_extents=len(self._live),
                allocations=self._allocations,
                failed_allocations=self._failed_allocations,
                frees=self._frees,
                merges=self._merges,
                resizes=self._resizes,
                failed_resizes=self._failed_resizes,
                metadata_bytes=self._metadata_bytes(),
            )

    def check_invariants(self) -> None:
        """Raise ``InvariantError`` if any documented invariant is broken."""
        with self._lock:
            starts = self._starts
            if starts != sorted(set(starts)) or set(starts) != self._free.keys():
                raise InvariantError("free-run index is out of sync")
            if self._by_size != sorted((n, s) for s, n in self._free.items()):
                raise InvariantError("size index is out of sync")
            for start, run in zip(starts, starts[1:]):
                if start + self._free[start] >= run:
                    raise InvariantError(f"free runs at {start} and {run} touch or overlap")
            spans = [(s, n, "free run") for s, n in self._free.items()]
            for offset, extent in self._live.items():
                if offset != extent.offset:
                    raise InvariantError(f"live index key {offset} != extent offset")
                if not 0 < extent.requested <= extent.length:
                    raise InvariantError(f"extent {extent} has invalid payload length")
                if extent.length > round_up(extent.requested, self.alignment):
                    raise InvariantError(f"extent {extent} carries more than one unit of padding")
                spans.append((extent.offset, extent.length, "extent"))
            spans.sort()
            end_of_range = self.base + self.capacity
            previous_end = self.base
            for start, length, kind in spans:
                if length <= 0 or start % self.alignment or length % self.alignment:
                    raise InvariantError(f"{kind} at {start} is empty or misaligned")
                if start < previous_end:
                    raise InvariantError(f"{kind} at {start} overlaps the previous span")
                previous_end = start + length
            if previous_end > end_of_range:
                raise InvariantError("a span ends past the managed range")
            live_bytes = sum(e.length for e in self._live.values())
            if live_bytes != self._allocated:
                raise InvariantError("allocated byte counter is out of sync")
            if sum(e.requested for e in self._live.values()) != self._requested:
                raise InvariantError("requested byte counter is out of sync")
            if live_bytes + sum(self._free.values()) != self.capacity:
                raise InvariantError("free + allocated bytes != capacity")

    # ------------------------------------------------------------- internal

    def _size_for(self, nbytes: int) -> int:
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            raise ValueError(f"allocation size must be a positive int, got {nbytes!r}")
        return round_up(nbytes, self.alignment)

    def _require_live(self, extent: Extent, error: type[Exception], action: str) -> None:
        live = self._live.get(extent.offset) if isinstance(extent, Extent) else None
        if live is None or live != extent:
            reason = "not allocated" if live is None else f"stale (live allocation is {live})"
            raise error(f"cannot {action} {extent!r}: {reason}")

    def _record(self, start: int, size: int, nbytes: int) -> Extent:
        extent = Extent(start, size, nbytes, next(self._serials))
        self._live[start] = extent
        self._allocated += size
        self._requested += nbytes
        self._allocations += 1
        return extent

    def _find(self, size: int) -> int | None:
        if self.fit == "best":
            index = bisect_left(self._by_size, (size, -1))
            return self._by_size[index][1] if index < len(self._by_size) else None
        for start in self._starts:
            if self._free[start] >= size:
                return start
        return None

    def _add_free(self, start: int, length: int) -> None:
        insort(self._starts, start)
        self._free[start] = length
        insort(self._by_size, (length, start))

    def _remove_free(self, start: int) -> int:
        length = self._free.pop(start)
        del self._starts[bisect_left(self._starts, start)]
        del self._by_size[bisect_left(self._by_size, (length, start))]
        return length

    def _carve(self, start: int, size: int) -> None:
        """Take ``size`` bytes from the front of the free run at ``start``."""
        length = self._remove_free(start)
        if length > size:
            self._add_free(start + size, length - size)

    def _release_range(self, start: int, length: int) -> None:
        """Insert ``[start, start + length)`` into the free list, coalescing."""
        end = start + length
        index = bisect_left(self._starts, start)
        if index < len(self._starts) and self._starts[index] < end:
            raise InvariantError(f"released range [{start}, {end}) overlaps a free run")
        if index > 0:
            left = self._starts[index - 1]
            left_end = left + self._free[left]
            if left_end > start:
                raise InvariantError(f"released range [{start}, {end}) overlaps a free run")
            if left_end == start:
                length += self._remove_free(left)
                start = left
                self._merges += 1
        if end in self._free:
            length += self._remove_free(end)
            self._merges += 1
        self._add_free(start, length)

    def _metadata_bytes(self) -> int:
        """Approximate Python heap used by the bookkeeping (not the payload)."""
        size = sys.getsizeof
        total = size(self._starts) + size(self._free) + size(self._by_size) + size(self._live)
        total += len(self._by_size) * size((0, 0))
        if self._live:
            total += len(self._live) * size(next(iter(self._live.values())))
        return total
