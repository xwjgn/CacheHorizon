"""Replacement policy contract: which resident blocks one tier keeps.

A policy orders the blocks of *one* tier and picks victims when the tier is
over capacity. It never moves data and never frees anything; the tiered cache
(``trace.TieredCache``) or an adapter turns its decisions into demotions.

Capacity is counted in blocks. Every block of one namespace has the same size
(``block_tokens`` tokens of one KV layout), so a block count is a byte budget
divided by the block size; byte-weighted variants are not needed for the
trace replay (DEVELOPMENT.md section 6.4).

Operations, all O(1) amortised:

* ``touch(key)`` -- a real access to a resident key (a hit). Refreshes and
  manual "touch" calls made only to keep blocks alive are *not* accesses and
  must not be reported through this method (section 4.2).
* ``insert(key)`` -- admit a key that is not resident. Returns the keys the
  policy evicted to make room, oldest decision first; the caller decides
  where they go next. With capacity 0 the key itself is returned.
* ``remove(key)`` -- the key leaves this tier for a reason other than
  eviction (promotion to a faster tier, invalidation). The policy forgets it
  without recording eviction history.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Hashable, Iterator
from typing import ClassVar

__all__ = ["ReplacementPolicy"]


class ReplacementPolicy(ABC):
    """Single-tier, fixed-capacity replacement policy over hashable keys."""

    name: ClassVar[str]

    def __init__(self, capacity: int) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError("capacity must be a non-negative int (blocks)")
        self.capacity = capacity

    @abstractmethod
    def __contains__(self, key: Hashable) -> bool: ...

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def keys(self) -> Iterator[Hashable]:
        """Resident keys, in no guaranteed order."""

    @abstractmethod
    def touch(self, key: Hashable) -> None:
        """Record a real access to a resident key; ``KeyError`` if absent."""

    @abstractmethod
    def insert(self, key: Hashable) -> list[Hashable]:
        """Admit a non-resident key and return the evicted keys.

        ``ValueError`` if the key is already resident.
        """

    @abstractmethod
    def remove(self, key: Hashable) -> None:
        """Forget a resident key without eviction history; ``KeyError`` if absent."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(capacity={self.capacity}, size={len(self)})"
