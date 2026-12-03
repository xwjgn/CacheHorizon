"""Least frequently used, with LRU order among equal counts.

Counts are in-cache counts: a key starts at 1 when admitted and its count is
forgotten when it leaves the tier (eviction or ``remove``). There is no aging,
so this is the textbook baseline the replay compares against, not a tuned
frequency policy. In an exclusive hierarchy a lower tier only sees
admissions and removals, so there every count stays 1 and LFU behaves like
FIFO; the replay report states this next to the numbers.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Iterator

from .base import ReplacementPolicy

__all__ = ["LFUPolicy"]


class LFUPolicy(ReplacementPolicy):
    """Evicts the lowest count; among equal counts the least recently used."""

    name = "lfu"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._count: dict[Hashable, int] = {}
        # count -> keys with that count, least recently used first.
        self._buckets: dict[int, OrderedDict[Hashable, None]] = {}
        self._min = 0

    def __contains__(self, key: Hashable) -> bool:
        return key in self._count

    def __len__(self) -> int:
        return len(self._count)

    def keys(self) -> Iterator[Hashable]:
        return iter(self._count)

    def count(self, key: Hashable) -> int:
        """In-cache access count of a resident key."""
        return self._count[key]

    def _unlink(self, key: Hashable, count: int) -> None:
        bucket = self._buckets[count]
        del bucket[key]
        if not bucket:
            del self._buckets[count]
            if self._min == count:
                # Callers relink at count+1 (touch) or reset _min (insert/remove).
                self._min = count + 1

    def touch(self, key: Hashable) -> None:
        count = self._count[key]
        self._unlink(key, count)
        self._count[key] = count + 1
        self._buckets.setdefault(count + 1, OrderedDict())[key] = None

    def insert(self, key: Hashable) -> list[Hashable]:
        if key in self._count:
            raise ValueError(f"{key!r} is already resident")
        if self.capacity == 0:
            return [key]
        evicted = []
        while len(self._count) >= self.capacity:
            bucket = self._buckets[self._min]
            victim, _ = bucket.popitem(last=False)
            del self._count[victim]
            evicted.append(victim)
            if not bucket:
                del self._buckets[self._min]
                self._min = min(self._buckets) if self._buckets else 0
        self._count[key] = 1
        self._buckets.setdefault(1, OrderedDict())[key] = None
        self._min = 1
        return evicted

    def remove(self, key: Hashable) -> None:
        count = self._count.pop(key)
        bucket = self._buckets[count]
        del bucket[key]
        if not bucket:
            del self._buckets[count]
            if self._min == count:
                self._min = min(self._buckets) if self._buckets else 0
