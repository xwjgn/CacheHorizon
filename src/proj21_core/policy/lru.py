"""Least recently used."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Iterator

from .base import ReplacementPolicy

__all__ = ["LRUPolicy"]


class LRUPolicy(ReplacementPolicy):
    """Evicts the key whose last access or admission is oldest."""

    name = "lru"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._order: OrderedDict[Hashable, None] = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        return key in self._order

    def __len__(self) -> int:
        return len(self._order)

    def keys(self) -> Iterator[Hashable]:
        return iter(self._order)

    def touch(self, key: Hashable) -> None:
        self._order.move_to_end(key)

    def insert(self, key: Hashable) -> list[Hashable]:
        if key in self._order:
            raise ValueError(f"{key!r} is already resident")
        if self.capacity == 0:
            return [key]
        self._order[key] = None
        evicted = []
        while len(self._order) > self.capacity:
            evicted.append(self._order.popitem(last=False)[0])
        return evicted

    def remove(self, key: Hashable) -> None:
        del self._order[key]
