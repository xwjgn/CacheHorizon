"""Adaptive Replacement Cache (Megiddo and Modha, FAST 2003).

Fixed-size semantics: ``capacity`` counts equally sized blocks, so the
original page-count algorithm applies unchanged (DEVELOPMENT.md section 6.4
asks for the fixed-size or byte-capacity variant to be stated; a block count
is the byte budget divided by the block size here).

T1 holds keys seen once since admission, T2 keys accessed again; B1 and B2
are ghost lists of keys recently evicted from T1 and T2. ``p`` is the
adaptive target size of T1.

Two deviations from the paper, both needed because a tier in a hierarchy can
lose keys without evicting them:

* ``remove`` (promotion to a faster tier) deletes a key from T1/T2 without a
  ghost entry, so the cache can be below capacity while ghosts exist;
  ``REPLACE`` therefore runs only when the resident set is actually full.
* ghost lists are trimmed so that ``|T1|+|T2|+|B1|+|B2| <= 2c`` always holds.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Iterator
from itertools import chain

from .base import ReplacementPolicy

__all__ = ["ARCPolicy"]


class ARCPolicy(ReplacementPolicy):
    name = "arc"

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self.t1: OrderedDict[Hashable, None] = OrderedDict()
        self.t2: OrderedDict[Hashable, None] = OrderedDict()
        self.b1: OrderedDict[Hashable, None] = OrderedDict()
        self.b2: OrderedDict[Hashable, None] = OrderedDict()
        self.p = 0.0

    def __contains__(self, key: Hashable) -> bool:
        return key in self.t1 or key in self.t2

    def __len__(self) -> int:
        return len(self.t1) + len(self.t2)

    def keys(self) -> Iterator[Hashable]:
        return chain(self.t1, self.t2)

    def touch(self, key: Hashable) -> None:
        if key in self.t1:
            del self.t1[key]
            self.t2[key] = None
        else:
            self.t2.move_to_end(key)  # KeyError when absent

    def _replace(self, key_in_b2: bool) -> list[Hashable]:
        if len(self.t1) + len(self.t2) < self.capacity:
            return []
        t1 = len(self.t1)
        if self.t1 and (not self.t2 or (key_in_b2 and t1 == self.p) or t1 > self.p):
            victim = self.t1.popitem(last=False)[0]
            self.b1[victim] = None
        else:
            victim = self.t2.popitem(last=False)[0]
            self.b2[victim] = None
        return [victim]

    def insert(self, key: Hashable) -> list[Hashable]:
        if key in self:
            raise ValueError(f"{key!r} is already resident")
        c = self.capacity
        if c == 0:
            return [key]
        if key in self.b1:
            self.p = min(self.p + max(len(self.b2) / len(self.b1), 1.0), float(c))
            del self.b1[key]
            evicted = self._replace(False)
            self.t2[key] = None
        elif key in self.b2:
            self.p = max(self.p - max(len(self.b1) / len(self.b2), 1.0), 0.0)
            del self.b2[key]
            evicted = self._replace(True)
            self.t2[key] = None
        else:
            if len(self.t1) + len(self.b1) >= c:
                if len(self.t1) < c:
                    self.b1.popitem(last=False)
                    evicted = self._replace(False)
                else:
                    # T1 alone fills the cache: drop its LRU key without a ghost.
                    evicted = [self.t1.popitem(last=False)[0]]
            else:
                total = len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2)
                if total >= 2 * c and self.b2:
                    self.b2.popitem(last=False)
                evicted = self._replace(False)
            self.t1[key] = None
        while len(self.t1) + len(self.t2) + len(self.b1) + len(self.b2) > 2 * c:
            (self.b2 if self.b2 else self.b1).popitem(last=False)
        return evicted

    def remove(self, key: Hashable) -> None:
        if key in self.t1:
            del self.t1[key]
        else:
            del self.t2[key]
