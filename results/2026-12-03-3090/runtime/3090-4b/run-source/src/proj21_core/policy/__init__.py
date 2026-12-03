"""Replacement policies (docs/ARCHITECTURE.md section 4.1, ``policy/``).

A policy decides which blocks one tier keeps. Recovery order and in-flight
budgets are a separate decision in ``proj21_core.scheduling``; the first P1
experiment keeps the policy fixed and swaps only the scheduler.
"""

from __future__ import annotations

from .arc import ARCPolicy
from .base import ReplacementPolicy
from .lfu import LFUPolicy
from .lru import LRUPolicy

__all__ = ["ReplacementPolicy", "LRUPolicy", "LFUPolicy", "ARCPolicy", "POLICIES", "make_policy"]

POLICIES: dict[str, type[ReplacementPolicy]] = {
    cls.name: cls for cls in (LRUPolicy, LFUPolicy, ARCPolicy)
}


def make_policy(name: str, capacity: int) -> ReplacementPolicy:
    """Build a policy by its configuration name (``lru``, ``lfu``, ``arc``)."""
    try:
        cls = POLICIES[name]
    except KeyError:
        raise ValueError(f"unknown policy {name!r}; choose from {sorted(POLICIES)}") from None
    return cls(capacity)
