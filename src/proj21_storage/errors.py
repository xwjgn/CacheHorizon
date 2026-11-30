"""Exceptions shared by the physical storage allocators and backends.

Failure semantics used across ``proj21_storage``:

* Normal capacity pressure is not an exception. ``allocate`` returns ``None``
  and leaves the allocator unchanged, so the caller can evict and retry.
* Invalid arguments raise ``ValueError``.
* Releasing something that is not a live allocation of this allocator (double
  free, a stale handle after resize or reuse, a foreign handle) raises
  ``InvalidFreeError`` and changes nothing. The caller has lost track of
  ownership and must not continue as if the release had happened.
* ``InvariantError`` means internal state is inconsistent. It is raised by the
  ``check_invariants`` helpers and never caught inside this package.
"""

from __future__ import annotations


class StorageError(Exception):
    """Base class for errors raised by proj21_storage."""


class InvalidFreeError(StorageError):
    """A release named an allocation that is not live (double, stale or foreign)."""


class StaleAllocationError(StorageError):
    """Data access through a handle whose allocation is no longer live."""


class InvariantError(StorageError):
    """Allocator bookkeeping violated one of its documented invariants."""


class ShortIOError(StorageError, OSError):
    """A read hit end of file before the requested range was filled."""
