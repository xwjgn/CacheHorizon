"""Buffer helpers shared by the storage modules."""

from __future__ import annotations

from typing import Any


def as_bytes(data: Any) -> memoryview:
    """A flat byte view of any C-contiguous buffer (bytes, bytearray, array, ctypes, numpy)."""
    view = memoryview(data)
    return view if view.format == "B" and view.ndim == 1 else view.cast("B")
