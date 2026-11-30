"""Shared helpers for tests (not a test module)."""

from __future__ import annotations


class Opaque:
    """Wraps a backend and hides its host views, like the SSD tier.

    ``refuse`` makes every submission raise, as a backend does for an I/O it
    cannot accept. ``inner`` stays reachable so tests can inspect the bytes.
    """

    def __init__(self, inner):
        self.inner = inner
        self.tier = inner.tier
        self.owner = inner.owner
        self.refuse = False

    def reserve(self, nbytes):
        return self.inner.reserve(nbytes)

    def release(self, reservation):
        self.inner.release(reservation)

    def submit_write(self, reservation, src, offset=0):
        if self.refuse:
            raise ValueError("submission refused")
        return self.inner.submit_write(reservation, src, offset)

    def submit_read(self, reservation, dst, offset=0, nbytes=None):
        if self.refuse:
            raise ValueError("submission refused")
        return self.inner.submit_read(reservation, dst, offset, nbytes)

    def poll_completions(self, max_items=None):
        return self.inner.poll_completions(max_items)

    def cancel(self, op_id):
        return self.inner.cancel(op_id)

    def usage(self):
        return self.inner.usage()

    def close(self):
        self.inner.close()


def host_bytes(backend, reservation, nbytes):
    """The first ``nbytes`` stored in ``reservation``, through any wrapper."""
    inner = getattr(backend, "inner", backend)
    return bytes(inner.view(reservation, 0, nbytes))
