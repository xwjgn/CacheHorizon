"""SSD file backend: one preallocated file addressed by extents.

``SsdFile`` does positioned reads and writes on the file. ``SsdExtentStore``
pairs it with an ``ExtentAllocator``; it is the physical SSD tier that
``proj21_storage`` owns (docs/ARCHITECTURE.md section 3) and that mode A's SSD
tier and the future async I/O layer (``aio.py``, P2) build on.

I/O paths:

* Linux and macOS use ``os.pwrite`` and ``os.preadv``/``os.pread``. They do not
  move a shared file position, so concurrent calls from several threads are
  safe.
* Windows (the development machines) has no positioned I/O in ``os``; the
  fallback seeks and then reads or writes through ``io.FileIO`` under a lock.
  It can be forced with ``positional=False`` to test it on Linux.

Both paths loop until the whole range is done, because a single call may
transfer fewer bytes than asked (a *short* read or write). A read that
reaches end of file raises ``ShortIOError``; a write that makes no progress
raises ``OSError``. A failed write leaves the target range with undefined
content: the caller must treat that destination as failed and must not
publish it (DEVELOPMENT.md section 3.2).

The file is a cache, not a durable store: nothing is fsynced unless the
caller asks with ``sync()``, and there is no on-disk index, so its content
is not meaningful after a restart. Reads may be served from the OS page
cache; SSD bandwidth measurements in P2 must bypass or drop it (for example
with ``O_DIRECT`` and aligned buffers) and say so.

Fault injection (``FaultPlan``) exercises the error paths without a faulty
disk: short transfers, I/O errors, premature end of file and a full disk.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
import io
import os
from pathlib import Path
import random
import threading
from typing import Any

from .errors import ShortIOError, StaleAllocationError
from .extent import Extent, ExtentAllocator, ExtentStats


@dataclass(frozen=True)
class FaultPlan:
    """Deterministic faults applied to the low-level read/write calls.

    Calls are numbered from 1 across reads and writes of one file.

    ``max_io_bytes``         cap every call at this many bytes (short I/O)
    ``eio_calls``            these calls raise ``OSError(EIO)``
    ``eof_calls``            these read calls return 0 bytes (premature EOF)
    ``enospc_after_bytes``   writes fail with ``ENOSPC`` once this many bytes
                             have been written through the file
    ``eio_rate``, ``seed``   additionally fail calls at random with ``EIO``
    """

    max_io_bytes: int | None = None
    eio_calls: frozenset[int] = frozenset()
    eof_calls: frozenset[int] = frozenset()
    enospc_after_bytes: int | None = None
    eio_rate: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_io_bytes is not None and self.max_io_bytes <= 0:
            raise ValueError("max_io_bytes must be positive")
        if self.enospc_after_bytes is not None and self.enospc_after_bytes < 0:
            raise ValueError("enospc_after_bytes must be nonnegative")
        if not 0.0 <= self.eio_rate <= 1.0:
            raise ValueError("eio_rate must be within [0, 1]")


@dataclass(frozen=True, slots=True)
class SsdFileStats:
    capacity: int
    bytes_read: int
    bytes_written: int
    read_calls: int
    write_calls: int
    short_reads: int
    short_writes: int
    errors: int


def _as_bytes(data: Any) -> memoryview:
    view = memoryview(data)
    return view if view.format == "B" and view.ndim == 1 else view.cast("B")


class SsdFile:
    """A file of ``capacity`` bytes with whole-range positioned I/O.

    ``exist_ok=False`` refuses to open an existing path, so a typo cannot
    overwrite a real file; with ``exist_ok=True`` an existing file is reused
    and extended (never shrunk). ``preallocate=True`` reserves the blocks up
    front with ``posix_fallocate`` where available, so a full disk shows up
    at startup instead of in the middle of a transfer; otherwise the file is
    only extended (possibly sparse).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        capacity: int,
        *,
        exist_ok: bool = False,
        preallocate: bool = True,
        faults: FaultPlan | None = None,
        positional: bool | None = None,
        delete_on_close: bool = False,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        available = hasattr(os, "pwrite") and hasattr(os, "pread")
        if positional is None:
            positional = available
        elif positional and not available:
            raise ValueError("positioned I/O is not available on this platform")
        self.path = Path(path)
        self.capacity = capacity
        self.faults = faults
        self.delete_on_close = delete_on_close
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)
        if not exist_ok:
            flags |= os.O_EXCL
        self._fd = os.open(self.path, flags, 0o600)
        try:
            size = os.fstat(self._fd).st_size
            if size < capacity:
                self._extend(size, preallocate)
        except BaseException:
            os.close(self._fd)
            if not exist_ok:
                self.path.unlink(missing_ok=True)
            raise
        self._positional = positional
        self._file = None if positional else io.FileIO(self._fd, "r+", closefd=False)
        self._seek_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._rng = random.Random(faults.seed if faults else 0)
        self._calls = 0
        self._fault_written = 0
        self._closed = False
        self._bytes_read = self._bytes_written = 0
        self._read_calls = self._write_calls = 0
        self._short_reads = self._short_writes = 0
        self._errors = 0

    # ----------------------------------------------------------- public API

    @property
    def positional(self) -> bool:
        return self._positional

    @property
    def closed(self) -> bool:
        return self._closed

    def write_at(self, offset: int, data: Any) -> None:
        """Write all of ``data`` at ``offset`` or raise."""
        view = _as_bytes(data)
        self._check_range(offset, view.nbytes)
        done = 0
        try:
            while done < view.nbytes:
                written = self._write_once(view[done:], offset + done)
                if written <= 0:
                    raise OSError(errno.EIO, f"write at {offset + done} made no progress")
                if written < view.nbytes - done:
                    self._count(short_writes=1)
                done += written
        except OSError:
            self._count(errors=1)
            raise
        finally:
            self._count(bytes_written=done)

    def readinto_at(self, offset: int, buffer: Any) -> None:
        """Fill all of ``buffer`` from ``offset`` or raise."""
        view = _as_bytes(buffer)
        if view.readonly:
            raise TypeError("readinto needs a writable buffer")
        self._check_range(offset, view.nbytes)
        done = 0
        try:
            while done < view.nbytes:
                got = self._read_once(view[done:], offset + done)
                if got <= 0:
                    raise ShortIOError(
                        errno.EIO, f"end of file at {offset + done} while reading {self.path}"
                    )
                if got < view.nbytes - done:
                    self._count(short_reads=1)
                done += got
        except OSError:
            self._count(errors=1)
            raise
        finally:
            self._count(bytes_read=done)

    def read_at(self, offset: int, nbytes: int) -> bytes:
        buffer = bytearray(nbytes)
        self.readinto_at(offset, buffer)
        return bytes(buffer)

    def write_extent(self, extent: Extent, data: Any, start: int = 0) -> None:
        view = _as_bytes(data)
        self._check_extent(extent, start, view.nbytes)
        self.write_at(extent.offset + start, view)

    def readinto_extent(self, extent: Extent, buffer: Any, start: int = 0) -> None:
        view = _as_bytes(buffer)
        self._check_extent(extent, start, view.nbytes)
        self.readinto_at(extent.offset + start, view)

    def read_extent(self, extent: Extent, start: int = 0, nbytes: int | None = None) -> bytes:
        if nbytes is None:
            nbytes = extent.requested - start
        self._check_extent(extent, start, nbytes)
        return self.read_at(extent.offset + start, nbytes)

    def sync(self) -> None:
        os.fsync(self._fd)

    def stats(self) -> SsdFileStats:
        with self._stats_lock:
            return SsdFileStats(
                capacity=self.capacity,
                bytes_read=self._bytes_read,
                bytes_written=self._bytes_written,
                read_calls=self._read_calls,
                write_calls=self._write_calls,
                short_reads=self._short_reads,
                short_writes=self._short_writes,
                errors=self._errors,
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._file is not None:
            self._file.close()
        os.close(self._fd)
        if self.delete_on_close:
            self.path.unlink(missing_ok=True)

    def __enter__(self) -> SsdFile:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------- internal

    def _extend(self, size: int, preallocate: bool) -> None:
        if preallocate and hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(self._fd, size, self.capacity - size)
                return
            except OSError as error:
                # Some file systems do not implement it; ENOSPC must surface.
                if error.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                    raise
        os.ftruncate(self._fd, self.capacity)

    def _check_range(self, offset: int, nbytes: int) -> None:
        if self._closed:
            raise ValueError(f"{self.path} is closed")
        if offset < 0 or nbytes < 0 or offset + nbytes > self.capacity:
            raise ValueError(f"range [{offset}, {offset + nbytes}) is outside [0, {self.capacity})")

    def _check_extent(self, extent: Extent, start: int, nbytes: int) -> None:
        if start < 0 or nbytes < 0 or start + nbytes > extent.requested:
            raise ValueError(
                f"range [{start}, {start + nbytes}) is outside the payload [0, {extent.requested})"
            )
        if extent.end > self.capacity:
            raise ValueError(f"{extent!r} lies outside the file")

    def _count(self, **deltas: int) -> None:
        with self._stats_lock:
            for name, delta in deltas.items():
                setattr(self, f"_{name}", getattr(self, f"_{name}") + delta)

    def _inject(self, kind: str, nbytes: int) -> int:
        """Apply the fault plan to one call; returns how many bytes it may move."""
        plan = self.faults
        if plan is None:
            return nbytes
        with self._stats_lock:
            self._calls += 1
            call = self._calls
            if call in plan.eio_calls or (plan.eio_rate and self._rng.random() < plan.eio_rate):
                raise OSError(errno.EIO, f"injected I/O error on {kind} call {call}")
            if kind == "read" and call in plan.eof_calls:
                return 0
            if plan.max_io_bytes is not None:
                nbytes = min(nbytes, plan.max_io_bytes)
            if kind == "write" and plan.enospc_after_bytes is not None:
                room = plan.enospc_after_bytes - self._fault_written
                if room <= 0:
                    raise OSError(errno.ENOSPC, "injected: no space left on device")
                nbytes = min(nbytes, room)
                self._fault_written += nbytes
            return nbytes

    def _write_once(self, view: memoryview, offset: int) -> int:
        allowed = self._inject("write", view.nbytes)
        view = view[:allowed]
        self._count(write_calls=1)
        if self._positional:
            return os.pwrite(self._fd, view, offset)
        file = self._fallback_file()
        with self._seek_lock:
            file.seek(offset)
            return file.write(view) or 0

    def _read_once(self, view: memoryview, offset: int) -> int:
        allowed = self._inject("read", view.nbytes)
        self._count(read_calls=1)
        if allowed == 0:
            return 0
        view = view[:allowed]
        if self._positional:
            if hasattr(os, "preadv"):
                return os.preadv(self._fd, [view], offset)
            data = os.pread(self._fd, view.nbytes, offset)
            view[: len(data)] = data
            return len(data)
        file = self._fallback_file()
        with self._seek_lock:
            file.seek(offset)
            return file.readinto(view) or 0

    def _fallback_file(self) -> io.FileIO:
        if self._file is None:
            raise RuntimeError("the positioned I/O path has no seekable file object")
        return self._file


class SsdExtentStore:
    """SSD extents together with the file that backs them.

    Callers: mode A's SSD tier and the SSD ``TierBackend``. Ownership: an
    ``Extent`` belongs to the caller until passed to ``free``; ``free`` is
    called only in the reclaim step of a migration. Failure semantics:
    ``allocate`` returns ``None`` when no extent fits; I/O through an extent
    that is not live raises ``StaleAllocationError``; I/O errors propagate as
    ``OSError`` and leave the extent allocated (the caller frees it).
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        capacity: int,
        *,
        alignment: int = 4096,
        fit: str = "best",
        exist_ok: bool = False,
        preallocate: bool = True,
        faults: FaultPlan | None = None,
        positional: bool | None = None,
        delete_on_close: bool = False,
    ) -> None:
        self.allocator = ExtentAllocator(capacity, alignment=alignment, fit=fit)
        self.file = SsdFile(
            path,
            capacity,
            exist_ok=exist_ok,
            preallocate=preallocate,
            faults=faults,
            positional=positional,
            delete_on_close=delete_on_close,
        )

    def allocate(self, nbytes: int) -> Extent | None:
        return self.allocator.allocate(nbytes)

    def allocate_scattered(self, nbytes: int, max_pieces: int) -> list[Extent] | None:
        return self.allocator.allocate_scattered(nbytes, max_pieces)

    def free(self, extent: Extent) -> None:
        self.allocator.free(extent)

    def resize(self, extent: Extent, nbytes: int) -> Extent | None:
        return self.allocator.resize(extent, nbytes)

    def write(self, extent: Extent, data: Any, start: int = 0) -> None:
        self._require_live(extent)
        self.file.write_extent(extent, data, start)

    def readinto(self, extent: Extent, buffer: Any, start: int = 0) -> None:
        self._require_live(extent)
        self.file.readinto_extent(extent, buffer, start)

    def read(self, extent: Extent, start: int = 0, nbytes: int | None = None) -> bytes:
        self._require_live(extent)
        return self.file.read_extent(extent, start, nbytes)

    def stats(self) -> tuple[ExtentStats, SsdFileStats]:
        return self.allocator.stats(), self.file.stats()

    def check_invariants(self) -> None:
        self.allocator.check_invariants()

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> SsdExtentStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _require_live(self, extent: Extent) -> None:
        if not self.allocator.is_live(extent):
            raise StaleAllocationError(f"{extent!r} is not a live extent of this store")
