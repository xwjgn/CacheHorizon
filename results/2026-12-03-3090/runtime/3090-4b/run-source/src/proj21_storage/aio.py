"""Threaded, explicitly enabled SSD extent I/O.

Submissions retain the caller's buffer until a completion. Workers execute
positional file I/O, while poll only drains completed results. Smaller integer
priorities run first among eligible queued operations (submission order breaks
ties). One extent preserves submission order even across different priorities.
Worker count and optional aggregate active-byte limit bound dispatched work.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Callable

from proj21_core.tiers import Completion, IoStatus, default_clock
from .ssd_backend import SsdBackend, _Op
from .ssd_file import SsdExtentStore


class AsyncSsdBackend(SsdBackend):
    def __init__(self, store: SsdExtentStore, *, workers: int = 1, max_inflight_bytes: int | None = None,
                 clock: Callable[[], float] = default_clock, close_store: bool = True) -> None:
        if workers < 1 or (max_inflight_bytes is not None and max_inflight_bytes < 1):
            raise ValueError("workers and the active-byte budget must be positive")
        super().__init__(store, clock=clock, close_store=close_store)
        self._byte_budget = max_inflight_bytes
        self._condition = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._active: dict[int, _Op] = {}
        self._active_bytes = 0
        self._threads: list[threading.Thread] = []
        try:
            for index in range(workers):
                worker = threading.Thread(target=self._work, name=f"proj21-ssd-{index}", daemon=True)
                worker.start()
                self._threads.append(worker)
        except BaseException:
            self.close()
            raise

    @classmethod
    def create(cls, path: str | os.PathLike[str], capacity: int, *, workers: int = 1,
               max_inflight_bytes: int | None = None, clock: Callable[[], float] = default_clock,
               **store_options: Any) -> AsyncSsdBackend:
        store = SsdExtentStore(path, capacity, **store_options)
        try:
            return cls(store, workers=workers, max_inflight_bytes=max_inflight_bytes, clock=clock)
        except BaseException:
            store.close()
            raise

    def _enqueue_locked(self, op: _Op) -> None:
        if not isinstance(op.priority, int):
            raise ValueError("SSD operation priority must be an integer")
        if self._byte_budget is not None and op.buffer.nbytes > self._byte_budget:
            raise ValueError("one SSD operation exceeds the active-byte budget")
        self._condition.notify_all()

    def _take_locked(self) -> _Op | None:
        busy = {op.extent.offset for op in self._active.values()}
        best = None
        for op in self._pending.values():  # dict preserves submission order
            if op.extent.offset in busy:
                continue
            busy.add(op.extent.offset)  # subsequent I/O to this extent must wait
            if self._byte_budget is not None and op.buffer.nbytes + self._active_bytes > self._byte_budget:
                continue
            if best is None or op.priority < best.priority:
                best = op
        if best is not None:
            del self._pending[best.op_id]
            self._active[best.op_id] = best
            self._active_bytes += best.buffer.nbytes
        return best

    def _work(self) -> None:
        while True:
            with self._condition:
                while not self._closed:
                    op = self._take_locked()
                    if op is not None:
                        break
                    self._condition.wait()
                else:
                    return
            try:
                error = self._run(op)
            except BaseException as exc:
                # An exception on a background thread must still retire this
                # operation and unblock waiters and the extent's next owner.
                error = f"{type(exc).__name__}: {exc}"
            with self._condition:
                status = IoStatus.DONE if error is None else IoStatus.FAILED
                self._ready.append(Completion(op.op_id, op.kind, status, op.buffer.nbytes,
                                              op.submit_time, self._clock(), error))
                self._settle(op)
                self._active_bytes -= op.buffer.nbytes
                del self._active[op.op_id]
                del op
                self._condition.notify_all()

    def poll_completions(self, max_items: int | None = None) -> list[Completion]:
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be nonnegative")
        with self._lock:
            count = len(self._ready) if max_items is None else min(len(self._ready), max_items)
            return [self._ready.popleft() for _ in range(count)]

    def wait(self, op_id: int) -> None:
        """Wait for a specific submitted I/O; its completion stays pollable."""
        with self._condition:
            self._condition.wait_for(lambda: op_id not in self._pending and op_id not in self._active)

    def cancel(self, op_id: int) -> bool:
        with self._condition:
            cancelled = self._cancel_locked(op_id, "cancelled")
            if cancelled:
                self._condition.notify_all()
            return cancelled

    def close(self) -> None:
        """Reject submissions, cancel queued I/O, wait for active I/O and close."""
        with self._close_lock:
            with self._condition:
                if self._closed:
                    return
                self._closed = True
                for op_id in list(self._pending):
                    self._cancel_locked(op_id, "backend closed")
                self._condition.notify_all()
            for thread in self._threads:
                thread.join()
            if self.close_store:
                self.store.close()
