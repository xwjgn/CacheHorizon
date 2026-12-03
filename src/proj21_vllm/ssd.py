"""Bounded, process-local disk secondary tier for the vLLM scheduler.

The scheduler owns primary slot pins until it consumes JobResult. A single
I/O worker serializes disk allocation and copying, and publishes a store's
entire key set only after all its writes succeed. The index lock is never
held for file I/O. Restarting the engine starts a fresh ephemeral cache.
"""

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait
import json
import logging
import os
from pathlib import Path
from threading import Lock
import time
import uuid

from proj21_storage.ssd_file import SsdExtentStore
from vllm.v1.kv_offload.base import Locality, LookupResult, Medium, OffloadingEvent, RequestOffloadingContext
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager

logger = logging.getLogger(__name__)


class ExtentDiskTier(SecondaryTierManager):
    medium = Medium.STORAGE

    def __init__(
        self,
        offloading_spec,
        primary_kv_view,
        tier_type,
        *,
        directory,
        capacity_bytes,
        events_path=None,
        cold_readback=False,
        backpressure_detector=None,
    ):
        super().__init__(offloading_spec, primary_kv_view, tier_type, backpressure_detector)
        self.locality = Locality.LOCAL
        if cold_readback and not hasattr(os, "posix_fadvise"):
            raise ValueError("cold readback requires POSIX file-cache advice")
        self._cold = cold_readback
        if not primary_kv_view.c_contiguous or primary_kv_view.readonly:
            raise ValueError("primary KV memory must be contiguous and writable")
        if capacity_bytes < self.block_size_bytes:
            raise ValueError("disk capacity must fit a KV chunk")
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)
        self._flat = primary_kv_view.cast("B")
        self._slots = primary_kv_view.shape[0]
        self._chunks = OrderedDict()
        self._stores = Counter()
        self._readers = Counter()
        self._lock = Lock()
        kv_events = getattr(offloading_spec, "kv_events_config", None)
        self._events = [] if getattr(kv_events, "enable_kv_cache_events", False) else None
        self._jobs = {}
        self._closed = False
        self._event_file = None
        self.store = SsdExtentStore(
            folder / f"kv-{uuid.uuid4().hex}.cache", capacity_bytes, alignment=1, delete_on_close=True
        )
        try:
            if events_path is not None:
                self._event_file = open(events_path, "x", encoding="utf-8", buffering=1)
            self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cachehorizon-kv")
        except BaseException:
            self.store.close()
            if self._event_file is not None:
                self._event_file.close()
            raise

    def on_new_request(self, req_context):
        return RequestOffloadingContext()

    def lookup(self, key, req_context):
        if self._closed:
            return LookupResult.MISS
        with self._lock:
            if key in self._chunks:
                return LookupResult.HIT
            if self._stores[key]:
                return LookupResult.RETRY
        return LookupResult.MISS

    def _reserve(self, protected):
        extent = self.store.allocate(self.block_size_bytes)
        if extent is None:
            with self._lock:
                victim = next((k for k in self._chunks if k not in protected and not self._readers[k]), None)
                if victim is None:
                    raise BufferError("disk tier full; no eligible extent")
                old = self._chunks.pop(victim)
                self._emit([victim], removed=True)
            self.store.free(old)
            extent = self.store.allocate(self.block_size_bytes)
        if extent is None:
            raise BufferError("cannot allocate a KV extent")
        return extent

    def _transfer(self, load, pairs):
        if load:
            if self._cold:
                # Diagnostic only: a successful write can still be dirty in the OS.
                # Flush before asking Linux to evict the cache file's clean pages.
                self.store.file.sync()
                with self.store.file.path.open("rb") as fd:
                    os.posix_fadvise(fd.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            for key, slot in pairs:
                with self._lock:
                    extent = self._chunks[key]
                    self._chunks.move_to_end(key)
                try:
                    self.store.readinto(extent, self._slot(slot))
                except OSError:
                    # The parent drops failed promotion destinations. Remove
                    # the disk source too: a later lookup must allow recompute.
                    with self._lock:
                        del self._chunks[key]
                        self._emit([key], removed=True)
                    self.store.free(extent)
                    raise
            return
        protected = {key for key, _ in pairs}
        if len(protected) * self.block_size_bytes > self.store.file.capacity:
            raise BufferError("write batch exceeds disk capacity")
        allocated = {}
        try:
            for key, slot in pairs:
                with self._lock:
                    if key in self._chunks or key in allocated:
                        continue
                extent = self._reserve(protected)
                allocated[key] = extent
                self.store.write(extent, self._slot(slot))
            with self._lock:
                self._chunks.update(allocated)
                self._emit(list(allocated), removed=False)
        except BaseException:
            for extent in allocated.values():
                self.store.free(extent)
            raise

    def _emit(self, keys, removed):
        if self._events is not None and keys:
            self._events.append(
                OffloadingEvent(
                    keys=keys,
                    medium=self.medium,
                    removed=removed,
                    locality=self.locality,
                    ownership=self.tier_type,
                )
            )

    def take_events(self):
        with self._lock:
            if self._events is None:
                return ()
            events, self._events = self._events, []
            return events

    def _slot(self, slot):
        begin = slot * self.block_size_bytes
        return self._flat[begin : begin + self.block_size_bytes]

    @staticmethod
    def _thread_reads():
        try:
            for line in Path("/proc/thread-self/io").read_text().splitlines():
                if line.startswith("read_bytes:"):
                    return int(line.split()[1])
        except OSError:
            pass
        return None

    def _run(self, job_id, req_id, load, pairs):
        start = time.monotonic()
        before = self.store.file.stats()
        before_disk = self._thread_reads() if self._cold and load else None
        error = None
        try:
            self._transfer(load, pairs)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            logger.exception("Disk KV job %s failed", job_id)
        elapsed = time.monotonic() - start
        after = self.store.file.stats()
        transferred = (
            after.bytes_read - before.bytes_read if load else after.bytes_written - before.bytes_written
        )
        if self._event_file is not None:
            event = dict(
                job=job_id,
                request=req_id,
                op="read" if load else "write",
                keys=[k.hex() for k, _ in pairs],
                slots=[s for _, s in pairs],
                bytes=transferred,
                seconds=elapsed,
                error=error,
            )
            if before_disk is not None:
                after_disk = self._thread_reads()
                event["kernel_read_bytes"] = None if after_disk is None else after_disk - before_disk
            try:
                self._event_file.write(json.dumps(event) + "\n")
            except OSError:
                # A trace failure must not strand the primary tier's pinned slots.
                logger.exception("Cannot write disk KV trace")
        return JobResult(
            job_id=job_id, success=error is None, transfer_bytes=transferred, transfer_time=elapsed
        )

    def _submit(self, job, load):
        if self._closed or job.job_id in self._jobs:
            raise ValueError("closed tier or duplicate job ID")
        if len(job.keys) != len(job.chunk_ids):
            raise ValueError("keys and primary slots differ in length")
        pairs = [(key, int(slot)) for key, slot in zip(job.keys, job.chunk_ids)]
        if any(slot < 0 or slot >= self._slots for _, slot in pairs):
            raise ValueError("primary slot outside shared region")
        pins = self._readers if load else self._stores
        keys = tuple(key for key, _ in pairs)
        with self._lock:
            pins.update(keys)
        try:
            future = self._worker.submit(self._run, job.job_id, job.req_context.req_id, load, pairs)
        except BaseException:
            with self._lock:
                pins.subtract(keys)
                pins += Counter()
            raise
        self._jobs[job.job_id] = future, pins, keys

    def submit_store(self, job_metadata):
        self._submit(job_metadata, False)

    def submit_load(self, job_metadata):
        self._submit(job_metadata, True)

    def get_finished_jobs(self):
        results = []
        for job_id, (future, pins, keys) in list(self._jobs.items()):
            if future.done():
                results.append(future.result())
                del self._jobs[job_id]
                with self._lock:
                    for key in keys:
                        pins[key] -= 1
                        if not pins[key]:
                            del pins[key]
        return results

    def has_pending_work(self):
        return bool(self._jobs)

    def drain_jobs(self):
        wait([future for future, _, _ in self._jobs.values()])
        # The 0.32 tiering manager calls drain on cache reset, including live
        # weight updates. This ephemeral index has no new weight generation
        # supplied at that hook, so discard it before primary slots are reused.
        with self._lock:
            old, self._chunks = self._chunks, OrderedDict()
            self._emit(list(old), removed=True)
        for extent in old.values():
            self.store.free(extent)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._worker.shutdown(wait=True)
        self._flat.release()
        self._primary_kv_view = None  # drop this reference, without releasing another tier's borrowed view
        self.store.close()
        if self._event_file is not None:
            self._event_file.close()
