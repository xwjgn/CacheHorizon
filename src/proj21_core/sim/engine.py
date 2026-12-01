"""Minimal discrete-event simulation of KV recovery on one GPU server.

Research plan section 2.2: request arrivals, link bandwidth and queueing,
the staging limit, I/O completion, demand readiness and the active-decode
budget. The first P1 round fixes placement (each request's reused prefix is
already split into GPU/CPU/SSD runs by a logical replay) and swaps only the
recovery scheduler.

Model, per request:

1. *Arrival*: the request joins the GPU admission queue (first come, first
   served, like vLLM's waiting queue). Its SSD-resident chunks may be read
   into host staging from now on, if the scheduler chooses to (prefetch).
2. *Dispatch* (the KV demand time): the head of the queue is admitted when
   its prompt fits in the free GPU KV space. Its GPU blocks now exist, so
   H2D copies may start. CPU-resident chunks need H2D only; SSD-resident
   chunks need an SSD read, then H2D.
3. *Ready*: every reused block is on the GPU. ``ready - dispatch`` is the
   recovery wait (the access-latency definition of DEVELOPMENT.md 7.1, with
   dispatch as the demand time); 0 for requests with nothing to recover.
4. *Prefill* of the tokens not reused, in vLLM-style iterations (chunked
   prefill with a token budget, decodes first), then *decode* one token per
   iteration until the trace's output length.

Resources: the SSD (one operation at a time, shared by recovery reads and
the write-back of demoted blocks), the H2D link (one operation at a time),
host staging memory, GPU KV space and the GPU itself. The hard limits
(staging, the prefetch share of staging, the write-back buffer, FCFS
dispatch) are the same for every scheduler. Below the write-back buffer the
scheduler decides each SSD operation (``choose_ssd``: a read, a write or
idle); at or above it the simulator writes first, whatever the scheduler.
A request's write-back joins the backlog when its prefill finishes; from its
dispatch on, its size is announced to schedulers as ``write_inflow_bytes``.

Not modelled (stated in every result): layer-wise overlap of H2D with
compute, GPU memory taken by the GPU-tier prefix cache, preemption,
prefill attention cost, D2H offload traffic, SSD internal parallelism and
read/write interference beyond sharing one queue, recompute-instead-of-load.
All times are simulated seconds.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
import heapq
import time

from ..scheduling.base import WRITE, Estimates, Link, RecoveryScheduler, RecoveryView, SsdState
from .model import HardwareProfile, SimRequest, SloSpec

__all__ = ["RequestRecord", "SimResult", "Simulator", "simulate"]

_ARRIVAL, _SSD_DONE, _H2D_DONE, _GPU_DONE = range(4)
_CPU, _SSD = 1, 2


@dataclass(slots=True)
class RequestRecord:
    """Simulated timeline of one request (seconds)."""

    rid: int
    arrival: float
    category: str
    input_tokens: int
    output_tokens: int
    ttft_target: float
    cpu_bytes: int
    ssd_bytes: int
    # Recovery time if this request had both links to itself from dispatch on
    # and nothing was prefetched: the part no ordering can remove without
    # prefetching (SSD reads back to back, H2D overlapped except the last chunk).
    recovery_floor: float = 0.0
    dispatch: float = -1.0
    ready: float = -1.0
    first_token: float = -1.0
    finish: float = -1.0
    tpot_mean: float | None = None
    prefetched_bytes: int = 0

    @property
    def needs_recovery(self) -> bool:
        return self.cpu_bytes + self.ssd_bytes > 0

    @property
    def recovery_wait(self) -> float:
        return self.ready - self.dispatch

    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival


@dataclass
class SimResult:
    records: list[RequestRecord]
    # Inter-token latency samples: (iteration end time, iteration seconds,
    # how many decode tokens saw it).
    tpot_samples: list[tuple[float, float, int]]
    end_time: float
    counters: dict = field(default_factory=dict)


class _Req:
    __slots__ = ("req", "rec", "view", "index", "ssd_chunks", "h2d_chunks", "chunks_left",
                 "prefetch_bytes", "prefill_left", "out", "decode_left", "decode_start_cum")

    def __init__(self, req: SimRequest, index: int, hw: HardwareProfile, slo: SloSpec):
        self.req = req
        self.index = index
        self.ssd_chunks: deque[int] = deque()
        self.h2d_chunks: deque[tuple[int, bool]] = deque()
        cpu = ssd = 0
        block = hw.block_bytes
        for tier, blocks in req.segments:
            if tier == 0:
                continue
            for start in range(0, blocks, hw.chunk_blocks):
                nbytes = min(hw.chunk_blocks, blocks - start) * block
                if tier == _CPU:
                    self.h2d_chunks.append((nbytes, False))
                    cpu += nbytes
                else:
                    self.ssd_chunks.append(nbytes)
                    ssd += nbytes
        self.chunks_left = len(self.h2d_chunks) + len(self.ssd_chunks)
        self.prefetch_bytes = 0
        reused_tokens = req.reused_blocks() * hw.block_tokens
        # At least the last prompt token is computed to produce the first token.
        self.prefill_left = max(1, req.input_tokens - reused_tokens)
        self.out = max(1, req.output_tokens)
        self.decode_left = 0
        self.decode_start_cum = 0.0
        target = slo.ttft_target(req.input_tokens)
        floor = 0.0
        if ssd:
            last = min(ssd, hw.chunk_blocks * block)
            floor = (len(self.ssd_chunks) * hw.ssd_op_latency_s + ssd / hw.ssd_read_bytes_per_s
                     + hw.h2d_op_latency_s + last / hw.h2d_bytes_per_s)
        if cpu + ssd:
            floor = max(floor, len(self.h2d_chunks) * hw.h2d_op_latency_s
                        + (cpu + ssd) / hw.h2d_bytes_per_s)
        self.rec = RequestRecord(req.rid, req.arrival, req.category, req.input_tokens,
                                 self.out, target, cpu, ssd, floor)
        self.view = RecoveryView(
            rid=req.rid, arrival=req.arrival, due=req.arrival + target,
            input_tokens=req.input_tokens, prefill_tokens=self.prefill_left,
            ssd_unread_bytes=ssd, not_on_gpu_bytes=cpu + ssd)


class Simulator:
    def __init__(self, requests: Sequence[SimRequest], scheduler: RecoveryScheduler,
                 hw: HardwareProfile = HardwareProfile(), slo: SloSpec = SloSpec(),
                 estimates: Estimates | None = None):
        self.requests = sorted(requests, key=lambda r: (r.arrival, r.rid))
        if len({r.rid for r in self.requests}) != len(self.requests):
            raise ValueError("request ids must be unique")
        self.hw, self.slo, self.scheduler = hw, slo, scheduler
        scheduler.bind(estimates or Estimates(hw.ssd_read_bytes_per_s, hw.h2d_bytes_per_s,
                                              hw.prefill_tokens_per_s, hw.ssd_write_bytes_per_s,
                                              hw.ssd_op_latency_s))

    # ----------------------------------------------------------------- events
    def _push(self, when: float, kind: int, data=None) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (when, self._seq, kind, data))

    def run(self) -> SimResult:
        hw = self.hw
        self._heap: list = []
        self._seq = 0
        self.now = 0.0
        self.reqs: dict[int, _Req] = {}
        self.queue: deque[_Req] = deque()
        self.n_arrived = self.n_dispatched = 0
        self.kv_used = 0
        self.ssd_pending: dict[int, _Req] = {}
        self.h2d_pending: dict[int, _Req] = {}
        self.ssd_busy = self.h2d_busy = self.gpu_busy = False
        self.wake_ssd = self.wake_h2d = False
        self.staging_used = self.prefetch_used = 0
        self.prefetch_cap = int(hw.staging_bytes * hw.prefetch_staging_fraction)
        self.write_backlog = 0
        self.write_inflow = 0
        self.ready_queue: deque[_Req] = deque()
        self.prefilling: deque[_Req] = deque()
        self.n_decode = 0
        self.decode_ctx = 0
        self.decode_heap: list = []
        self.iteration = 0
        self.cum_iter_time = 0.0
        self._batch: list = []
        self._batch_decode = 0
        self._batch_time = 0.0
        self.tpot_samples: list[tuple[float, float, int]] = []
        c = self.counters = {
            "ssd_read_bytes": 0, "ssd_prefetch_read_bytes": 0, "ssd_write_bytes": 0,
            "h2d_bytes": 0, "ssd_read_busy_s": 0.0, "ssd_write_busy_s": 0.0, "h2d_busy_s": 0.0,
            "gpu_busy_s": 0.0, "iterations": 0, "scheduler_calls": 0, "scheduler_seconds": 0.0,
            "scheduler_max_candidates": 0, "staging_peak_bytes": 0, "write_backlog_peak_bytes": 0,
            "prefill_tokens": 0, "decode_tokens": 0, "kv_token_seconds": 0.0,
            # Writes the hard limit issued (backlog at the write-back buffer)
            # while a read candidate (one the staging limits allow) existed:
            # no scheduler's choice at that moment could put the read first.
            "ssd_forced_write_ops": 0, "ssd_forced_write_s": 0.0,
        }
        for r in self.requests:
            self._push(r.arrival, _ARRIVAL, r)
        records: list[RequestRecord] = []
        while self._heap:
            self.now, _, kind, data = heapq.heappop(self._heap)
            if kind == _ARRIVAL:
                state = _Req(data, self.n_arrived, hw, self.slo)
                self.n_arrived += 1
                self.reqs[data.rid] = state
                records.append(state.rec)
                if state.ssd_chunks:
                    self.ssd_pending[data.rid] = state
                    self.wake_ssd = True
                self.queue.append(state)
            elif kind == _SSD_DONE:
                self._ssd_done(data)
            elif kind == _H2D_DONE:
                self._h2d_done(data)
            else:
                self._gpu_done()
            self._dispatch()
            # Links are only re-offered to the scheduler after something that
            # can change their candidates; GPU iterations alone cannot.
            if self.wake_ssd and not self.ssd_busy:
                self._kick_ssd()
            if self.wake_h2d and not self.h2d_busy:
                self._kick_h2d()
            self._kick_gpu()
        unfinished = [r.rec.rid for r in self.reqs.values() if r.rec.finish < 0]
        if unfinished:
            raise RuntimeError(f"simulation stalled with {len(unfinished)} unfinished requests "
                               f"(first {unfinished[:5]}); a scheduler left a link idle for good")
        c["iterations"] = self.iteration
        return SimResult(records, self.tpot_samples, self.now, dict(c))

    # -------------------------------------------------------------- admission
    def _dispatch(self) -> None:
        cap = self.hw.kv_capacity_tokens
        while self.queue:
            head = self.queue[0]
            need = head.req.input_tokens
            if self.kv_used + need > cap and self.kv_used > 0:
                return
            self.queue.popleft()
            self.n_dispatched += 1
            self.kv_used += need
            view = head.view
            view.dispatched = True
            view.dispatch_time = self.now
            view.queue_position = None
            head.rec.dispatch = self.now
            self.write_inflow += head.req.ssd_write_blocks * self.hw.block_bytes
            self.prefetch_used -= head.prefetch_bytes
            head.prefetch_bytes = 0
            self.scheduler.on_dispatch(view, self.now)
            self.wake_ssd = True
            if head.chunks_left == 0:
                self._make_ready(head)
            elif head.h2d_chunks:
                self.h2d_pending[head.req.rid] = head
                self.wake_h2d = True

    def _make_ready(self, state: _Req) -> None:
        state.rec.ready = self.now
        self.ready_queue.append(state)

    # ------------------------------------------------------------------- SSD
    def _pick(self, link: Link, candidates: list[RecoveryView]) -> _Req | None:
        c = self.counters
        c["scheduler_calls"] += 1
        c["scheduler_max_candidates"] = max(c["scheduler_max_candidates"], len(candidates))
        started = time.perf_counter()
        chosen = self.scheduler.pick(link, candidates, self.now)
        c["scheduler_seconds"] += time.perf_counter() - started
        if chosen is None:
            return None
        return self._candidate(chosen, candidates)

    def _candidate(self, chosen: RecoveryView, candidates: list[RecoveryView]) -> _Req:
        if not any(chosen is v for v in candidates):
            raise RuntimeError(f"{self.scheduler.name} picked a request that was not a candidate")
        return self.reqs[chosen.rid]

    def _ssd_candidates(self) -> list[RecoveryView]:
        """Requests whose next SSD chunk fits the staging limits now."""
        candidates: list[RecoveryView] = []
        if self.ssd_pending:
            hw = self.hw
            room = hw.staging_bytes - self.staging_used
            prefetch_room = min(room, self.prefetch_cap - self.prefetch_used)
            for pending in self.ssd_pending.values():
                nbytes = pending.ssd_chunks[0]
                view = pending.view
                if view.dispatched:
                    if nbytes <= room:
                        candidates.append(view)
                elif nbytes <= prefetch_room:
                    view.queue_position = pending.index - self.n_dispatched
                    candidates.append(view)
        return candidates

    def _kick_ssd(self) -> None:
        self.wake_ssd = False
        hw = self.hw
        candidates = self._ssd_candidates()
        if self.write_backlog >= hw.writeback_buffer_bytes:
            # Hard limit: the buffer is full, write-back goes first.
            self._write(forced=bool(candidates))
            return
        if not candidates:
            if self.write_backlog > 0:
                self._write()
            return
        c = self.counters
        c["scheduler_calls"] += 1
        c["scheduler_max_candidates"] = max(c["scheduler_max_candidates"], len(candidates))
        ssd = SsdState(
            write_backlog_bytes=self.write_backlog, write_buffer_bytes=hw.writeback_buffer_bytes,
            write_op_bytes=min(self.write_backlog, hw.chunk_blocks * hw.block_bytes),
            write_inflow_bytes=self.write_inflow, prefetch_staged_bytes=self.prefetch_used,
            prefetch_limit_bytes=self.prefetch_cap)
        started = time.perf_counter()
        choice = self.scheduler.choose_ssd(candidates, ssd, self.now)
        c["scheduler_seconds"] += time.perf_counter() - started
        if choice is None:
            self.wake_ssd = True  # the scheduler held the link: ask again next event
            return
        if choice == WRITE:
            if self.write_backlog == 0:
                raise RuntimeError(f"{self.scheduler.name} chose a write with no write-back pending")
            self._write()
            return
        assert isinstance(choice, RecoveryView)
        self._read(self._candidate(choice, candidates))

    def _read(self, state: _Req) -> None:
        hw = self.hw
        nbytes = state.ssd_chunks.popleft()
        state.view.ssd_unread_bytes -= nbytes
        if not state.ssd_chunks:
            del self.ssd_pending[state.req.rid]
        self.staging_used += nbytes
        c = self.counters
        c["staging_peak_bytes"] = max(c["staging_peak_bytes"], self.staging_used)
        c["ssd_read_bytes"] += nbytes
        if not state.view.dispatched:
            self.prefetch_used += nbytes
            state.prefetch_bytes += nbytes
            state.rec.prefetched_bytes += nbytes
            c["ssd_prefetch_read_bytes"] += nbytes
        duration = hw.ssd_op_latency_s + nbytes / hw.ssd_read_bytes_per_s
        c["ssd_read_busy_s"] += duration
        self.ssd_busy = True
        self.scheduler.on_ssd_op(False, duration, self.write_backlog)
        self._push(self.now + duration, _SSD_DONE, (state, nbytes))

    def _write(self, forced: bool = False) -> None:
        """One write-back operation. ``forced``: the hard limit issued it while
        a read candidate existed (counted in ``ssd_forced_write_*``)."""
        hw = self.hw
        nbytes = min(self.write_backlog, hw.chunk_blocks * hw.block_bytes)
        self.write_backlog -= nbytes
        duration = hw.ssd_op_latency_s + nbytes / hw.ssd_write_bytes_per_s
        c = self.counters
        c["ssd_write_bytes"] += nbytes
        c["ssd_write_busy_s"] += duration
        if forced:
            c["ssd_forced_write_ops"] += 1
            c["ssd_forced_write_s"] += duration
        self.ssd_busy = True
        self.scheduler.on_ssd_op(True, duration, self.write_backlog)
        self._push(self.now + duration, _SSD_DONE, None)

    def _ssd_done(self, data) -> None:
        self.ssd_busy = False
        self.wake_ssd = True
        if data is None:
            return
        state, nbytes = data
        state.h2d_chunks.append((nbytes, True))
        if state.view.dispatched:
            self.h2d_pending[state.req.rid] = state
            self.wake_h2d = True

    # ------------------------------------------------------------------- H2D
    def _kick_h2d(self) -> None:
        self.wake_h2d = False
        if not self.h2d_pending:
            return
        state = self._pick(Link.H2D, [s.view for s in self.h2d_pending.values()])
        if state is None:
            self.wake_h2d = True
            return
        nbytes, from_ssd = state.h2d_chunks.popleft()
        state.view.not_on_gpu_bytes -= nbytes
        if not state.h2d_chunks:
            del self.h2d_pending[state.req.rid]
        hw = self.hw
        duration = hw.h2d_op_latency_s + nbytes / hw.h2d_bytes_per_s
        self.counters["h2d_bytes"] += nbytes
        self.counters["h2d_busy_s"] += duration
        self.h2d_busy = True
        self._push(self.now + duration, _H2D_DONE, (state, nbytes, from_ssd))

    def _h2d_done(self, data) -> None:
        self.h2d_busy = False
        self.wake_h2d = True
        state, nbytes, from_ssd = data
        if from_ssd:
            self.staging_used -= nbytes
            self.wake_ssd = True
        state.chunks_left -= 1
        if state.chunks_left == 0:
            self._make_ready(state)

    # ------------------------------------------------------------------- GPU
    def _kick_gpu(self) -> None:
        if self.gpu_busy:
            return
        hw = self.hw
        while self.ready_queue and len(self.prefilling) + self.n_decode < hw.max_running:
            self.prefilling.append(self.ready_queue.popleft())
        budget = hw.max_batched_tokens - self.n_decode
        batch = []
        prefill_tokens = 0
        for state in self.prefilling:
            if budget <= 0:
                break
            take = min(state.prefill_left, budget)
            batch.append((state, take))
            budget -= take
            prefill_tokens += take
        if not batch and self.n_decode == 0:
            return
        duration = (hw.step_base_s + prefill_tokens / hw.prefill_tokens_per_s
                    + self.decode_ctx * hw.decode_ctx_s_per_token)
        self._batch, self._batch_decode, self._batch_time = batch, self.n_decode, duration
        self.gpu_busy = True
        c = self.counters
        c["gpu_busy_s"] += duration
        c["prefill_tokens"] += prefill_tokens
        c["decode_tokens"] += self.n_decode
        c["kv_token_seconds"] += self.kv_used * duration
        self._push(self.now + duration, _GPU_DONE)

    def _gpu_done(self) -> None:
        self.gpu_busy = False
        self.iteration += 1
        k = self.iteration
        self.cum_iter_time += self._batch_time
        participants = self._batch_decode
        if participants:
            self.tpot_samples.append((self.now, self._batch_time, participants))
            self.decode_ctx += participants
            self.kv_used += participants
        heap = self.decode_heap
        while heap and heap[0][0] <= k:
            _, _, state = heapq.heappop(heap)
            self._finish(state)
            self.n_decode -= 1
            self.decode_ctx -= state.req.input_tokens + state.out
            state.rec.tpot_mean = (self.cum_iter_time - state.decode_start_cum) / state.decode_left
        for state, take in self._batch:
            state.prefill_left -= take
            if state.prefill_left:
                continue
            first = self.prefilling.popleft()
            assert first is state, "prefill completes in admission order"
            state.rec.first_token = self.now
            self.kv_used += 1
            if state.req.ssd_write_blocks:
                written = state.req.ssd_write_blocks * self.hw.block_bytes
                self.write_inflow -= written
                self.write_backlog += written
                self.wake_ssd = True
            c = self.counters
            c["write_backlog_peak_bytes"] = max(c["write_backlog_peak_bytes"], self.write_backlog)
            if state.out == 1:
                self._finish(state)
                continue
            state.decode_left = state.out - 1
            state.decode_start_cum = self.cum_iter_time
            self.n_decode += 1
            self.decode_ctx += state.req.input_tokens + 1
            heapq.heappush(heap, (k + state.decode_left, state.req.rid, state))
        self._batch = []

    def _finish(self, state: _Req) -> None:
        state.rec.finish = self.now
        self.kv_used -= state.req.input_tokens + state.out


def simulate(requests: Sequence[SimRequest], scheduler: RecoveryScheduler,
             hw: HardwareProfile = HardwareProfile(), slo: SloSpec = SloSpec(),
             estimates: Estimates | None = None) -> SimResult:
    return Simulator(requests, scheduler, hw, slo, estimates).run()
