"""Copies between mode B's CPU master copy and its GPU layer slots.

``TransferEngine`` is where ``TieredCache`` submits, waits for and accounts
its copies (ARCHITECTURE section 4.4, ``transfer.py``). Layer code says what
a layer needs; the engine decides when copies run and records them.

* B0: ``load`` copies every block of the layer CPU -> slot and waits;
  ``write_back`` drops the CPU copy and moves the whole layer back.
* B1: the same load; the write-back copies only what the CPU copy lacks (an
  incremental write-back for a lagging block, a move for a new one) and
  unchanged blocks simply leave the slot.
* B2: B1's write-back rules on two GPU slots. ``acquire`` gives the layer a
  slot and waits only for that layer's loads; write-backs are not waited for;
  ``prefetch`` loads the next layer into the other slot while this one is
  computed. B3 adds resident layers, which never reach the engine except to
  count their updates and to prefetch the next streaming layer. Waits happen only when data is about to be used or space is
  short. The slot backend orders the device side (layer_slots.py): a D2H
  waits for the compute stream, an H2D waits until the compute work that
  read the reused bytes is done.

Slot ownership (B2). Each slot belongs to at most one layer, the one whose
blocks were loaded or prefetched into it. Claiming a slot for another layer
first drops the previous owner's loaded copies (a prefetch never used counts
as wasted). Blocks still being written back may stay in a slot until their
copy finishes; the engine waits for them only when it needs the space.

Times (ARCHITECTURE section 5). For each transfer the allocator records
``submit``, ``done`` (when the device finished: the slot backend's CUDA event,
read after the fact) and ``ready`` (published); the engine adds ``demand``,
the moment the layer's ``update`` needed the data. A prefetched load can be
ready before its demand; its wait is then zero. ``LayerStats.wait_seconds``
sums ``ready - demand`` per update, the time until the host could hand the
data to attention (including polling and publishing); ``device_wait_seconds``
sums ``done - demand``, the part spent waiting for the device itself. With
``record=True`` every transfer becomes a ``TransferRecord``; ``LayerStats``
always sums them.

Host cost (the review of 2026-12-01: copies are submitted per block). The
cache adds to ``LayerStats`` the host time spent in each update
(``host_seconds``) and the part of it blocked in ``wait`` on the device
(``blocked_seconds``, summed by the engine in ``blocked``); the rest is
submission and metadata work. ``stall_seconds`` is filled by the cache's
profiling (cache.py).

SSD tier (optional, ``tiering.py``). When the allocator also has an SSD
backend, a full block may live only on the SSD (cold). Before such a block is
loaded the engine stages it SSD -> CPU (``stage``), loads it from the staged
copy and drops the staged copy after the layer's update (``release_staged``),
so the SSD copy stays the only one. A B2/B3 prefetch only submits the stages
of the next layer and prefetches its warm blocks; that layer's ``acquire``
waits for the stages (``LayerStats.stage_wait_seconds``) and then loads the
cold blocks, so the SSD reads overlap the current layer's compute instead of
delaying it. P1's SSD backend runs its I/O when polled, so on the host the
reads happen in whichever ``poll`` comes next. ``migrate`` moves a block's home between CPU and
SSD (``spill``: CPU -> SSD, ``promote``: SSD -> CPU); both are submitted
without waiting, and a write-back or a stage that finds the CPU tier full
first waits for the spills in flight. Without an SSD backend none of this
runs (one attribute check per load), and with one a layer that has no cold
block costs one replica lookup per block, without a poll.

Failure. A ``TieredCacheError`` is raised only after every submitted copy has
ended, so nothing is left in flight; the cache is then unusable except for
``release``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Callable, Iterable

from proj21_core.allocator import Allocator, AllocatorError
from proj21_core.identity import BlockHandle, Namespace
from proj21_core.lifecycle import Transfer, TransferState
from proj21_core.metadata import ReplicaState
from proj21_core.tiers import Tier

from .layer_slots import LayerSlotBackend

LIVE = frozenset({ReplicaState.RESERVED, ReplicaState.INFLIGHT, ReplicaState.COMPLETED, ReplicaState.READY})


class TieredCacheError(RuntimeError):
    """A transfer of the tiered cache failed or a tier ran out of space."""


@dataclass
class LayerStats:
    """What a layer's finished transfers moved and how long updates waited."""

    loads: int = 0                  # loads used by an update (prefetched or not)
    load_bytes: int = 0
    prefetches: int = 0             # of those, submitted before the update asked
    prefetch_bytes: int = 0
    wasted_prefetches: int = 0      # prefetched, then dropped unused
    wasted_prefetch_bytes: int = 0
    writebacks: int = 0
    writeback_bytes: int = 0
    demands: int = 0                # updates
    wait_seconds: float = 0.0       # sum over updates of max(0, last ready - demand)
    device_wait_seconds: float = 0.0  # sum over updates of max(0, last done - demand)
    host_seconds: float = 0.0       # host time inside the layer's updates (perf_counter)
    blocked_seconds: float = 0.0    # of which blocked waiting for the device to finish copies
    stall_seconds: float = 0.0      # compute stream idle inside updates (TieredCache profile=True, CUDA)
    stages: int = 0                 # SSD -> CPU copies of cold blocks before their load
    stage_bytes: int = 0
    stage_wait_seconds: float = 0.0  # host seconds blocked waiting for stages (acquire, load)
    spills: int = 0                 # CPU -> SSD moves (block becomes cold)
    spill_bytes: int = 0
    promotions: int = 0             # SSD -> CPU moves (block becomes warm again)
    promotion_bytes: int = 0

    def add(self, other: LayerStats) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass(frozen=True)
class TransferRecord:
    """One transfer with the four instants of ARCHITECTURE section 5.

    ``demand`` is when an update needed a load (``None``: a prefetch dropped
    unused) or when an update asked for a write-back. ``done`` and ``ready``
    are ``None`` if the transfer did not get that far."""

    layer: int
    kind: str  # "load", "writeback", "stage", "spill" or "promote"
    tid: int
    nbytes: int
    prefetched: bool
    demand: float | None
    submit: float | None
    done: float | None
    ready: float | None
    state: str


@dataclass
class _Pending:
    layer: int
    kind: str
    handle: BlockHandle
    slot: int
    prefetched: bool = False
    extend: bool = False            # a write-back that leaves its GPU source behind
    demand: float | None = None


@dataclass
class _Slots:
    """B2 slot ownership."""

    owner: list[int | None]
    of_layer: dict[int, int] = field(default_factory=dict)
    last: int | None = None


class TransferEngine:
    """Submits and tracks the copies of one ``TieredCache`` (module docstring)."""

    def __init__(self, allocator: Allocator, slots: LayerSlotBackend, stats: list[LayerStats],
                 blocks_of: Callable[[int], list[BlockHandle]], *, record: bool = False) -> None:
        self.allocator = allocator
        self.slots = slots
        self.stats = stats
        self.records: list[TransferRecord] | None = [] if record else None
        self._blocks_of = blocks_of
        self._pending: dict[int, _Pending] = {}            # in flight
        self._loads: dict[int, dict[int, _Pending]] = {}   # layer -> loads not used yet
        self._ended: dict[int, Transfer] = {}              # ended loads not used yet
        self._writebacks: dict[int, set[int]] = {}         # layer -> write-backs in flight
        self._failed: dict[int, Transfer] = {}
        self._slots = _Slots([None] * slots.slot_count)
        self.blocked = 0.0  # host seconds spent blocked on the device in wait()
        try:
            allocator.backend(Tier.SSD)
        except AllocatorError:
            self.ssd = False
        else:
            self.ssd = True
        self._staged: dict[int, list[BlockHandle]] = {}     # layer -> blocks staged from SSD
        self.moved: list[tuple[BlockHandle, str, bool]] = []  # ended spills/promotions, for tiering
        self.on_record: Callable[[TransferRecord], None] | None = None  # telemetry sink
        self.on_used_load: Callable[[int, BlockHandle, float], None] | None = None

    def now(self) -> float:
        return self.allocator.clock()

    # ------------------------------------------------------------ waiting

    def poll(self) -> None:
        """Apply finished copies without waiting."""
        for transfer in self.allocator.poll_completions():
            self._ended_transfer(transfer)

    def wait(self, tids: Iterable[int], *, strict: bool = True) -> None:
        """Block until the given transfers have ended. With ``strict`` each must
        have published; otherwise ``TieredCacheError``, raised after all ended."""
        tids = list(tids)
        spins = 0
        while True:
            self.poll()
            left = [tid for tid in tids if tid in self._pending]
            if not left:
                break
            placement = self.allocator.placement(left[0])
            backend = self.allocator.backend(placement.tier) if placement is not None else None
            # Device slots and background file workers can wait on a specific
            # backend operation. Their completion is published on the next poll.
            wait_for_io = getattr(backend, "wait", None)
            if placement is not None and wait_for_io is not None:
                begin = time.perf_counter()
                wait_for_io(placement.op_id)
                self.blocked += time.perf_counter() - begin
            else:  # host-side copies finish when polled
                spins += 1
                if spins > 1000:
                    raise TieredCacheError(f"transfers {sorted(left)} did not complete")
        if strict:
            failed = [self._failed.pop(tid) for tid in tids if tid in self._failed]
            if failed:
                self.quiesce()
                raise TieredCacheError("; ".join(f"transfer {t.tid} ended {t.state.name}: {t.reason}"
                                                 for t in failed))

    def quiesce(self) -> None:
        """Wait for every copy in flight, ignoring failures."""
        self.wait(list(self._pending), strict=False)

    def settle(self, layer: int) -> None:
        """Wait for the layer's write-backs: its CPU copy is then current."""
        self.wait(list(self._writebacks.get(layer, ())))

    def flush(self) -> None:
        """Wait for everything and empty the slots (unused prefetches are
        dropped and counted as wasted): the CPU master copy is complete."""
        self.wait(list(self._pending))
        for layer in list(self._slots.of_layer):
            self._drop(layer)
        self._slots.last = None
        for layer in list(self._staged):
            self.release_staged(layer)

    def forget(self, layer: int) -> None:
        """Before one layer drops its blocks: nothing in flight, no slot."""
        self.quiesce()
        self._drop(layer)
        self.release_staged(layer)

    def reset(self) -> None:
        """Before the cache drops its blocks: nothing in flight, no ownership."""
        self.quiesce()
        for layer in list(self._loads):
            self._discard_loads(layer)
        self._ended.clear()
        self._failed.clear()
        self._slots = _Slots([None] * self.slots.slot_count)
        self._staged.clear()
        self.moved.clear()

    # -------------------------------------------------------- B0 / B1 steps

    def load(self, layer: int, blocks: list[BlockHandle], demand: float) -> None:
        """Copy every block of the layer into slot 0 and wait (B0/B1)."""
        if self.ssd:
            self.stage(layer, blocks)
        for handle in blocks:
            if self._submit_load(layer, handle, prefetched=False) is None:
                self.quiesce()
                raise TieredCacheError(f"layer {layer} does not fit in the GPU slot")
        self._use_loads(layer, demand)

    # --------------------------------------------------------------- B2/B3 steps

    def resident_demand(self, layer: int) -> None:
        """A B3 resident layer's update: nothing to load or wait for."""
        self.stats[layer].demands += 1

    @property
    def last_slot(self) -> int:
        """The slot of the latest streaming update (the last slot if none):
        a prefetch from a resident layer goes into another one."""
        return self._slots.last if self._slots.last is not None else self.slots.slot_count - 1

    def acquire(self, layer: int, blocks: list[BlockHandle], demand: float) -> int:
        """Give the layer a slot, load what is missing, wait for all of its
        loads (prefetched or not) and return the slot (B2)."""
        slot = self._slots.of_layer.get(layer)
        if slot is None:
            others = [s for s in range(self.slots.slot_count) if s != self._slots.last] or [0]
            free = [s for s in others if self._slots.owner[s] is None]
            slot = (free or others)[0]
            self._claim(slot, layer)
        self.settle(layer)
        if self.ssd:
            self.stage(layer, [h for h in blocks if not self._has_gpu(h)])
        with self.slots.using(slot):
            for handle in blocks:
                if not self._has_gpu(handle) and not self._load_with_room(layer, handle, slot, False):
                    self.quiesce()
                    raise TieredCacheError(f"layer {layer} does not fit in a GPU slot")
        self._use_loads(layer, demand)
        self._slots.last = slot
        return slot

    def prefetch(self, layer: int, blocks: list[BlockHandle], current: int) -> None:
        """Start loading ``layer`` into a slot other than ``current`` (B2).
        Loads only while there is room; the rest is loaded on demand."""
        if not blocks or self.slots.slot_count < 2:
            return
        target = next(s for s in range(self.slots.slot_count) if s != current)
        self._claim(target, layer)
        self.settle(layer)  # its write-backs date from the previous step: normally done
        if self.ssd:
            self.stage(layer, [h for h in blocks if not self._has_gpu(h)], required=False, wait=False)
        with self.slots.using(target):
            for handle in blocks:
                if self._has_gpu(handle):
                    continue
                if self.ssd and not self.allocator.current(handle, Tier.CPU):
                    continue  # being staged: acquire waits for it, then loads it
                if not self._load_with_room(layer, handle, target, True):
                    return

    # ---------------------------------------------------------- both levels

    def allocate(self, layer: int, namespace: Namespace, *, slot: int, capacity_tokens: int,
                 bytes_per_token: int, token_start: int, parent: BlockHandle | None) -> BlockHandle:
        """A new block for appended tokens, in ``slot`` of the GPU tier."""
        def attempt() -> BlockHandle | None:
            with self.slots.using(slot):
                return self.allocator.allocate(namespace, tier=Tier.GPU, capacity_tokens=capacity_tokens,
                                               bytes_per_token=bytes_per_token, token_start=token_start,
                                               parent=parent)
        handle = attempt()
        if handle is None and self._make_room(slot):
            handle = attempt()
        if handle is None:
            self.quiesce()
            raise TieredCacheError(f"layer {layer} does not fit in GPU slot {slot}")
        return handle

    def write_back(self, layer: int, blocks: list[BlockHandle], level: str, *, slot: int,
                   wait: bool) -> None:
        """Bring the CPU copy up to date with the slot; B0 rewrites the layer.
        Blocks whose GPU copy is no longer needed leave the slot (at once, or
        when their write-back finished). ``wait`` blocks until it is done."""
        alloc = self.allocator
        demand = self.now()
        tids: list[int] = []
        for handle in blocks:
            cpu = [r for r in alloc.replicas(handle, Tier.CPU) if r.state in LIVE]
            extend = False
            if level == "B0":
                if cpu:
                    alloc.evict(handle, Tier.CPU)
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.GPU, move=True)
            elif any(r.tier != Tier.GPU for r in alloc.current(handle)):
                alloc.evict(handle, Tier.GPU)  # unchanged (CPU or SSD copy current): nothing to write
                continue
            elif cpu:
                tid = alloc.submit_writeback(handle, to=Tier.CPU, source=Tier.GPU)
                extend = True
            else:
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.GPU, move=True)
            if tid is None and not extend and self._wait_spills():  # spills free CPU space
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.GPU, move=True)
            if tid is None:
                self.quiesce()
                raise TieredCacheError("the CPU master tier is full")
            self._pending[tid] = _Pending(layer, "writeback", handle, slot, extend=extend, demand=demand)
            self._writebacks.setdefault(layer, set()).add(tid)
            tids.append(tid)
        if wait:
            self.wait(tids)

    # ------------------------------------------------------------- SSD tier

    def stage(self, layer: int, blocks: Iterable[BlockHandle], *, required: bool = True,
              wait: bool = True) -> None:
        """Copy the blocks that live only on the SSD back to the CPU tier.
        With ``wait`` block until they (and stages of these blocks already in
        flight) are done, counting the time in ``stage_wait_seconds``; a
        prefetch passes ``wait=False`` and ``required=False``: it only
        submits, and stops quietly when the CPU tier has no room (otherwise
        that raises ``TieredCacheError``, after which only ``release`` is
        possible; the stages submitted so far stay listed for it)."""
        alloc = self.allocator
        blocks = list(blocks)
        wanted = set(blocks)
        moving, staging = [], []
        for pending_tid, p in self._pending.items():
            if p.handle in wanted:
                if p.kind in ("spill", "promote"):
                    moving.append(pending_tid)
                elif p.kind == "stage":
                    staging.append(pending_tid)
        if moving and wait:  # let their home settle first (a spill may drop the CPU copy)
            self.wait(moving, strict=False)
            moving = []
        # a prefetch leaves blocks being moved alone: a spill's source stays
        # readable until the load is done, a promoted block is loaded on demand
        busy = {self._pending[tid].handle for tid in staging + moving if tid in self._pending}
        demand = self.now()
        tids = []
        for handle in blocks:
            if handle in busy or alloc.current(handle, Tier.CPU) or not alloc.current(handle, Tier.SSD):
                continue
            tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.SSD, move=False)
            if tid is None and self._wait_spills():
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.SSD, move=False)
            if tid is None:
                if not required:
                    break
                self.quiesce()
                raise TieredCacheError(f"no CPU room to stage a cold block of layer {layer}")
            self._pending[tid] = _Pending(layer, "stage", handle, -1, demand=demand)
            self._staged.setdefault(layer, []).append(handle)
            tids.append(tid)
        if wait and (tids or staging):
            begin = time.perf_counter()
            self.wait(staging + tids)
            self.stats[layer].stage_wait_seconds += time.perf_counter() - begin

    def release_staged(self, layer: int) -> None:
        """Drop the CPU copies staged for ``layer`` whose SSD copy is still
        current (a block promoted meanwhile keeps its CPU copy). Stages still
        in flight (submitted by a prefetch) are waited for first."""
        alloc = self.allocator
        staged = self._staged.pop(layer, [])
        if staged:
            wanted = set(staged)
            self.wait([tid for tid, p in self._pending.items() if p.kind == "stage" and p.handle in wanted],
                      strict=False)
        for handle in staged:
            if not alloc.table.is_live(handle):
                continue
            if alloc.current(handle, Tier.SSD) and alloc.current(handle, Tier.CPU):
                alloc.evict(handle, Tier.CPU)

    def migrate(self, layer: int, handle: BlockHandle, src: Tier, dst: Tier) -> int | None:
        """Move a block's home between CPU and SSD without waiting. Returns the
        transfer id, ``0`` when no copy was needed (the destination already
        holds a current copy, e.g. a staged one: the source is dropped), or
        ``None`` when the destination has no room."""
        if {src, dst} != {Tier.CPU, Tier.SSD}:
            raise ValueError("the engine moves homes between CPU and SSD only")
        alloc = self.allocator
        if alloc.current(handle, dst):
            alloc.evict(handle, src)
            if dst == Tier.CPU:
                for staged in self._staged.values():
                    if handle in staged:
                        staged.remove(handle)
            return 0
        tid = alloc.submit_migration(handle, to=dst, source=src, move=True)
        if tid is not None:
            kind = "spill" if dst == Tier.SSD else "promote"
            self._pending[tid] = _Pending(layer, kind, handle, -1, demand=self.now())
        return tid

    def in_flight(self) -> set[BlockHandle]:
        """Blocks whose home copy is being written, staged or moved. A load in
        flight only reads the home copy and does not count: moving the home
        meanwhile is safe (the old copy is reclaimed after the load)."""
        return {p.handle for p in self._pending.values() if p.kind != "load"}

    # -------------------------------------------------------------- internals

    def _wait_spills(self) -> bool:
        """Wait for the spills in flight (they free CPU space); ``True`` if any."""
        tids = [tid for tid, p in self._pending.items() if p.kind == "spill"]
        self.wait(tids, strict=False)
        return bool(tids)

    def _has_gpu(self, handle: BlockHandle) -> bool:
        return any(r.state in LIVE for r in self.allocator.replicas(handle, Tier.GPU))

    def _submit_load(self, layer: int, handle: BlockHandle, *, prefetched: bool) -> int | None:
        tid = self.allocator.submit_migration(handle, to=Tier.GPU, source=Tier.CPU, move=False)
        if tid is not None:
            pending = _Pending(layer, "load", handle, self.slots.active, prefetched=prefetched)
            self._pending[tid] = pending
            self._loads.setdefault(layer, {})[tid] = pending
        return tid

    def _load_with_room(self, layer: int, handle: BlockHandle, slot: int, prefetched: bool) -> bool:
        if self._submit_load(layer, handle, prefetched=prefetched) is not None:
            return True
        return self._make_room(slot) and self._submit_load(layer, handle, prefetched=prefetched) is not None

    def _make_room(self, slot: int) -> bool:
        """Wait for write-backs whose GPU copy sits in ``slot``; ``True`` if any."""
        tids = [tid for tid, p in self._pending.items() if p.kind == "writeback" and p.slot == slot]
        self.wait(tids)
        return bool(tids)

    def _use_loads(self, layer: int, demand: float) -> None:
        """Wait for the layer's loads and account them to this demand."""
        loads = self._loads.pop(layer, {})
        self.wait(loads)
        stats = self.stats[layer]
        stats.demands += 1
        ready = done = demand
        for tid, pending in loads.items():
            transfer = self._ended.pop(tid)
            stats.loads += 1
            stats.load_bytes += transfer.nbytes
            if pending.prefetched:
                stats.prefetches += 1
                stats.prefetch_bytes += transfer.nbytes
            ready = max(ready, transfer.ready_at if transfer.ready_at is not None else demand)
            done = max(done, transfer.done_at if transfer.done_at is not None else demand)
            if self.on_used_load is not None and transfer.ready_at is not None:
                self.on_used_load(layer, pending.handle, transfer.ready_at)
            self._record(pending, transfer, demand)
        stats.wait_seconds += ready - demand
        stats.device_wait_seconds += done - demand

    def _claim(self, slot: int, layer: int) -> None:
        owner = self._slots.owner[slot]
        if owner is not None and owner != layer:
            self._drop(owner)
        if self._slots.of_layer.get(layer, slot) != slot:
            self._drop(layer)
        self._slots.owner[slot] = layer
        self._slots.of_layer[layer] = slot

    def _drop(self, layer: int) -> None:
        """Remove the layer's loaded copies from its slot (not those still
        being written back; they leave when their copy is done). Only loads
        nobody used leave such copies: after an update the layer has none."""
        if self._discard_loads(layer):
            busy = {p.handle for p in self._pending.values() if p.kind == "writeback"}
            for handle in self._blocks_of(layer):
                if handle not in busy and self.allocator.current(handle, Tier.GPU):
                    self.allocator.evict(handle, Tier.GPU)
        slot = self._slots.of_layer.pop(layer, None)
        if slot is not None and self._slots.owner[slot] == layer:
            self._slots.owner[slot] = None

    def _discard_loads(self, layer: int) -> bool:
        """Loads nobody used: wait for them and count them as wasted. ``True``
        if there were any."""
        loads = self._loads.pop(layer, {})
        self.wait(loads, strict=False)
        stats = self.stats[layer]
        for tid, pending in loads.items():
            transfer = self._ended.pop(tid)
            self._failed.pop(tid, None)
            if transfer.state is TransferState.PUBLISHED:
                stats.wasted_prefetches += 1
                stats.wasted_prefetch_bytes += transfer.nbytes
            self._record(pending, transfer, None)
        return bool(loads)

    def _ended_transfer(self, transfer: Transfer) -> None:
        pending = self._pending.pop(transfer.tid, None)
        if pending is None:
            return  # not one of ours
        published = transfer.state is TransferState.PUBLISHED
        if not published:
            self._failed[transfer.tid] = transfer
        if pending.kind == "load":
            self._ended[transfer.tid] = transfer  # accounted when used or dropped
            return
        if pending.kind != "writeback":
            self._other_ended(pending, transfer, published)
            return
        self._writebacks[pending.layer].discard(transfer.tid)
        if published:
            stats = self.stats[pending.layer]
            stats.writebacks += 1
            stats.writeback_bytes += transfer.nbytes
            if pending.extend and self.allocator.current(pending.handle, Tier.GPU):
                self.allocator.evict(pending.handle, Tier.GPU)
        self._record(pending, transfer, pending.demand)

    def _other_ended(self, pending: _Pending, transfer: Transfer, published: bool) -> None:
        """A stage, spill or promotion ended."""
        stats = self.stats[pending.layer]
        if published:
            if pending.kind == "stage":
                stats.stages += 1
                stats.stage_bytes += transfer.nbytes
            elif pending.kind == "spill":
                stats.spills += 1
                stats.spill_bytes += transfer.nbytes
            else:
                stats.promotions += 1
                stats.promotion_bytes += transfer.nbytes
        if pending.kind != "stage":
            self._failed.pop(transfer.tid, None)  # not waited for: the tiering re-plans instead
            self.moved.append((pending.handle, pending.kind, published))
        self._record(pending, transfer, pending.demand)

    def _record(self, pending: _Pending, transfer: Transfer, demand: float | None) -> None:
        if self.records is None and self.on_record is None:
            return
        record = TransferRecord(
            pending.layer, pending.kind, transfer.tid, transfer.nbytes, pending.prefetched, demand,
            transfer.submitted_at, transfer.done_at, transfer.ready_at, transfer.state.name)
        if self.records is not None:
            self.records.append(record)
        if self.on_record is not None:
            self.on_record(record)
