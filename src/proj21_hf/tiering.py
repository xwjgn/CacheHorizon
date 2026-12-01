"""Mode B tiering by heat: hot on the GPU, warm on the CPU, cold on the SSD.

``HotnessTiering`` plugs into ``TieredCache(tiering=...)``; the model code is
not touched (the cache is what ``generate(cache=...)`` receives).

What it observes. Every ``update`` of a layer is one real access: attention
read all of the layer's blocks, and the new tokens were written into the last
ones. The hook records both as ranged accesses of the layer's stream
(``proj21_core.hotness``), one call each whatever the context length, and
counts forwards as steps (an update of a layer at or below the previous one
starts a new forward). Copies are reported to the telemetry as ``TRANSFER``
events with their four instants.

What it decides, by tier:

* GPU (hot): B3's resident layers keep their KV on the GPU only; the set is
  fixed when the cache is built (``residency.choose``). ``rank_layers`` gives
  a heat- and stall-ranked order of layers for that choice.
* CPU (warm) / SSD (cold): with an SSD tier in the allocator, every
  ``(layer, block)`` of a streaming layer is a ``placement.Unit``; its
  ``rate`` comes from the monitor, its size from the CPU reservation (so from
  the model's layers, KV heads, head size, dtype and block size). The policy
  keeps the densest units in the CPU budget and the rest on the SSD; the open
  tail block (written every step) stays in the CPU.

When it re-plans: at the start of a forward, if the CPU tier cannot take
that forward's new blocks plus the staging room for cold blocks, or every
``interval`` forwards. The CPU budget is the pool (or ``cpu_limit``) minus the
forward's growth (known from the first layer's new tokens: a prefill chunk or
one decode token), ``slack_rows`` block rows kept free so spills come in
batches, and room to stage the cold blocks of two layers (the one being
computed and the prefetched one), refined until the plan's own largest cold
layer fits. Decisions and their reasons go to the telemetry as ``DECISION``
events (``migration.MigrationDriver``).

Dense attention reads every block once per forward, so full blocks all reach
``rate == 1``: what to spill is then decided by the tie-break, oldest blocks
first, round-robin over layers so each layer's SSD reads stay small; blocks
still being filled are hotter (read and written) and stay. Models or
adapters with real differences (sliding-window layers, per-layer weights from
measured stalls via ``layer_weights``) change the ranking through ``rate``
and ``weight``.

Holds no reference to the cache or its engine (they are passed per call), so
it adds no reference cycle.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from proj21_core.allocator import Allocator
from proj21_core.hotness import HotnessMonitor
from proj21_core.identity import BlockHandle
from proj21_core.migration import Applied, MigrationDriver
from proj21_core.placement import LayerRank, Plan, TierBudget, TieringPolicy, Unit, rank_layers
from proj21_core.telemetry import Event, Kind, Telemetry
from proj21_core.tiers import Tier

if TYPE_CHECKING:
    import torch

    from .cache import TieredCache, TieredLayer
    from .transfer import TransferEngine, TransferRecord

__all__ = ["TieringConfig", "HotnessTiering"]

CPU_ONLY = frozenset({Tier.CPU})
CPU_OR_SSD = frozenset({Tier.CPU, Tier.SSD})


@dataclass(frozen=True)
class TieringConfig:
    """Knobs of ``HotnessTiering``; the bandwidth figures are assumptions
    until measured (P0) and only rank tiers (CPU cheaper than SSD)."""

    half_life: float = 16.0                 # forwards
    interval: int | None = 64               # re-plan at least this often (None: only under pressure)
    slack_rows: int = 8                     # block rows kept free after a spill
    hysteresis: float = 0.1
    max_move_bytes: int | None = None
    cpu_seconds_per_byte: float = 1 / 25e9                # H2D
    ssd_seconds_per_byte: float = 1 / 3e9 + 1 / 25e9      # SSD read, then H2D
    layer_weights: Mapping[int, float] | None = None
    cpu_limit: int | None = None            # CPU bytes for master copies (default: the whole pool)

    def __post_init__(self) -> None:
        if self.interval is not None and self.interval <= 0:
            raise ValueError("interval must be positive or None")
        if self.slack_rows < 0:
            raise ValueError("slack_rows must be non-negative")
        if self.cpu_limit is not None and self.cpu_limit < 0:
            raise ValueError("cpu_limit must be non-negative")


class HotnessTiering:
    """Heat monitoring and CPU/SSD placement for one ``TieredCache``."""

    def __init__(self, config: TieringConfig | None = None, *, telemetry: Telemetry | None = None) -> None:
        self.config = config or TieringConfig()
        self.telemetry = telemetry if telemetry is not None and telemetry.enabled else None
        self.monitor = HotnessMonitor(self.config.half_life, telemetry=self.telemetry)
        self.policy = TieringPolicy(hysteresis=self.config.hysteresis,
                                    max_move_bytes=self.config.max_move_bytes)
        self.cold: set[tuple[int, int]] = set()           # (layer, block) whose home is the SSD
        self._cold_per_layer: Counter[int] = Counter()
        self.last_plan: Plan | None = None
        self.last_applied: Applied | None = None
        self.counts: Counter[str] = Counter()             # plans, moves started / skipped, bytes
        self._bound = False
        self._ssd = False
        self._block_tokens = 0
        self._last_layer: int | None = None
        self._last_plan_step = 0
        self._unit_bytes: dict[int, int] = {}
        self._moving: dict[BlockHandle, tuple[int, int]] = {}

    # ------------------------------------------------------------- binding

    def bind(self, engine: TransferEngine, block_tokens: int) -> None:
        """Called once by ``TieredCache``."""
        if self._bound:
            raise ValueError("a HotnessTiering serves one cache")
        self._bound = True
        self._ssd = engine.ssd
        self._block_tokens = block_tokens
        if self.telemetry is not None:
            engine.on_record = self._on_record

    def forget(self, layer: int | None = None) -> None:
        """The cache dropped a layer's blocks (or all of them)."""
        if layer is None:
            self.cold.clear()
            self._cold_per_layer.clear()
            self._moving.clear()
            self._last_layer = None
            for stream_layer, head in self.monitor.streams():
                self.monitor.forget(stream_layer, head)
            return
        self.cold = {key for key in self.cold if key[0] != layer}
        self._cold_per_layer.pop(layer, None)
        self._moving = {h: key for h, key in self._moving.items() if key[0] != layer}
        self.monitor.forget(layer)

    # -------------------------------------------------------------- the hook

    def update(self, layer: TieredLayer, keys: torch.Tensor,
               values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``TieredLayer.update`` with monitoring and placement around it."""
        cache = layer.cache
        index = layer.layer_index
        clock = cache.allocator.clock
        if self._last_layer is not None and index <= self._last_layer:
            self.monitor.advance(time=clock())
        if self._last_layer is None or index <= self._last_layer:
            self._forward(cache, int(keys.shape[-2]))
        self._last_layer = index
        start = layer.length
        out = layer.update_layer(keys, values)
        blocks = len(layer.blocks)
        per_token = layer.bytes_per_token
        now = clock()
        self.monitor.access_range(index, 0, blocks, op=Kind.READ, tokens=layer.length,
                                  nbytes=layer.length * per_token, time=now)
        self.monitor.access_range(index, start // self._block_tokens, blocks, op=Kind.WRITE,
                                  tokens=layer.length - start, nbytes=(layer.length - start) * per_token,
                                  time=now)
        if self._ssd and not layer.resident:
            cache.engine.release_staged(index)
        return out

    # ------------------------------------------------------------ placement

    def rebalance(self, cache: TieredCache, new_tokens: int = 0) -> Plan | None:
        """Plan CPU/SSD homes for every streaming block and start the moves.
        ``new_tokens`` is the size of the forward about to run."""
        if not self._ssd:
            return None
        engine = cache.engine
        alloc = cache.allocator
        streaming = [layer for layer in cache.tiered_layers if not layer.resident and layer.blocks]
        if not streaming:
            return None
        busy = engine.in_flight()
        weights = self.config.layer_weights or {}
        units: list[Unit] = []
        handles: dict[Hashable, BlockHandle] = {}
        layer_bytes: dict[int, int] = {}
        growth = 0
        for layer in streaming:
            index = layer.layer_index
            nbytes = self._bytes_of(alloc, layer)
            heats = self.monitor.stream_heats(index)
            count = len(layer.blocks)
            open_tail = layer.length % self._block_tokens != 0
            weight = float(weights.get(index, 1.0))
            for position, handle in enumerate(layer.blocks):
                key = (index, position)
                home = Tier.SSD if key in self.cold else Tier.CPU
                if open_tail and position == count - 1:
                    allowed = CPU_ONLY
                elif handle in busy:
                    allowed = frozenset({home})
                else:
                    allowed = CPU_OR_SSD
                rate = heats[position].rate if position < len(heats) else 0.0
                units.append(Unit(key, nbytes, home, rate, weight, allowed, (-position, index)))
                handles[key] = handle
            layer_bytes[index] = count * nbytes
            after = -(-(layer.length + new_tokens) // self._block_tokens)
            growth += max(0, after - count) * nbytes
        cpu_cap = self._cpu_capacity(alloc)
        slack = self.config.slack_rows * sum(self._unit_bytes[layer.layer_index] for layer in streaming)
        ssd_cap = self._ssd_capacity(alloc, streaming)
        headroom = 0
        plan = None
        for _ in range(4):
            plan = self._plan(units, cpu_cap - growth - slack - headroom, ssd_cap)
            need = 2 * max(_cold_bytes(plan, units).values(), default=0)
            if need <= headroom:
                break
            headroom = need
        else:
            headroom = 2 * max(layer_bytes.values())
            plan = self._plan(units, cpu_cap - growth - slack - headroom, ssd_cap)
        assert plan is not None
        driver = MigrationDriver(alloc, telemetry=self.telemetry, step=lambda: self.monitor.step)
        applied = driver.apply(plan, handles,
                               submit=lambda handle, move: engine.migrate(_key(move.key)[0], handle, move.src,
                                                                          move.dst))
        for move, tid in applied.started:
            key = _key(move.key)
            self._mark(key, move.dst == Tier.SSD)
            if tid:
                self._moving[handles[key]] = key
        self.counts["plans"] += 1
        self.counts["moves_started"] += len(applied.started)
        self.counts["moves_skipped"] += len(applied.skipped)
        self.counts["bytes_demoted"] += sum(m.nbytes for m, _ in applied.started if m.dst == Tier.SSD)
        self.counts["bytes_promoted"] += sum(m.nbytes for m, _ in applied.started if m.dst == Tier.CPU)
        self.last_plan = plan
        self.last_applied = applied
        self._last_plan_step = self.monitor.step
        return plan

    # ------------------------------------------------------------ reporting

    def layer_report(self, cache: TieredCache) -> list[dict[str, Any]]:
        """Per layer: heat (monitor), transfers and waits (``LayerStats``) and
        cold blocks: one row per layer for a report."""
        profile = self.monitor.layer_profile()
        cold = self._cold_per_layer
        rows = []
        for layer in cache.tiered_layers:
            prof = profile.get(layer.layer_index)
            stats = layer.stats
            rows.append({
                "layer": layer.layer_index,
                "resident": layer.resident,
                "blocks": len(layer.blocks),
                "cold_blocks": cold.get(layer.layer_index, 0),
                "reads": prof.reads if prof else 0,
                "writes": prof.writes if prof else 0,
                "mean_rate": prof.mean_rate if prof else 0.0,
                "min_rate": prof.min_rate if prof else 0.0,
                "max_rate": prof.max_rate if prof else 0.0,
                "updates": stats.demands,
                "wait_seconds": stats.wait_seconds,
                "load_bytes": stats.load_bytes,
                "writeback_bytes": stats.writeback_bytes,
                "stage_bytes": stats.stage_bytes,
                "stage_wait_seconds": stats.stage_wait_seconds,
                "spill_bytes": stats.spill_bytes,
                "promotion_bytes": stats.promotion_bytes,
            })
        return rows

    def rank_layers(self, cache: TieredCache, *, link_bytes_per_s: float = 25e9) -> list[LayerRank]:
        """Streaming layers ordered by the seconds per step they cost
        (``placement.rank_layers``): candidates for B3 residency."""
        layers = [layer for layer in cache.tiered_layers if not layer.resident and layer.is_initialized]
        return rank_layers(self.monitor.layer_profile(),
                           {layer.layer_index: layer.length * layer.bytes_per_token for layer in layers},
                           waits={layer.layer_index: layer.stats.wait_seconds + layer.stats.stage_wait_seconds
                                  for layer in layers},
                           updates={layer.layer_index: layer.stats.demands for layer in layers},
                           link_bytes_per_s=link_bytes_per_s)

    # ------------------------------------------------------------- internals

    def _forward(self, cache: TieredCache, new_tokens: int) -> None:
        engine = cache.engine
        for handle, kind, ok in engine.moved:
            key = self._moving.pop(handle, None)
            if key is not None and not ok:  # the move failed: the block stayed home
                self._mark(key, kind != "spill")
        engine.moved.clear()
        if not self._ssd:
            return
        interval = self.config.interval
        due = interval is not None and self.monitor.step - self._last_plan_step >= interval
        if due or self._pressure(cache, new_tokens):
            self.rebalance(cache, new_tokens)

    def _pressure(self, cache: TieredCache, new_tokens: int) -> bool:
        """Whether the CPU tier lacks room for this forward's new blocks plus
        staging the cold blocks of two layers."""
        alloc = cache.allocator
        growth = 0
        for layer in cache.tiered_layers:
            if layer.resident or not layer.is_initialized:
                continue
            after = -(-(layer.length + new_tokens) // self._block_tokens)
            growth += max(0, after - len(layer.blocks)) * self._bytes_of(alloc, layer)
        staging = 2 * max((count * self._unit_bytes.get(layer, 0)
                           for layer, count in self._cold_per_layer.items()), default=0)
        usage = alloc.backend(Tier.CPU).usage()
        free = self._cpu_capacity(alloc) - usage.allocated_bytes
        return free < growth + staging

    def _mark(self, key: tuple[int, int], cold: bool) -> None:
        if cold and key not in self.cold:
            self.cold.add(key)
            self._cold_per_layer[key[0]] += 1
        elif not cold and key in self.cold:
            self.cold.discard(key)
            self._cold_per_layer[key[0]] -= 1

    def _cpu_capacity(self, alloc: Allocator) -> int:
        capacity = alloc.backend(Tier.CPU).usage().capacity_bytes
        limit = self.config.cpu_limit
        return capacity if limit is None else min(capacity, limit)

    def _ssd_capacity(self, alloc: Allocator, streaming: list[TieredLayer]) -> int:
        """SSD capacity in CPU-reservation bytes: the units are sized by their
        CPU reservation, while an SSD extent is rounded to the SSD alignment."""
        capacity = alloc.backend(Tier.SSD).usage().capacity_bytes
        for layer in streaming:
            for handle in layer.blocks:
                for replica in alloc.info(handle).replicas:
                    if replica.tier == Tier.SSD and replica.allocated_bytes:
                        return capacity * self._unit_bytes[layer.layer_index] // replica.allocated_bytes
        return capacity

    def _plan(self, units: list[Unit], cpu_bytes: int, ssd_bytes: int) -> Plan:
        return self.policy.plan(units, [TierBudget(Tier.CPU, max(0, cpu_bytes), self.config.cpu_seconds_per_byte),
                                        TierBudget(Tier.SSD, ssd_bytes, self.config.ssd_seconds_per_byte)])

    def _bytes_of(self, alloc: Allocator, layer: TieredLayer) -> int:
        """CPU bytes of one block of ``layer`` (its reservation, size class
        included); the same for every block of a layer."""
        index = layer.layer_index
        cached = self._unit_bytes.get(index)
        if cached is not None:
            return cached
        nbytes = None
        for handle in layer.blocks:
            for replica in alloc.info(handle).replicas:
                if replica.tier == Tier.CPU:
                    nbytes = replica.allocated_bytes
                    break
            if nbytes is not None:
                break
        if nbytes is None:
            return self._block_tokens * layer.bytes_per_token if layer.is_initialized else 0
        self._unit_bytes[index] = nbytes
        return nbytes

    def _on_record(self, record: TransferRecord) -> None:
        assert self.telemetry is not None
        cause = "prefetch" if record.kind == "load" and record.prefetched else record.kind
        src, dst = _ENDS[record.kind]
        self.telemetry.emit(Event(Kind.TRANSFER, self.monitor.step, layer=record.layer, nbytes=record.nbytes,
                                  src=src, dst=dst, cause=cause, demand=record.demand, submit=record.submit,
                                  done=record.done, ready=record.ready,
                                  detail={"tid": record.tid, "state": record.state}))


_ENDS = {"load": ("CPU", "GPU"), "writeback": ("GPU", "CPU"), "stage": ("SSD", "CPU"),
         "spill": ("CPU", "SSD"), "promote": ("SSD", "CPU")}


def _cold_bytes(plan: Plan, units: list[Unit]) -> dict[int, int]:
    """Bytes the plan places on the SSD, per layer."""
    out: Counter[int] = Counter()
    for unit in units:
        if plan.assignment.get(unit.key) == Tier.SSD:
            out[_key(unit.key)[0]] += unit.nbytes
    return out


def _key(key: Hashable) -> tuple[int, int]:
    """A unit key of this module: ``(layer, block)``."""
    return cast("tuple[int, int]", key)
