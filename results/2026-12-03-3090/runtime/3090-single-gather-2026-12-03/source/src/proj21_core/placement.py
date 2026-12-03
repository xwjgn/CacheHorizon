"""Heat-driven placement: which tier each KV unit should live in (T2 policy).

``TieringPolicy.plan`` takes units (a block, or whatever moves together),
their heat (``hotness.Heat.rate``: decayed accesses per step) and a byte
budget per tier, and returns where each unit should be and the moves that get
there. It decides only; ``migration.MigrationDriver`` (or an adapter's own
transfer engine) carries the moves out through the allocator.

Model. Serving one access of a unit from tier ``k`` costs about
``nbytes * seconds_per_byte[k]`` (the bytes have to come from there), so a
placement costs ``sum(rate * weight * nbytes * seconds_per_byte[tier])``
per step. ``weight`` scales a unit's accesses by what they cost the consumer
beyond bytes (an adapter may pass the measured stall of the unit's layer).
Every unit's benefit from a faster tier is proportional to its bytes, so the
ranking key is the density ``rate * weight``: fill the fastest tier with the
densest units, then the next tier, and leave the rest in the slowest. This is
the fractional-knapsack optimum, exact when units have equal sizes (mode B
blocks) and first-fit otherwise.

Adaptation. Nothing in the policy is tied to a model: unit sizes come from
the KV geometry (layers, KV heads, head size, dtype, block tokens), the number
of units from the sequence length, the budgets from the device sizes. The
density that still fits in a tier (``Plan.thresholds``) therefore moves with
the model and the input rather than being a fixed temperature cut-off.

Stability. A unit already in a tier competes for it with its density raised by
``hysteresis`` (default 10 %), so near-equal units do not swap back and forth;
equal densities keep their current tier first and then follow ``order``
(smaller keeps the faster tier). ``max_move_bytes`` bounds the bytes moved per
plan: demotions go first (coldest first, they make room), then promotions
(hottest first); what does not fit is returned as ``deferred``, and so is a
promotion whose destination would only have room after a deferred demotion.

Units whose ``allowed`` tiers leave only one choice (mode B's open tail block,
which must stay in CPU) are placed before the rest. A unit that fits in none
of its allowed tiers stays where it is and is listed in ``overflow``.

Cyclic access. A decode step reads every cached block of a layer once, so in
mode B all full blocks have the same rate. Ranking by recency (LRU) is the
worst policy for such cyclic access (it evicts exactly what the next step
needs); the frequency-based density gives them equal priority and the
``hysteresis`` keeps a fixed subset in the faster tier, which is optimal for
a cyclic pattern larger than the tier.

``rank_layers`` orders layers for GPU residency (mode B's B3) by the expected
seconds per step each streaming layer costs.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass, field

from .hotness import StreamProfile
from .tiers import Tier

__all__ = ["Unit", "TierBudget", "Move", "Plan", "TieringPolicy", "LayerRank", "rank_layers"]

ALL_TIERS = frozenset(Tier)


@dataclass(frozen=True, slots=True)
class Unit:
    """One placeable unit (module docstring). ``tier`` is where its fastest
    current copy is (``None``: not placed yet)."""

    key: Hashable
    nbytes: int
    tier: Tier | None
    rate: float
    weight: float = 1.0
    allowed: frozenset[Tier] = ALL_TIERS
    order: tuple = ()

    def __post_init__(self) -> None:
        if self.nbytes < 0 or self.rate < 0 or self.weight < 0:
            raise ValueError(f"unit {self.key!r}: negative size, rate or weight")
        if not self.allowed:
            raise ValueError(f"unit {self.key!r} allows no tier")

    @property
    def density(self) -> float:
        return self.rate * self.weight


@dataclass(frozen=True, slots=True)
class TierBudget:
    """Bytes the policy may place in ``tier`` and what serving a byte from
    there costs (seconds per byte, or any consistent unit: only the order and
    ratios matter for the ranking)."""

    tier: Tier
    capacity: int
    seconds_per_byte: float = 0.0

    def __post_init__(self) -> None:
        if self.capacity < 0 or self.seconds_per_byte < 0:
            raise ValueError(f"{self.tier.name}: negative capacity or cost")


@dataclass(frozen=True, slots=True)
class Move:
    """Move ``key`` from ``src`` to ``dst``. ``gain`` is the expected cost
    saved per step (negative for a demotion); ``Plan.explain(key)`` gives
    the reason."""

    key: Hashable
    nbytes: int
    src: Tier
    dst: Tier
    density: float
    gain: float

    @property
    def promotion(self) -> bool:
        return self.dst < self.src


@dataclass(frozen=True)
class Plan:
    """The outcome of ``TieringPolicy.plan``."""

    assignment: dict[Hashable, Tier]
    moves: list[Move]
    deferred: list[Move]
    overflow: list[Hashable]
    thresholds: dict[Tier, float]        # lowest density admitted by the ranking
    used: dict[Tier, int]                # bytes assigned per tier
    capacity: dict[Tier, int]
    cost_before: float                   # expected cost per step, current placement
    cost_after: float                    # the same for ``assignment``
    units: dict[Hashable, Unit] = field(repr=False, default_factory=dict)
    ranks: dict[Hashable, tuple[int, int]] = field(repr=False, default_factory=dict)

    def explain(self, key: Hashable) -> str:
        """Why ``key`` was placed where it was (formatted on demand)."""
        unit = self.units.get(key)
        if unit is None:
            return f"{key!r} was not planned"
        return _reason(unit, self.assignment.get(key), self.ranks.get(key), self.thresholds, self.capacity,
                       key in self.overflow)

    def summary(self) -> dict[str, object]:
        return {
            "units": len(self.assignment),
            "moves": len(self.moves),
            "move_bytes": sum(m.nbytes for m in self.moves),
            "deferred": len(self.deferred),
            "overflow": len(self.overflow),
            "used": {t.name: b for t, b in sorted(self.used.items())},
            "capacity": {t.name: b for t, b in sorted(self.capacity.items())},
            "thresholds": {t.name: round(v, 6) for t, v in sorted(self.thresholds.items())},
            "cost_before": self.cost_before,
            "cost_after": self.cost_after,
        }


class TieringPolicy:
    """Capacity-constrained, heat-ranked placement (module docstring)."""

    def __init__(self, *, hysteresis: float = 0.1, max_move_bytes: int | None = None) -> None:
        if hysteresis < 0:
            raise ValueError("hysteresis must be non-negative")
        if max_move_bytes is not None and max_move_bytes < 0:
            raise ValueError("max_move_bytes must be non-negative")
        self.hysteresis = hysteresis
        self.max_move_bytes = max_move_bytes

    def plan(self, units: Iterable[Unit], budgets: Iterable[TierBudget]) -> Plan:
        units = list(units)
        tiers = sorted({b.tier: b for b in budgets}.values(), key=lambda b: b.tier)
        if not tiers:
            raise ValueError("no tier budget given")
        spb = {b.tier: b.seconds_per_byte for b in tiers}
        capacity = {b.tier: b.capacity for b in tiers}
        used = {b.tier: 0 for b in tiers}
        keys = [u.key for u in units]
        if len(set(keys)) != len(keys):
            raise ValueError("unit keys must be unique")
        assignment: dict[Hashable, Tier] = {}
        rank: dict[Hashable, tuple[int, int]] = {}  # tier rank position, candidates
        thresholds: dict[Tier, float] = {}
        overflow: list[Hashable] = []
        index = {u.key: i for i, u in enumerate(units)}

        # Units with a single possible tier take their space first.
        for unit in units:
            choices = unit.allowed & capacity.keys()
            if len(choices) == 1:
                [tier] = choices
                if used[tier] + unit.nbytes <= capacity[tier]:
                    assignment[unit.key] = tier
                    used[tier] += unit.nbytes

        for budget in tiers:
            tier = budget.tier
            candidates = [u for u in units if u.key not in assignment and tier in u.allowed]
            candidates.sort(key=lambda u: (-self._effective(u, tier), u.tier != tier, u.order, index[u.key]))
            last_choice = all(t <= tier for t in capacity)  # nothing slower to fall back to
            for position, unit in enumerate(candidates):
                slower = any(t > tier and t in unit.allowed for t in capacity)
                if used[tier] + unit.nbytes <= capacity[tier]:
                    assignment[unit.key] = tier
                    used[tier] += unit.nbytes
                    rank[unit.key] = (position + 1, len(candidates))
                    if slower and not last_choice:
                        thresholds[tier] = min(thresholds.get(tier, unit.density), unit.density)
        for unit in units:
            if unit.key not in assignment:
                overflow.append(unit.key)
                if unit.tier is not None:
                    assignment[unit.key] = unit.tier

        moves: list[Move] = []
        for unit in units:
            target = assignment.get(unit.key)
            if target is None or unit.tier is None or target == unit.tier:
                continue
            gain = unit.density * unit.nbytes * (spb.get(unit.tier, 0.0) - spb[target])
            moves.append(Move(unit.key, unit.nbytes, unit.tier, target, unit.density, gain))
        demotions = sorted((m for m in moves if not m.promotion), key=lambda m: (m.density, index[m.key]))
        promotions = sorted((m for m in moves if m.promotion), key=lambda m: (-m.density, index[m.key]))
        ordered, deferred = self._budget(demotions + promotions, units, capacity)

        def cost(where: Mapping[Hashable, Tier | None]) -> float:
            total = 0.0
            for u in units:
                tier = where.get(u.key)
                if tier is not None:
                    total += u.density * u.nbytes * spb.get(tier, 0.0)
            return total

        return Plan(assignment, ordered, deferred, overflow, thresholds, used, capacity,
                    cost({u.key: u.tier for u in units}), cost(assignment), {u.key: u for u in units}, rank)

    def _budget(self, moves: list[Move], units: list[Unit],
                capacity: Mapping[Tier, int]) -> tuple[list[Move], list[Move]]:
        """Keep the moves within ``max_move_bytes``. A move is kept only if its
        destination has room once the moves kept before it are done, so a
        deferred demotion also defers the promotions that needed its space."""
        if self.max_move_bytes is None:
            return moves, []
        occupied = {tier: 0 for tier in capacity}
        for unit in units:
            if unit.tier in occupied:
                occupied[unit.tier] += unit.nbytes
        ordered: list[Move] = []
        deferred: list[Move] = []
        spent = 0
        for move in moves:
            if spent + move.nbytes > self.max_move_bytes \
                    or occupied.get(move.dst, 0) + move.nbytes > capacity.get(move.dst, 0):
                deferred.append(move)
                continue
            ordered.append(move)
            spent += move.nbytes
            occupied[move.dst] = occupied.get(move.dst, 0) + move.nbytes
            if move.src in occupied:
                occupied[move.src] -= move.nbytes
        return ordered, deferred

    def _effective(self, unit: Unit, tier: Tier) -> float:
        return unit.density * (1.0 + self.hysteresis) if unit.tier == tier else unit.density


def _reason(unit: Unit, target: Tier | None, rank: tuple[int, int] | None,
            thresholds: Mapping[Tier, float], capacity: Mapping[Tier, int], overflow: bool) -> str:
    head = (f"{unit.key!r}: rate {unit.rate:.3f} x weight {unit.weight:.3f} = density "
            f"{unit.density:.3f}, {unit.nbytes} B")
    if overflow:
        return f"{head}; fits in no allowed tier, stays in {unit.tier.name if unit.tier else 'none'}"
    assert target is not None
    if rank is None:
        where = f"the only allowed tier {target.name}"
    else:
        where = f"rank {rank[0]} of {rank[1]} candidates for {target.name} ({capacity[target]} B)"
    faster = [t for t in thresholds if t < target and t in unit.allowed]
    if faster:
        cut = max(faster)
        where += f"; {cut.name} admits density >= {thresholds[cut]:.3f}"
    move = "stays" if unit.tier == target else f"{unit.tier.name if unit.tier else 'new'} -> {target.name}"
    return f"{head}; {where}; {move}"


@dataclass(frozen=True, slots=True)
class LayerRank:
    layer: int
    seconds_per_step: float
    reason: str


def rank_layers(profile: Mapping[int | None, StreamProfile], layer_bytes: Mapping[int, int], *,
                waits: Mapping[int, float] | None = None, updates: Mapping[int, int] | None = None,
                link_bytes_per_s: float = 25e9, exclude: Iterable[int] = ()) -> list[LayerRank]:
    """Layers ordered by the expected seconds per step they cost while
    streamed: ``accesses per step * (bytes / link bandwidth + measured wait per
    update)``. The first ones gain most from GPU residency (B3).

    ``profile`` is ``HotnessMonitor.layer_profile()``; its ``mean_rate`` is
    the decayed accesses per step of the layer's blocks (1.0 when every block
    is read each step). ``layer_bytes`` is each layer's current KV bytes;
    ``waits`` / ``updates`` are measured stall seconds and update counts per
    layer (``LayerStats.wait_seconds`` and ``demands``). The link bandwidth
    is an assumption until measured (P0).
    """
    if link_bytes_per_s <= 0:
        raise ValueError("link_bytes_per_s must be positive")
    skip = set(exclude)
    out = []
    for layer, nbytes in layer_bytes.items():
        if layer in skip:
            continue
        prof = profile.get(layer)
        rate = prof.mean_rate if prof is not None else 0.0
        wait = 0.0
        if waits is not None and updates is not None and updates.get(layer):
            wait = waits.get(layer, 0.0) / updates[layer]
        transfer = nbytes / link_bytes_per_s
        cost = rate * (transfer + wait)
        out.append(LayerRank(layer, cost, f"layer {layer}: {rate:.3f} accesses/step x ({nbytes} B / "
                                          f"{link_bytes_per_s:.3g} B/s + {wait * 1e3:.3f} ms measured wait) "
                                          f"= {cost * 1e3:.3f} ms/step"))
    out.sort(key=lambda r: (-r.seconds_per_step, r.layer))
    return out

