"""Explainable KV heat from real accesses (T1).

DEVELOPMENT.md T1 asks for interpretable access records and heat, and refuses
attention weights as a stand-in for memory accesses. ``HotnessMonitor``
therefore only counts accesses that happened: a ``READ`` (attention read the
KV, a prefix block was reused) or a ``WRITE`` (KV appended or changed).
Refreshes made only to keep something alive (``touch``) and transfers are
recorded elsewhere and never heat anything.

Time is logical: ``step`` counts forwards (mode B) or requests (a replay), so
the heat of a log replays to the same numbers on any machine.

Heat of one unit (a block of one layer and KV-head group) at step ``now``,
with half-life ``H`` steps and ``d = 2 ** (-1 / H)``:

* ``reads``, ``writes`` -- access counts; ``first``, ``last`` -- the steps of
  the first and latest access; ``recency = now - last``.
* ``crf = sum(d ** (now - t) for each access step t)`` -- the combined
  recency and frequency of LRFU (Lee et al., 2001): every access adds 1 and
  the sum halves every ``H`` steps.
* ``rate = crf / sum(d ** s for s in 0..now - first)`` -- the decayed
  accesses per step since the first access. A unit accessed once in every
  step since it appeared has ``rate == 1`` whatever its age; a unit used once
  long ago tends to 0. Placement (``placement.py``) ranks by ``rate``.

Two ways to record, one result:

* keyed (``access``): any block id (a prefix-chain key in mode A or a
  replay); O(1) per access.
* ranged (``access_range``): block numbers ``[lo, hi)`` of one ``(layer,
  head)`` stream; O(1) amortised per call whatever the range length. Mode B
  reads every block of a layer in each forward, so per-block recording would
  cost O(context) per update; the ranged form keeps the monitor's cost
  independent of the context length. Counts and ``crf`` are kept as
  difference arrays, ``first`` and ``last`` as piecewise-constant maps, and
  per-block values are materialised only when asked (``stream_heats``).

Layers and heads. ``layer`` / ``head`` are ``None`` when an access covers all
layers (a vLLM block spans every layer) or all KV heads. Under exact dense
attention every decode step reads every cached block of every layer and head
once, so their frequencies come out equal; differences appear where the
model or the adapter makes them real (sliding-window or hybrid layers, layers
with different KV head counts, prefix reuse across requests). The monitor
reports what it is given and invents nothing.

``replay(events)`` rebuilds a monitor from a debug log (``telemetry``). A
``FORGET`` marks the end of a ranged stream's lifetime. Older logs omit
this marker, so any releases in those runs cannot be reconstructed.
Not thread-safe.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Hashable, Iterable, Iterator
from dataclasses import dataclass
import math

from .telemetry import ACCESS_KINDS, Event, Kind, Telemetry

__all__ = ["Heat", "StreamProfile", "HotnessMonitor"]

#: Re-base the ranged weights before 2 ** exponent gets near float overflow.
_REBASE_EXPONENT = 512.0


@dataclass(frozen=True, slots=True)
class Heat:
    """The heat of one unit at step ``now`` (module docstring)."""

    block: Hashable
    layer: int | None
    head: int | None
    reads: int
    writes: int
    first: int | None
    last: int | None
    crf: float
    rate: float
    now: int

    @property
    def accesses(self) -> int:
        return self.reads + self.writes

    @property
    def age(self) -> int | None:
        return None if self.first is None else self.now - self.first

    @property
    def recency(self) -> int | None:
        return None if self.last is None else self.now - self.last

    def explain(self) -> str:
        where = f"block {self.block}"
        if self.layer is not None:
            where += f" layer {self.layer}"
        if self.head is not None:
            where += f" head {self.head}"
        if self.first is None:
            return f"{where}: never accessed (rate 0)"
        return (f"{where}: {self.reads} reads + {self.writes} writes since step {self.first}, "
                f"last at step {self.last} ({self.recency} steps ago); "
                f"crf {self.crf:.3f}, rate {self.rate:.3f} accesses/step")


@dataclass(frozen=True, slots=True)
class StreamProfile:
    """Aggregate heat of one ``(layer, head)`` stream or one layer."""

    layer: int | None
    head: int | None
    blocks: int            # units seen (accessed at least once)
    reads: int
    writes: int
    touches: int
    mean_rate: float       # over the units seen
    min_rate: float
    max_rate: float
    first: int | None
    last: int | None

    @property
    def accesses(self) -> int:
        return self.reads + self.writes


class _KeyStat:
    __slots__ = ("reads", "writes", "first", "last", "crf")

    def __init__(self, step: int) -> None:
        self.reads = 0
        self.writes = 0
        self.first = step
        self.last = step
        self.crf = 0.0   # value at step ``last``


class _Paint:
    """A piecewise-constant map from block numbers ``[0, inf)`` to a step or
    ``None``: ``starts[i]`` begins a run with ``values[i]``."""

    __slots__ = ("starts", "values", "prefix")

    def __init__(self) -> None:
        self.starts: list[int] = [0]
        self.values: list[int | None] = [None]
        self.prefix = 0  # [0, prefix) is all set (fast path of ``fill``)

    def _split(self, x: int) -> int:
        i = bisect_right(self.starts, x) - 1
        if self.starts[i] != x:
            self.starts.insert(i + 1, x)
            self.values.insert(i + 1, self.values[i])
            i += 1
        return i

    def _merge(self, lo: int, hi: int) -> None:
        """Merge equal neighbours among runs ``lo..hi`` (indices)."""
        i = max(lo, 1)
        while i <= min(hi, len(self.starts) - 1):
            if self.values[i] == self.values[i - 1]:
                del self.starts[i]
                del self.values[i]
                hi -= 1
            else:
                i += 1

    def assign(self, lo: int, hi: int, value: int) -> None:
        if lo >= hi:
            return
        i = self._split(lo)
        j = self._split(hi)
        self.starts[i:j] = [lo]
        self.values[i:j] = [value]
        self._merge(i - 1, i + 1)
        if lo <= self.prefix < hi:
            self._extend_prefix()

    def fill(self, lo: int, hi: int, value: int) -> None:
        """Set ``value`` where nothing is set yet."""
        lo = max(lo, self.prefix) if lo <= self.prefix else lo
        if lo >= hi:
            return
        i = self._split(lo)
        j = self._split(hi)
        for k in range(i, j):
            if self.values[k] is None:
                self.values[k] = value
        self._merge(i - 1, j)
        self._extend_prefix()

    def _extend_prefix(self) -> None:
        i = bisect_right(self.starts, self.prefix) - 1
        while i < len(self.starts) and self.values[i] is not None:
            i += 1
        self.prefix = self.starts[i] if i < len(self.starts) else self.prefix

    def get(self, x: int) -> int | None:
        return self.values[bisect_right(self.starts, x) - 1]

    def runs(self, lo: int, hi: int) -> Iterator[tuple[int, int, int | None]]:
        """``(start, end, value)`` runs covering ``[lo, hi)``."""
        i = bisect_right(self.starts, lo) - 1
        while lo < hi:
            end = self.starts[i + 1] if i + 1 < len(self.starts) else hi
            end = min(end, hi)
            yield lo, end, self.values[i]
            lo = end
            i += 1


class _Stream:
    """Ranged statistics of one ``(layer, head)`` stream."""

    __slots__ = ("reads", "writes", "weights", "base", "first", "last", "end", "touches")

    def __init__(self, base: int) -> None:
        self.reads: dict[int, int] = {}      # difference arrays over block numbers
        self.writes: dict[int, int] = {}
        self.weights: dict[int, float] = {}  # crf weights 2 ** ((t - base) / H)
        self.base = base
        self.first = _Paint()
        self.last = _Paint()
        self.end = 0                         # 1 + the highest block number seen
        self.touches = 0

    def add(self, lo: int, hi: int, step: int, write: bool, half_life: float) -> None:
        counts = self.writes if write else self.reads
        counts[lo] = counts.get(lo, 0) + 1
        counts[hi] = counts.get(hi, 0) - 1
        exponent = (step - self.base) / half_life
        if exponent > _REBASE_EXPONENT:
            scale = 2.0 ** -exponent
            self.weights = {k: v * scale for k, v in self.weights.items()}
            self.base = step
            exponent = 0.0
        weight = 2.0 ** exponent
        self.weights[lo] = self.weights.get(lo, 0.0) + weight
        self.weights[hi] = self.weights.get(hi, 0.0) - weight
        self.first.fill(lo, hi, step)
        self.last.assign(lo, hi, step)
        self.end = max(self.end, hi)


def _prefix_sums(diff: dict, end: int, cast: type) -> list:
    """Values over ``[0, end)`` of a difference array."""
    out = [cast(0)] * end
    total = cast(0)
    points = sorted(k for k in diff if k < end)
    for index, point in enumerate(points):
        total += diff[point]
        stop = points[index + 1] if index + 1 < len(points) else end
        for b in range(point, stop):
            out[b] = total
    return out


class HotnessMonitor:
    """Online heat of KV units from access events (module docstring).

    ``half_life`` is in steps. With ``telemetry``, every recorded event is also
    emitted there, so a debug log can rebuild this monitor (``replay``).
    """

    def __init__(self, half_life: float = 16.0, *, telemetry: Telemetry | None = None) -> None:
        if not half_life > 0 or math.isinf(half_life):
            raise ValueError("half_life must be a positive number of steps")
        self.half_life = float(half_life)
        self._d = 2.0 ** (-1.0 / self.half_life)
        self.telemetry = telemetry if telemetry is not None and telemetry.enabled else None
        self.step = 0
        self._keys: dict[tuple[Hashable, int | None, int | None], _KeyStat] = {}
        self._key_touches: dict[tuple[Hashable, int | None, int | None], int] = {}
        self._streams: dict[tuple[int | None, int | None], _Stream] = {}
        self.touches = 0

    # ---------------------------------------------------------------- record

    def advance(self, steps: int = 1, *, time: float | None = None) -> int:
        """Move logical time forward; returns the new step."""
        if steps < 0:
            raise ValueError("time does not go back")
        if steps:
            self.step += steps
            if self.telemetry is not None:
                self.telemetry.emit(Event(Kind.STEP, self.step, time=time))
        return self.step

    def access(self, block: str | int, *, op: Kind = Kind.READ, layer: int | None = None,
               head: int | None = None, tokens: int = 0, nbytes: int = 0,
               time: float | None = None) -> None:
        """A real access to one unit (keyed)."""
        write = self._op(op)
        key = (block, layer, head)
        stat = self._keys.get(key)
        if stat is None:
            stat = self._keys[key] = _KeyStat(self.step)
        stat.crf = stat.crf * self._d ** (self.step - stat.last) + 1.0
        stat.last = self.step
        if write:
            stat.writes += 1
        else:
            stat.reads += 1
        if self.telemetry is not None:
            self.telemetry.emit(Event(op, self.step, layer=layer, head=head, block=block, tokens=tokens,
                                      nbytes=nbytes, time=time))

    def access_range(self, layer: int | None, lo: int, hi: int, *, op: Kind = Kind.READ,
                     head: int | None = None, tokens: int = 0, nbytes: int = 0,
                     time: float | None = None) -> None:
        """A real access to block numbers ``[lo, hi)`` of the ``(layer, head)`` stream."""
        write = self._op(op)
        if not 0 <= lo <= hi:
            raise ValueError(f"bad block range [{lo}, {hi})")
        if lo == hi:
            return
        stream = self._streams.get((layer, head))
        if stream is None:
            stream = self._streams[(layer, head)] = _Stream(self.step)
        stream.add(lo, hi, self.step, write, self.half_life)
        if self.telemetry is not None:
            self.telemetry.emit(Event(op, self.step, layer=layer, head=head, lo=lo, hi=hi, tokens=tokens,
                                      nbytes=nbytes, time=time))

    def touch(self, block: str | int | None = None, *, layer: int | None = None,
              head: int | None = None, lo: int | None = None, hi: int | None = None,
              time: float | None = None) -> None:
        """A refresh that is not an access: counted, never heat."""
        self.touches += 1
        if lo is not None:
            stream = self._streams.get((layer, head))
            if stream is not None:
                stream.touches += 1
        else:
            key = (block, layer, head)
            self._key_touches[key] = self._key_touches.get(key, 0) + 1
        if self.telemetry is not None:
            self.telemetry.emit(Event(Kind.TOUCH, self.step, layer=layer, head=head, block=block,
                                      lo=lo, hi=hi, time=time))

    def record(self, event: Event) -> None:
        """Apply a logged step, access, touch or ranged-stream release."""
        if event.kind is Kind.STEP:
            if event.step < self.step:
                raise ValueError(f"step {event.step} after step {self.step}")
            self.step = event.step
            return
        if event.kind not in (Kind.TOUCH, Kind.FORGET) and event.kind not in ACCESS_KINDS:
            return
        if event.step != self.step:
            raise ValueError(f"event at step {event.step} while the monitor is at {self.step}")
        if event.kind is Kind.FORGET:
            self.forget(event.layer, event.head)
        elif event.kind is Kind.TOUCH:
            self.touch(event.block, layer=event.layer, head=event.head, lo=event.lo, hi=event.hi)
        elif event.kind in ACCESS_KINDS:
            if event.lo is not None:
                self.access_range(event.layer, event.lo, event.hi,  # type: ignore[arg-type]
                                  op=event.kind, head=event.head)
            elif event.block is not None:
                self.access(event.block, op=event.kind, layer=event.layer, head=event.head)
            else:
                raise ValueError("an access names a block or a block range")

    def forget(self, layer: int | None, head: int | None = None) -> None:
        """Drop the ranged statistics of one stream (its blocks were freed;
        new blocks at the same numbers are new data)."""
        stream = self._streams.pop((layer, head), None)
        if stream is not None and self.telemetry is not None:
            self.telemetry.emit(Event(Kind.FORGET, self.step, layer=layer, head=head))

    @classmethod
    def replay(cls, events: Iterable[Event], half_life: float = 16.0) -> HotnessMonitor:
        monitor = cls(half_life)
        for event in events:
            monitor.record(event)
        return monitor

    # ----------------------------------------------------------------- query

    def heat(self, block: Hashable, *, layer: int | None = None, head: int | None = None) -> Heat:
        """Heat of one unit: a keyed block, or block number ``block`` of the
        ``(layer, head)`` stream when there is one."""
        key = (block, layer, head)
        if key in self._keys:
            return self._key_heat(key, self._keys[key])
        stream = self._streams.get((layer, head))
        if stream is not None and isinstance(block, int) and 0 <= block < stream.end:
            return self.stream_heats(layer, head, lo=block, hi=block + 1)[0]
        return Heat(block, layer, head, 0, 0, None, None, 0.0, 0.0, self.step)

    def keyed_heats(self) -> Iterator[Heat]:
        for key, stat in self._keys.items():
            yield self._key_heat(key, stat)

    def streams(self) -> list[tuple[int | None, int | None]]:
        """The ``(layer, head)`` streams with ranged accesses."""
        return list(self._streams)

    def stream_end(self, layer: int | None, head: int | None = None) -> int:
        stream = self._streams.get((layer, head))
        return 0 if stream is None else stream.end

    def stream_heats(self, layer: int | None, head: int | None = None, *, lo: int = 0,
                     hi: int | None = None) -> list[Heat]:
        """Heat of block numbers ``[lo, hi)`` of one stream (default: all seen)."""
        stream = self._streams.get((layer, head))
        if stream is None:
            return []
        hi = stream.end if hi is None else hi
        if not 0 <= lo <= hi:
            raise ValueError(f"bad block range [{lo}, {hi})")
        reads = _prefix_sums(stream.reads, hi, int)
        writes = _prefix_sums(stream.writes, hi, int)
        weights = _prefix_sums(stream.weights, hi, float)
        scale = 2.0 ** (-(self.step - stream.base) / self.half_life)
        first: list[int | None] = [None] * hi
        last: list[int | None] = [None] * hi
        for paint, out in ((stream.first, first), (stream.last, last)):
            for a, b, value in paint.runs(lo, hi):
                for block in range(a, b):
                    out[block] = value
        heats = []
        for block in range(lo, hi):
            crf = max(0.0, weights[block] * scale)
            heats.append(Heat(block, layer, head, reads[block], writes[block], first[block], last[block],
                              crf, self._rate(crf, first[block]), self.step))
        return heats

    def profile(self) -> dict[tuple[int | None, int | None], StreamProfile]:
        """Aggregate heat per ``(layer, head)``: every stream, and the keyed
        units grouped by their layer and head."""
        groups: dict[tuple[int | None, int | None], list[Heat]] = {}
        for key in self._streams:
            groups[key] = [h for h in self.stream_heats(*key) if h.first is not None]
        for heat in self.keyed_heats():
            groups.setdefault((heat.layer, heat.head), []).append(heat)
        touches: dict[tuple[int | None, int | None], int] = {k: s.touches for k, s in self._streams.items()}
        for (_, layer, head), count in self._key_touches.items():
            touches[(layer, head)] = touches.get((layer, head), 0) + count
        return {key: _aggregate(key, heats, touches.get(key, 0)) for key, heats in sorted(
            groups.items(), key=lambda item: (_order(item[0][0]), _order(item[0][1])))}

    def layer_profile(self) -> dict[int | None, StreamProfile]:
        """Aggregate heat per layer (all heads together)."""
        by_layer: dict[int | None, list[StreamProfile]] = {}
        for (layer, _), prof in self.profile().items():
            by_layer.setdefault(layer, []).append(prof)
        return {layer: _merge(layer, profs) for layer, profs in by_layer.items()}

    def head_profile(self, layer: int | None) -> dict[int | None, StreamProfile]:
        """Aggregate heat per KV head of one layer; ``None`` stands for an
        access that covered every head at once."""
        return {head: prof for (lay, head), prof in self.profile().items() if lay == layer}

    # -------------------------------------------------------------- internals

    @staticmethod
    def _op(op: Kind) -> bool:
        op = Kind(op)
        if op not in ACCESS_KINDS:
            raise ValueError(f"{op.value} is not an access")
        return op is Kind.WRITE

    def _rate(self, crf: float, first: int | None) -> float:
        if first is None:
            return 0.0
        age = self.step - first
        norm = (1.0 - self._d ** (age + 1)) / (1.0 - self._d)
        return crf / norm

    def _key_heat(self, key: tuple[Hashable, int | None, int | None], stat: _KeyStat) -> Heat:
        crf = stat.crf * self._d ** (self.step - stat.last)
        block, layer, head = key
        return Heat(block, layer, head, stat.reads, stat.writes, stat.first, stat.last, crf,
                    self._rate(crf, stat.first), self.step)


def _order(value: int | None) -> tuple[int, int]:
    return (0, -1) if value is None else (1, value)


def _aggregate(key: tuple[int | None, int | None], heats: list[Heat], touches: int) -> StreamProfile:
    rates = [h.rate for h in heats]
    firsts = [h.first for h in heats if h.first is not None]
    lasts = [h.last for h in heats if h.last is not None]
    return StreamProfile(key[0], key[1], len(heats), sum(h.reads for h in heats),
                         sum(h.writes for h in heats), touches,
                         sum(rates) / len(rates) if rates else 0.0, min(rates, default=0.0),
                         max(rates, default=0.0), min(firsts, default=None), max(lasts, default=None))


def _merge(layer: int | None, profs: list[StreamProfile]) -> StreamProfile:
    blocks = sum(p.blocks for p in profs)
    mean = sum(p.mean_rate * p.blocks for p in profs) / blocks if blocks else 0.0
    firsts = [p.first for p in profs if p.first is not None]
    lasts = [p.last for p in profs if p.last is not None]
    return StreamProfile(layer, None, blocks, sum(p.reads for p in profs), sum(p.writes for p in profs),
                         sum(p.touches for p in profs), mean, min((p.min_rate for p in profs), default=0.0),
                         max((p.max_rate for p in profs), default=0.0), min(firsts, default=None),
                         max(lasts, default=None))
