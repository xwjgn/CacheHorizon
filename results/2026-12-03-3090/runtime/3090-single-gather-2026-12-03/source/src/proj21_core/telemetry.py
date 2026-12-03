"""One event structure and the off / benchmark / debug recording levels.

ARCHITECTURE section 5 and T1 of DEVELOPMENT.md: access records, lifecycle,
heat and decision events must be explainable, and the same events feed the
heat (``hotness.py``) and the metrics. This module defines the event and how
it is recorded; it does not decide anything.

Event kinds (``Kind``):

* ``READ`` / ``WRITE`` -- a real access: the consumer read KV (attention, a
  prefix hit) or new KV was written (an append, an in-place change). Only
  these two count as accesses and heat.
* ``TOUCH`` -- a refresh made only to keep something alive (vLLM's
  ``touch`` for GPU retention, section 4.2). Recorded and counted on its
  own, never as an access, so a policy cannot heat what it refreshes itself.
* ``FORGET`` -- the ranged blocks of one ``(layer, head)`` stream were freed.
  Its next ranged access starts a new heat history.
* ``TRANSFER`` -- a copy between tiers. ``cause`` says why (``load``,
  ``prefetch``, ``writeback``, ``stage``, ``spill``, ``promote``...); the
  four instants ``demand``, ``submit``, ``done``, ``ready`` follow
  ARCHITECTURE section 5 (access latency = ``ready - demand``).
* ``DECISION`` -- a placement decision with its explanation in ``detail``.
* ``STEP`` -- logical time advanced (a forward in mode B, a request in a
  replay). Heat is measured in steps, so logs replay to the same values.

What an access covers. A keyed event names one ``block`` (any string or int:
a prefix-chain key, a block number). A ranged event covers block numbers
``[lo, hi)`` of one ``(layer, head)`` stream, so mode B records "attention
read every block of layer 5" with one event whatever the context length.
``layer`` and ``head`` are ``None`` when the access covers every layer (a
vLLM block spans all layers) or every KV head.

Levels (``Level``):

* ``off`` -- nothing is recorded; the baseline for measuring overhead.
* ``benchmark`` -- in-memory counters only (events, bytes and tokens per kind
  and cause, plus a histogram of ``ready - demand``); no file I/O on the
  critical path.
* ``debug`` -- the same counters, and every event written to a JSONL file
  through a bounded buffer.

The two levels must agree: ``summarize(read_events(path))`` recomputes from a
debug log exactly the counters a benchmark run keeps (tested), which is the
cross-check ARCHITECTURE section 5 asks for.

Not thread-safe: one serial caller, like the allocator.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
import json
import math
from pathlib import Path
from typing import Any, TextIO

__all__ = ["Level", "Kind", "ACCESS_KINDS", "Event", "Telemetry", "read_events", "summarize",
           "WAIT_BUCKETS"]


class Level(str, Enum):
    OFF = "off"
    BENCHMARK = "benchmark"
    DEBUG = "debug"


class Kind(str, Enum):
    READ = "read"
    WRITE = "write"
    TOUCH = "touch"
    FORGET = "forget"
    TRANSFER = "transfer"
    DECISION = "decision"
    STEP = "step"


#: The kinds that are accesses (and therefore heat).
ACCESS_KINDS = frozenset({Kind.READ, Kind.WRITE})

#: Upper bounds (seconds) of the ``ready - demand`` histogram buckets; the
#: last bucket is open. Powers of four from 1 us to about 17 s.
WAIT_BUCKETS: tuple[float, ...] = tuple(1e-6 * 4.0 ** i for i in range(13))

_OPTIONAL = ("layer", "head", "block", "lo", "hi", "time", "src", "dst", "cause",
             "demand", "submit", "done", "ready", "detail")


@dataclass(frozen=True, slots=True)
class Event:
    """One telemetry event; see the module docstring for the fields' meaning.

    ``step`` is logical time. ``time`` is the wall clock (the table clock of
    the caller) when it is known. ``tokens`` and ``nbytes`` are what the
    access or transfer covered (0 when unknown). ``src`` / ``dst`` are tier
    names for transfers and decisions.
    """

    kind: Kind
    step: int
    layer: int | None = None
    head: int | None = None
    block: str | int | None = None
    lo: int | None = None
    hi: int | None = None
    tokens: int = 0
    nbytes: int = 0
    time: float | None = None
    src: str | None = None
    dst: str | None = None
    cause: str | None = None
    demand: float | None = None
    submit: float | None = None
    done: float | None = None
    ready: float | None = None
    detail: Mapping[str, Any] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, Kind):
            object.__setattr__(self, "kind", Kind(self.kind))
        if (self.lo is None) != (self.hi is None):
            raise ValueError("a ranged event needs both lo and hi")
        if self.lo is not None and not 0 <= self.lo <= self.hi:  # type: ignore[operator]
            raise ValueError(f"bad block range [{self.lo}, {self.hi})")
        if self.block is not None and self.lo is not None:
            raise ValueError("an event names one block or a range, not both")

    @property
    def wait(self) -> float | None:
        """``ready - demand`` (never negative: a prefetch can be ready early)."""
        if self.demand is None or self.ready is None:
            return None
        return max(0.0, self.ready - self.demand)

    def to_json(self) -> dict[str, Any]:
        """A JSON object without the fields left at their default."""
        out: dict[str, Any] = {"kind": self.kind.value, "step": self.step}
        if self.tokens:
            out["tokens"] = self.tokens
        if self.nbytes:
            out["nbytes"] = self.nbytes
        for name in _OPTIONAL:
            value = getattr(self, name)
            if value is not None:
                out[name] = dict(value) if name == "detail" else value
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Event:
        return cls(**dict(data))


class Telemetry:
    """Records events at one ``Level`` (see the module docstring).

    ``path`` is required for ``debug``: events are appended to it as JSONL,
    ``buffer_events`` at a time. Use it as a context manager or call
    ``close`` so the last events are written.
    """

    def __init__(self, level: Level | str = Level.OFF, *, path: str | Path | None = None,
                 buffer_events: int = 4096) -> None:
        self.level = Level(level)
        if self.level is Level.DEBUG and path is None:
            raise ValueError("the debug level writes a JSONL log: give a path")
        if buffer_events <= 0:
            raise ValueError("buffer_events must be positive")
        self.path = Path(path) if path is not None else None
        self._buffer: list[str] = []
        self._limit = buffer_events
        self._stream: TextIO | None = None
        self._counts = _Counts()

    @property
    def enabled(self) -> bool:
        return self.level is not Level.OFF

    def emit(self, event: Event) -> None:
        if self.level is Level.OFF:
            return
        self._counts.add(event)
        if self.level is Level.DEBUG:
            self._buffer.append(json.dumps(event.to_json(), separators=(",", ":"), ensure_ascii=False))
            if len(self._buffer) >= self._limit:
                self.flush()

    def counters(self) -> dict[str, Any]:
        """The benchmark summary (also kept at the debug level)."""
        return self._counts.summary()

    def flush(self) -> None:
        if not self._buffer:
            return
        if self._stream is None:
            assert self.path is not None
            self._stream = self.path.open("a", encoding="utf-8")
        self._stream.write("\n".join(self._buffer) + "\n")
        self._stream.flush()
        self._buffer.clear()

    def close(self) -> None:
        self.flush()
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def __enter__(self) -> Telemetry:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_events(path: str | Path) -> Iterator[Event]:
    """The events of a debug log, in the order they were emitted."""
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield Event.from_json(json.loads(line))


def summarize(events: Iterable[Event]) -> dict[str, Any]:
    """The counters ``Telemetry.counters`` keeps, recomputed from events."""
    counts = _Counts()
    for event in events:
        counts.add(event)
    return counts.summary()


class _Counts:
    """Events, bytes and tokens per (kind, cause) and the wait histogram."""

    __slots__ = ("events", "nbytes", "tokens", "waits", "wait_total", "steps")

    def __init__(self) -> None:
        self.events: Counter[str] = Counter()
        self.nbytes: Counter[str] = Counter()
        self.tokens: Counter[str] = Counter()
        self.waits: Counter[str] = Counter()
        self.wait_total: dict[str, float] = {}
        self.steps = 0

    def add(self, event: Event) -> None:
        label = event.kind.value if event.cause is None else f"{event.kind.value}:{event.cause}"
        self.events[label] += 1
        self.nbytes[label] += event.nbytes
        self.tokens[label] += event.tokens
        if event.kind is Kind.STEP:
            self.steps = max(self.steps, event.step)
        wait = event.wait
        if wait is not None:
            self.waits[f"{label}:{_bucket(wait)}"] += 1
            self.wait_total[label] = self.wait_total.get(label, 0.0) + wait

    def summary(self) -> dict[str, Any]:
        return {
            "events": dict(sorted(self.events.items())),
            "nbytes": dict(sorted((k, v) for k, v in self.nbytes.items() if v)),
            "tokens": dict(sorted((k, v) for k, v in self.tokens.items() if v)),
            "wait_histogram": dict(sorted(self.waits.items())),
            "wait_seconds": {k: round(v, 9) for k, v in sorted(self.wait_total.items())},
            "last_step": self.steps,
        }


def _bucket(wait: float) -> str:
    """The histogram bucket label of a wait: its upper bound, or ``inf``."""
    for bound in WAIT_BUCKETS:
        if wait <= bound:
            return f"le{bound:.3g}"
    return "inf" if not math.isnan(wait) else "nan"
