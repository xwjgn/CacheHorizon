"""Recovery scheduling contract: which pending KV recovery moves next.

A recovery scheduler orders the I/O that brings already-cached KV blocks back
to the GPU. It does not choose what is cached (``proj21_core.policy``), where
space is allocated (``allocator``) or how a transfer is executed safely
(``lifecycle`` and the backends); docs/ARCHITECTURE.md section 4.1.

The caller (the simulator now, ``proj21_vllm.ssd_tier``/``connector`` in P3)
owns the queues and every hard limit. Whenever a link can start one more
operation it calls ``pick`` with the requests that have an eligible next
chunk on that link; the scheduler returns one of them, or ``None`` to leave
the link to background work. Within a request chunks always move in prefix
order, so a scheduler picks requests, not chunks.

Links:

* ``SSD_READ`` -- SSD to host staging memory. Allowed before the request is
  dispatched to the GPU (prefetch) as long as the caller's staging limits
  hold; the caller filters out candidates that would exceed them.
* ``H2D`` -- host memory to GPU. Only for dispatched requests, whose GPU
  blocks exist.

The SSD also carries write-back (blocks demoted from the CPU tier), so the
SSD decision is ``choose_ssd``: read a candidate's next chunk, write one
write-back operation (``WRITE``) or stay idle. The caller enforces the hard
limit itself: once the write backlog reaches the write-back buffer, it writes
first for every scheduler and does not ask. Below that limit the scheduler's
write policy decides; the default, ``reads_first``, is the first P1 round's
rule (reads whenever ``pick`` returns one, writes otherwise). The static
policies ``watermark`` and ``share`` are the tunable baselines of the second
round (bandwidth allocation without deadlines).

What a scheduler may see is ``RecoveryView``: only information available at
decision time. A request's output length and anything about future arrivals
are deliberately absent (DEVELOPMENT.md section 6.2).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar, Final, Literal

__all__ = ["Link", "RecoveryView", "Estimates", "SsdState", "WRITE", "SsdChoice",
           "WRITE_POLICIES", "RecoveryScheduler"]

WRITE: Final = "write"
"""``choose_ssd`` result: issue one write-back operation."""


class Link(str, Enum):
    SSD_READ = "ssd_read"
    H2D = "h2d"


@dataclass(slots=True)
class RecoveryView:
    """Decision-time facts about one request with KV still to recover.

    ``due`` is the request's first-token deadline (arrival plus its TTFT
    target). ``prefill_tokens`` is what remains to compute after recovery,
    known once the prefix lookup is done. ``queue_position`` counts queued
    requests ahead in the GPU admission queue (0 = next) and is ``None`` once
    dispatched. Byte counts exclude chunks already in flight.

    A request preempted on the GPU (simulator: recompute when KV space runs
    out) is queued again at the front and dispatched again: ``dispatched``,
    ``dispatch_time``, ``prefill_tokens`` and the byte counts start over;
    ``due`` stays its first-token deadline.
    """

    rid: int
    arrival: float
    due: float
    input_tokens: int
    prefill_tokens: int
    dispatched: bool = False
    dispatch_time: float | None = None
    queue_position: int | None = None
    ssd_unread_bytes: int = 0
    not_on_gpu_bytes: int = 0


@dataclass(frozen=True, slots=True)
class Estimates:
    """Throughput estimates a scheduler may use (from P0 microbenchmarks;
    in the simulator, by default, the simulated values)."""

    ssd_read_bytes_per_s: float
    h2d_bytes_per_s: float
    prefill_tokens_per_s: float
    ssd_write_bytes_per_s: float | None = None  # None: same as reads
    ssd_op_latency_s: float = 0.0


@dataclass(frozen=True, slots=True)
class SsdState:
    """The SSD side at one decision, as the caller sees it (bytes).

    ``write_inflow_bytes`` is write-back that dispatched requests will add
    when their prefill finishes: the blocks their admission demotes, known
    once the request holds its GPU blocks. ``prefetch_*`` describe staging
    memory held for requests that are not dispatched yet.
    """

    write_backlog_bytes: int
    write_buffer_bytes: int
    write_op_bytes: int
    write_inflow_bytes: int = 0
    prefetch_staged_bytes: int = 0
    prefetch_limit_bytes: int = 0


SsdChoice = RecoveryView | Literal["write"] | None
WRITE_POLICIES = ("reads_first", "watermark", "share")


def parse_write_policy(spec: str) -> tuple[str, float | None]:
    """``"reads_first"``, ``"watermark:F"`` or ``"share:F"`` with 0 < F <= 1.

    * ``watermark:F`` -- writes go first once the backlog reaches F of the
      write-back buffer (eager write-back below the hard limit).
    * ``share:F`` -- while the scheduler has a read it wants to issue and
      write-back is pending, writes get at least F of the SSD time (a static
      bandwidth split, like a weighted fair queue: time one class has the SSD
      to itself, and writes the hard limit forces, do not count).
    """
    name, _, level = spec.partition(":")
    if name not in WRITE_POLICIES:
        raise ValueError(f"unknown write policy {spec!r}; use reads_first, watermark:F or share:F")
    if name == "reads_first":
        if level:
            raise ValueError("reads_first takes no level")
        return name, None
    try:
        value = float(level)
    except ValueError:
        raise ValueError(f"write policy {spec!r} needs a level, e.g. {name}:0.5") from None
    if not 0 < value <= 1:
        raise ValueError(f"write policy level must be in (0, 1], got {value}")
    return name, value


class RecoveryScheduler(ABC):
    name: ClassVar[str]

    def __init__(self, writes: str = "reads_first") -> None:
        self.estimates: Estimates | None = None
        self.writes = writes
        self._write_policy, self._write_level = parse_write_policy(writes)
        self._write_s = self._read_s = 0.0  # contended SSD busy time of the current backlog period
        self._contended_op = False  # the operation choose_ssd just returned had both classes waiting

    def bind(self, estimates: Estimates) -> None:
        """Called once before the first decision."""
        self.estimates = estimates

    @property
    def bound_estimates(self) -> Estimates:
        """The estimates given to ``bind``; an error before it was called."""
        if self.estimates is None:
            raise RuntimeError(f"{self.name}: bind() must be called before the first decision")
        return self.estimates

    @abstractmethod
    def pick(self, link: Link, candidates: Sequence[RecoveryView], now: float) -> RecoveryView | None:
        """Choose the request whose next chunk moves on ``link`` now.

        ``candidates`` is non-empty. Returning ``None`` leaves the link idle
        (or to background write-back) until the next event.
        """

    def choose_ssd(self, candidates: Sequence[RecoveryView], ssd: SsdState, now: float) -> SsdChoice:
        """The SSD's next operation: a candidate (read its next chunk),
        ``WRITE`` (one write-back operation) or ``None`` (idle until the next
        event).

        Called when the SSD is free, the backlog is below the hard limit and
        at least one read candidate exists. ``WRITE`` needs a backlog. The
        caller issues the returned operation at once and reports it through
        ``on_ssd_op``.
        """
        backlog = ssd.write_backlog_bytes
        read = self.pick(Link.SSD_READ, candidates, now)
        self._contended_op = read is not None and bool(backlog)
        if read is None:
            return WRITE if backlog else None  # no read wanted: write-back has the SSD to itself
        if backlog and self._writes_first(ssd):
            return WRITE
        return read

    def _writes_first(self, ssd: SsdState) -> bool:
        level = self._write_level
        if level is None:
            return False
        if self._write_policy == "watermark":
            return ssd.write_backlog_bytes >= level * ssd.write_buffer_bytes
        # share: writes are owed time while their share of the contended
        # time in this backlog period is below the level.
        return self._write_s < level * (self._write_s + self._read_s)

    def on_ssd_op(self, write: bool, seconds: float, backlog_after: int) -> None:
        """The caller started an SSD operation (any cause, forced writes too).

        Only an operation that ``choose_ssd`` returned while it wanted a read
        and write-back was pending counts toward the ``share`` split, so time
        one class has the SSD to itself builds up no debt for the other.
        """
        if self._contended_op:
            if write:
                self._write_s += seconds
            else:
                self._read_s += seconds
            self._contended_op = False
        if backlog_after == 0:
            self._write_s = self._read_s = 0.0

    def on_dispatch(self, view: RecoveryView, now: float) -> None:
        """A request left the admission queue (GPU blocks allocated)."""

    def describe(self) -> dict:
        out: dict = {"name": self.name}
        if self.writes != "reads_first":
            out["writes"] = self.writes
        return out
