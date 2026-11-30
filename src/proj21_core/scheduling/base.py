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

What a scheduler may see is ``RecoveryView``: only information available at
decision time. A request's output length and anything about future arrivals
are deliberately absent (DEVELOPMENT.md section 6.2).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

__all__ = ["Link", "RecoveryView", "Estimates", "RecoveryScheduler"]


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


class RecoveryScheduler(ABC):
    name: ClassVar[str]

    def __init__(self) -> None:
        self.estimates: Estimates | None = None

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

    def on_dispatch(self, view: RecoveryView, now: float) -> None:
        """A request left the admission queue (GPU blocks allocated)."""

    def describe(self) -> dict:
        return {"name": self.name}
