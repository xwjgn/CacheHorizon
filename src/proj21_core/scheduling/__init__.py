"""Recovery scheduling (docs/ARCHITECTURE.md section 4.1, ``scheduling/``).

``demand_first``, ``fixed_window`` (PCR mechanism port) and ``edf`` are the
baselines; ``deadline`` is the main research line (research plan section 2).
The same classes run in the P1 simulator and, from P3, behind the vLLM
adapter.
"""

from __future__ import annotations

from typing import Any

from .base import Estimates, Link, RecoveryScheduler, RecoveryView
from .deadline import DeadlineScheduler
from .demand_first import DemandFirstScheduler
from .edf import EDFScheduler
from .fixed_window import FixedWindowScheduler

__all__ = [
    "Link", "RecoveryView", "Estimates", "RecoveryScheduler", "DemandFirstScheduler",
    "FixedWindowScheduler", "EDFScheduler", "DeadlineScheduler", "SCHEDULERS", "make_scheduler",
]

SCHEDULERS: dict[str, type[RecoveryScheduler]] = {
    cls.name: cls for cls in (DemandFirstScheduler, FixedWindowScheduler, EDFScheduler, DeadlineScheduler)
}


def make_scheduler(name: str, **params: Any) -> RecoveryScheduler:
    """Build a scheduler from its configuration name and parameters."""
    try:
        cls = SCHEDULERS[name]
    except KeyError:
        raise ValueError(f"unknown scheduler {name!r}; choose from {sorted(SCHEDULERS)}") from None
    return cls(**params)
