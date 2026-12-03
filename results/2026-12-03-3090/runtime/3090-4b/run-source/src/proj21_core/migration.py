"""Carry out a placement plan through the unified allocator (T2 driver).

``placement.TieringPolicy`` decides where units should be; this module turns
its ``Move``s into migrations (``Allocator.submit_migration`` with
``move=True``: reserve the target, copy, publish, then reclaim the source)
and records every decision with its reason as a telemetry ``DECISION``
event, so each migration can be traced back to the heat that caused it.

A move is skipped, never forced, when the allocator refuses it: the block is
gone, it has no current copy on the source tier any more, it is pinned, read
or already being copied (``LifecycleError``), or the target has no room
(``None``). Skips are reported with their reason; the next plan sees the new
state and decides again.

Who submits. By default the driver calls the allocator itself and is the only
one polling it (mode A's SSD tier, replays, tests). An adapter whose own
engine polls the allocator (mode B's ``TransferEngine``) passes ``submit``
so the engine owns the transfers and their completions.

Mode A interface. The vLLM adapter records accesses into a
``HotnessMonitor`` keyed by prefix-chain keys (a reuse hit is a ``READ``, a
stored block a ``WRITE``, GPU-retention refreshes are ``touch``), builds one
``Unit`` per block it manages (CPU primary or SSD), plans with the CPU and
SSD budgets and applies the plan here with ``handles`` mapping keys to core
handles. Framework-owned copies are never moved by core (the allocator
refuses them); the adapter hands their data over as ``source_buffer``
through its own ``submit``.

Not thread-safe: run it on the allocator's serial path.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field

from .allocator import Allocator
from .identity import BlockHandle, StaleHandleError
from .lifecycle import LifecycleError
from .placement import Move, Plan
from .telemetry import Event, Kind, Telemetry

__all__ = ["Applied", "MigrationDriver"]

Submit = Callable[[BlockHandle, Move], "int | None"]


@dataclass
class Applied:
    """What ``MigrationDriver.apply`` did with one plan."""

    started: list[tuple[Move, int]] = field(default_factory=list)   # (move, transfer id)
    skipped: list[tuple[Move, str]] = field(default_factory=list)   # (move, reason)

    @property
    def moved_bytes(self) -> int:
        return sum(move.nbytes for move, _ in self.started)


class MigrationDriver:
    """Applies ``Plan`` moves through an ``Allocator`` (module docstring).

    ``step`` returns the current logical step for the events (for example
    ``monitor.step``); ``telemetry`` receives one ``DECISION`` event per plan
    and per move.
    """

    def __init__(self, allocator: Allocator, *, telemetry: Telemetry | None = None,
                 step: Callable[[], int] = lambda: 0) -> None:
        self.allocator = allocator
        self.telemetry = telemetry if telemetry is not None and telemetry.enabled else None
        self._step = step

    def apply(self, plan: Plan, handles: Mapping[Hashable, BlockHandle], *,
              submit: Submit | None = None, include_deferred: bool = False) -> Applied:
        """Submit the plan's moves in order (demotions first). ``submit``
        defaults to ``Allocator.submit_migration(handle, to=dst, source=src,
        move=True)`` and must return a transfer id or ``None`` (no room)."""
        submit = submit or self._submit
        done = Applied()
        moves = plan.moves + (plan.deferred if include_deferred else [])
        if self.telemetry is not None:
            self.telemetry.emit(Event(Kind.DECISION, self._step(), cause="plan",
                                      time=self.allocator.clock(), detail=plan.summary()))
        for move in moves:
            handle = handles.get(move.key)
            reason = self._check(move, handle)
            tid = None
            if reason is None:
                assert handle is not None
                try:
                    tid = submit(handle, move)
                except (LifecycleError, StaleHandleError) as error:
                    reason = f"refused: {error}"
                else:
                    if tid is None:
                        reason = f"no room in {move.dst.name}"
            if tid is not None:
                done.started.append((move, tid))
            else:
                done.skipped.append((move, reason or "skipped"))
            if self.telemetry is not None:
                self.telemetry.emit(Event(
                    Kind.DECISION, self._step(), block=_block_label(move.key), nbytes=move.nbytes,
                    src=move.src.name, dst=move.dst.name, cause="promote" if move.promotion else "demote",
                    time=self.allocator.clock(),
                    detail={"reason": plan.explain(move.key), "density": move.density, "gain": move.gain,
                            "outcome": "started" if tid is not None else "skipped",
                            "transfer": tid, "skip": reason}))
        return done

    def _check(self, move: Move, handle: BlockHandle | None) -> str | None:
        if handle is None:
            return "no handle for this unit"
        if not self.allocator.table.is_live(handle):
            return "block no longer exists"
        if not self.allocator.info(handle).current(move.src):
            return f"no current copy on {move.src.name} any more"
        return None

    def _submit(self, handle: BlockHandle, move: Move) -> int | None:
        return self.allocator.submit_migration(handle, to=move.dst, source=move.src, move=True)


def _block_label(key: Hashable) -> str | int:
    """A JSON-friendly name for a unit key."""
    if isinstance(key, (str, int)):
        return key
    if isinstance(key, tuple):
        return ":".join(str(part) for part in key)
    return str(key)
