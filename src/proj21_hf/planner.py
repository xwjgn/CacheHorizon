"""B3's adaptive choice of the resident layers and the prefill chunk size.

docs/B3_JOINT_OPTIMIZATION.md section 3. For a request (prompt ``T``, new
tokens ``D``), a GPU budget ``M`` and a model's KV geometry:

1. For every candidate chunk size ``C``, the memory it leaves for resident
   layers is ``M`` minus the weights and framework (``Memory``), the
   workspace peak over the forwards of that schedule (``Workspace``, fitted
   on calibration runs), the two slots, the gather copies and the allocator
   slack. ``C`` fixes everything else, so the most resident layers that fit
   is the best number for that ``C``: a resident layer only removes loads
   and write-backs, it never adds work.
2. ``simulate`` replays B3's schedule for that ``(R, C)``: one H2D and one
   D2H stream (sharing one channel when the link is not full duplex, as
   measured on the RTX 5060 Ti's PCIe 4.0 x8 link), two slots, the next streaming layer prefetched when the
   current one updates, a slot reloaded only after its previous user's
   compute and write-back. Per-layer compute (``Compute``) and the link
   (``Link``) are fitted on calibration runs. It gives every token's time,
   so TTFT, TPOT and the waits, which bytes alone cannot rank: a transfer
   hidden under compute costs nothing, and every extra forward re-reads the
   weights and pays its fixed overhead.
3. ``decide`` keeps the candidate with the smallest end-to-end time, or the
   smallest TTFT under a TPOT limit.

``calibrate`` turns ``scripts/b3_bench.py`` results into the fitted models:
the workspace from all-resident B3 runs (which move nothing: peak minus
weights, buffers and gather copies), per-layer compute from their layer
events, per-forward overheads from their token times, and the per-transfer
and host costs of one block copy from B2 runs on the same calibration
points. Layer times are read from
per-call rows (``layer_calls``) or per-forward sums (``layer_forwards``);
runs that spilled into shared system memory (``shared_usage_bytes_peak``
more than ``SPILL_BYTES`` above the page-locked host memory, which WDDM also
counts as shared: it falls back to system memory silently instead of
failing) are left out.

Standard library only.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from .residency import Geometry, Plan, cache_bytes, chunks, gather_bytes, host_bytes, layout, spread, traffic_of

# ------------------------------------------------------------------ models


@dataclass(frozen=True)
class Workspace:
    """Activation and attention workspace of one forward of ``chunk`` tokens
    over ``length`` positions, without any KV storage or KV copies:
    ``a0 + a1·C + a2·S + a3·C·S`` bytes, plus ``margin``.

    Fragmentation. Under its cap the caching allocator frees its unused
    cached segments and retries before raising OOM, but free space inside
    segments still in use stays reserved. The largest single request of a
    forward is its attention mask, ``C × S`` elements of ``mask_bytes``
    (chunks after the first; the first runs causal SDPA without a mask), and
    it needs a contiguous block. ``peak`` therefore also charges
    ``fragmentation × mask − margin`` (when positive) for the largest mask
    of the schedule: r4's evaluation ran out of memory at 16K, ``C = 8192``
    asking for a 256 MiB mask with 313 MiB reserved but unusable, a point
    the allocated peak alone predicted to fit (docs/B3_JOINT_OPTIMIZATION.md
    4.11). ``mask_bytes = 0`` (fits made before) charges nothing."""

    a0: float
    a1: float
    a2: float
    a3: float
    margin: int = 0
    mask_bytes: int = 0
    fragmentation: float = 0.0

    def bytes(self, chunk: int, length: int) -> int:
        value = self.a0 + self.a1 * chunk + self.a2 * length + self.a3 * chunk * length
        return max(0, math.ceil(value)) + self.margin

    def largest_mask(self, lengths: Sequence[int]) -> int:
        """Bytes of the largest attention mask over a schedule's forwards."""
        history = best = 0
        for size in lengths:
            if history:
                best = max(best, size * (history + size) * self.mask_bytes)
            history += size
        return best

    def fragmentation_bytes(self, lengths: Sequence[int]) -> int:
        """Room kept free beyond the allocated peak for the largest mask to
        find a contiguous block (the class docstring); part of ``peak``."""
        return max(0, math.ceil(self.fragmentation * self.largest_mask(lengths)) - self.margin)

    def peak(self, lengths: Sequence[int]) -> int:
        """The largest workspace over a schedule's forwards, plus the
        fragmentation allowance."""
        history = best = 0
        for size in lengths:
            history += size
            best = max(best, self.bytes(size, history))
        return best + self.fragmentation_bytes(lengths)


@dataclass(frozen=True)
class Compute:
    """Seconds of one decoder layer for ``chunk`` tokens over ``length``
    positions, ``b0 + b1·C + b2·P(C, S) + b3·S``, and the per-forward time
    outside the layers (embedding, final norm, logits, sampling, host
    synchronization). ``b2`` is attention's arithmetic per query-position
    pair (``attention_pairs``); ``b3`` is reading and copying the layer's
    whole KV once per forward (memory bound, so it dominates decode, where
    ``C = 1``)."""

    b0: float
    b1: float
    b2: float
    prefill_overhead: float = 0.0
    decode_overhead: float = 0.0
    b3: float = 0.0

    def layer(self, chunk: int, length: int) -> float:
        return max(0.0, self.b0 + self.b1 * chunk + self.b2 * attention_pairs(chunk, length) + self.b3 * length)


def attention_pairs(chunk: int, length: int) -> float:
    """Query-position pairs attention computes: ``C·S``, except for a forward
    without history (the first prefill chunk), which Transformers runs as
    causal SDPA without a mask, so the kernel skips the masked half:
    ``C²/2``. Later chunks pass an explicit mask and compute every pair
    (r4 calibration: a single 8K chunk took 41% less than ``C·S`` predicts)."""
    return chunk * length / 2 if length == chunk else float(chunk * length)


@dataclass(frozen=True)
class Link:
    """Measured pinned copy bandwidths and the fixed costs of one block
    transfer. ``seconds_per_transfer`` occupies the copy channel (setup of
    each copy on the device); ``submit_seconds`` is the host's time to submit
    one copy (allocator bookkeeping, events), during which the same thread
    cannot launch the layer's compute, so it delays the compute clock.
    ``duplex=False``: H2D and D2H share one channel, each copy running alone
    at its own bandwidth."""

    h2d_bytes_per_s: float
    d2h_bytes_per_s: float
    seconds_per_transfer: float = 0.0
    duplex: bool = True
    submit_seconds: float = 0.0


@dataclass(frozen=True)
class Memory:
    """The GPU budget (the caching allocator's cap), what is allocated before
    the request (weights, framework buffers) and the allocator's slack
    (rounding and fragmentation between allocated and reserved)."""

    budget_bytes: int
    weights_bytes: int
    slack_bytes: int = 0


def schedule(prompt: int, new: int, chunk: int | None, *,
             last_token_apart: bool = False) -> tuple[list[int], int]:
    """Forward lengths of ``generate`` and how many come before the first
    token. ``chunk=None`` prefills the prompt at once. Transformers 4.5x
    (``last_token_apart``) prefills all but the last prompt token in chunks
    and runs that token alone; Transformers 5 chunks the whole prompt."""
    if prompt < 1 or new < 1:
        raise ValueError("prompt and new must be positive")
    if chunk is None:
        prefill = [prompt]
    elif last_token_apart:
        prefill = (chunks(prompt - 1, chunk) if prompt > 1 else []) + [1]
    else:
        prefill = chunks(prompt, chunk)
    return prefill + [1] * (new - 1), len(prefill)


# -------------------------------------------------------------- simulation


@dataclass(frozen=True)
class Timeline:
    """A simulated request: every token's completion time from the start,
    the waits of the streaming updates (ready - demand) and the bytes."""

    token_seconds: tuple[float, ...]
    wait_prefill: float
    wait_decode: float
    h2d_bytes: int
    d2h_bytes: int
    compute_seconds: float

    @property
    def ttft(self) -> float:
        return self.token_seconds[0]

    @property
    def e2e(self) -> float:
        return self.token_seconds[-1]

    @property
    def tpot(self) -> float | None:
        steps = len(self.token_seconds) - 1
        return (self.e2e - self.ttft) / steps if steps else None


def simulate(geometry: Geometry, lengths: Sequence[int], prefill: int, resident: Iterable[int],
             compute: Compute, link: Link) -> Timeline:
    """Replay B3's schedule (see the module docstring) for explicit forward
    ``lengths``, the first ``prefill`` of which precede the first token."""
    if not 0 < prefill <= len(lengths):
        raise ValueError("need 0 < prefill <= len(lengths)")
    layers, q, block = geometry.layers, geometry.bytes_per_token, geometry.block_tokens
    held = frozenset(resident)
    streaming = [layer for layer in range(layers) if layer not in held]

    def blocks_touched(start: int, tokens: int) -> int:
        return (start + tokens - 1) // block - start // block + 1 if tokens else 0

    # every streaming update in order: (forward, layer, history before that forward)
    updates: list[tuple[int, int, int]] = []
    history = 0
    for forward, size in enumerate(lengths):
        updates.extend((forward, layer, history) for layer in streaming)
        history += size

    clock = 0.0
    free = [0.0, 0.0]  # when the H2D and D2H channels are next free (one channel if not duplex)
    h2d, d2h = 0, 1 if link.duplex else 0
    slot_free = [0.0, 0.0]
    written: dict[int, float] = {}  # layer -> when its latest write-back ends
    ready: dict[int, float] = {}    # update index -> when its load ends
    h2d_bytes = d2h_bytes = 0
    waits = [0.0, 0.0]
    busy = 0.0
    tokens: list[float] = []

    def load(index: int, at: float) -> int:
        """Schedule an update's load; returns the copies the host submitted."""
        nonlocal h2d_bytes
        forward, layer, past = updates[index]
        at = max(at, written.get(layer, 0.0) if forward > 0 else 0.0)  # its CPU copy must be complete
        if past == 0:
            ready[index] = at
            return 0
        copies = geometry.blocks(past)
        start = max(at, free[h2d], slot_free[index % 2])
        free[h2d] = start + past * q / link.h2d_bytes_per_s + copies * link.seconds_per_transfer
        ready[index] = max(free[h2d], at + copies * link.submit_seconds)
        h2d_bytes += past * q
        return copies

    index = 0
    history = 0
    for forward, size in enumerate(lengths):
        length = history + size
        decode = forward >= prefill
        for layer in range(layers):
            if layer in held:
                if index < len(updates) and index not in ready:
                    # a resident layer's update prefetches the next streaming layer
                    clock += load(index, clock) * link.submit_seconds
                step = compute.layer(size, length)
                clock += step
                busy += step
                continue
            demand = clock
            if index not in ready:
                load(index, demand)
            start = max(demand, ready.pop(index))
            waits[decode] += start - demand
            appended = blocks_touched(history, size)
            host = start + appended * link.submit_seconds  # the host submits the write-backs first
            write = max(host, free[d2h])  # the new tokens, once appended and submitted
            free[d2h] = write + size * q / link.d2h_bytes_per_s + appended * link.seconds_per_transfer
            d2h_bytes += size * q
            written[layer] = free[d2h]
            if index + 1 < len(updates):
                host += load(index + 1, host) * link.submit_seconds  # prefetch into the other slot
            step = compute.layer(size, length)
            clock = host + step
            busy += step
            slot_free[index % 2] = max(clock, written[layer])
            index += 1
        clock += compute.decode_overhead if decode else compute.prefill_overhead
        history = length
        if forward >= prefill - 1:
            tokens.append(clock)
    return Timeline(tuple(tokens), waits[0], waits[1], h2d_bytes, d2h_bytes, busy)


# ---------------------------------------------------------------- decision


@dataclass(frozen=True)
class Choice:
    """One candidate: its plan, simulated timeline and predicted GPU peak."""

    chunk: int | None
    plan: Plan
    timeline: Timeline
    gpu_bytes: int       # weights + workspace peak + buffers + gather copies + slack: the allocated peak
    workspace_bytes: int

    @property
    def resident(self) -> tuple[int, ...]:
        return self.plan.resident


def candidate_chunks(prompt: int, smallest: int = 512) -> list[int | None]:
    """Powers of two from ``smallest`` below ``prompt``, then the whole prompt."""
    sizes: list[int | None] = []
    size = smallest
    while size < prompt:
        sizes.append(size)
        size *= 2
    return sizes + [None]


def evaluate(geometry: Geometry, prompt: int, new: int, chunk: int | None, resident: Iterable[int],
             memory: Memory, workspace: Workspace, compute: Compute, link: Link, *,
             last_token_apart: bool = False) -> Choice:
    """Predict one fixed configuration (baselines, the oracle grid)."""
    lengths, prefill = schedule(prompt, new, chunk, last_token_apart=last_token_apart)
    plan = layout(geometry, prompt, new, chunk or prompt, resident)
    timeline = simulate(geometry, lengths, prefill, plan.resident, compute, link)
    peak = workspace.peak(lengths)
    gpu = memory.weights_bytes + peak + plan.gpu_bytes + memory.slack_bytes
    return Choice(chunk, plan, timeline, gpu, peak)


def most_resident(geometry: Geometry, prompt: int, new: int, room: int) -> int | None:
    """The most resident layers whose slots and region fit ``room`` bytes
    (gather copies excluded), or ``None`` if not even two slots fit."""
    for count in range(geometry.layers, -1, -1):
        slot, region = cache_bytes(geometry, prompt, new, count)
        if 2 * slot + region <= room:
            return count
    return None


def decide(geometry: Geometry, prompt: int, new: int, memory: Memory, workspace: Workspace,
           compute: Compute, link: Link, *, chunk_sizes: Sequence[int | None] | None = None,
           objective: str = "e2e", tpot_limit: float | None = None,
           last_token_apart: bool = False) -> tuple[Choice, list[Choice]]:
    """The adaptive choice and every feasible candidate (one per chunk size,
    each with the most resident layers it leaves room for, spread evenly).

    ``objective``: ``"e2e"`` (end-to-end time) or ``"ttft"``; with
    ``tpot_limit`` only candidates whose simulated TPOT stays within it.
    Ties go to the larger chunk. Raises ``ValueError`` if nothing fits."""
    if objective not in ("e2e", "ttft"):
        raise ValueError("objective must be 'e2e' or 'ttft'")
    gather = gather_bytes(geometry, prompt, new)
    candidates: list[Choice] = []
    for chunk in chunk_sizes if chunk_sizes is not None else candidate_chunks(prompt):
        lengths, _ = schedule(prompt, new, chunk, last_token_apart=last_token_apart)
        room = (memory.budget_bytes - memory.weights_bytes - memory.slack_bytes - workspace.peak(lengths)
                - gather)
        count = most_resident(geometry, prompt, new, room)
        if count is None:
            continue
        choice = evaluate(geometry, prompt, new, chunk, spread(geometry.layers, count), memory, workspace,
                          compute, link, last_token_apart=last_token_apart)
        tpot = choice.timeline.tpot
        if tpot_limit is not None and tpot is not None and tpot > tpot_limit:
            continue
        candidates.append(choice)
    if not candidates:
        raise ValueError("no chunk size leaves room for two slots and the gather copies under the budget "
                         "(beyond the first version's range), or none meets the TPOT limit")

    def key(choice: Choice) -> tuple[float, int]:
        cost = choice.timeline.e2e if objective == "e2e" else choice.timeline.ttft
        return cost, -(choice.chunk or prompt)

    return min(candidates, key=key), candidates


# ------------------------------------------------------------- calibration


def least_squares(rows: Sequence[Sequence[float]], targets: Sequence[float],
                  weights: Sequence[float] | None = None) -> list[float]:
    """Weighted linear least squares by the normal equations (few unknowns)."""
    if not rows or len(rows) != len(targets):
        raise ValueError("need as many rows as targets, at least one")
    size = len(rows[0])
    weights = weights or [1.0] * len(rows)
    matrix = [[sum(w * r[i] * r[j] for r, w in zip(rows, weights)) for j in range(size)] for i in range(size)]
    vector = [sum(w * r[i] * t for r, t, w in zip(rows, targets, weights)) for i in range(size)]
    for i in range(size):  # Gaussian elimination, partial pivoting
        pivot = max(range(i, size), key=lambda k: abs(matrix[k][i]))
        if abs(matrix[pivot][i]) < 1e-300:
            raise ValueError("calibration points do not determine the model (add other chunk sizes or lengths)")
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        vector[i], vector[pivot] = vector[pivot], vector[i]
        for k in range(i + 1, size):
            factor = matrix[k][i] / matrix[i][i]
            for j in range(i, size):
                matrix[k][j] -= factor * matrix[i][j]
            vector[k] -= factor * vector[i]
    solution = [0.0] * size
    for i in reversed(range(size)):
        solution[i] = (vector[i] - sum(matrix[i][j] * solution[j] for j in range(i + 1, size))) / matrix[i][i]
    return solution


def _scaled(rows: list[list[float]]) -> tuple[list[list[float]], list[float]]:
    """Column scaling keeps the normal equations well conditioned."""
    scales = [max(abs(r[i]) for r in rows) or 1.0 for i in range(len(rows[0]))]
    return [[v / s for v, s in zip(r, scales)] for r in rows], scales


def fit_workspace(points: Iterable[tuple[int, int, float]], *, minimum_margin: int = 256 << 20) -> Workspace:
    """Fit ``A(C, S)`` to (chunk, length, bytes) points; the margin is the
    largest underestimate on them, and at least ``minimum_margin``."""
    data = list(points)
    rows, scales = _scaled([[1.0, c, s, c * s] for c, s, _ in data])
    coef = [v / s for v, s in zip(least_squares(rows, [b for _, _, b in data]), scales)]
    model = Workspace(coef[0], coef[1], coef[2], coef[3])
    under = max((b - model.bytes(c, s) for c, s, b in data), default=0)
    return replace(model, margin=max(minimum_margin, math.ceil(under)))


def fit_compute(points: Iterable[tuple[int, int, float]], *, prefill_overhead: float = 0.0,
                decode_overhead: float = 0.0) -> Compute:
    """Fit one layer's time to (chunk, length, seconds) points, minimizing
    relative errors (short and long forwards count alike)."""
    data = list(points)
    rows, scales = _scaled([[1.0, c, attention_pairs(c, s), s] for c, s, _ in data])
    weights = [1.0 / max(t, 1e-9) ** 2 for _, _, t in data]
    coef = [v / s for v, s in zip(least_squares(rows, [t for _, _, t in data], weights), scales)]
    return Compute(coef[0], coef[1], coef[2], prefill_overhead=prefill_overhead, decode_overhead=decode_overhead,
                   b3=coef[3])


def relative_errors(model: Callable[[int, int], float], points: Iterable[tuple[int, int, float]]) -> dict[str, float]:
    """Mean and worst ``model / measured - 1`` over (chunk, length, value) points."""
    errors = [model(c, s) / v - 1 for c, s, v in points if v]
    if not errors:
        return {}
    return dict(mean_abs=sum(abs(e) for e in errors) / len(errors), worst=max(errors, key=abs))


@dataclass(frozen=True)
class Calibration:
    """Everything ``decide`` needs from measurements, with what it came from."""

    geometry: Geometry
    weights_bytes: int
    slack_bytes: int
    workspace: Workspace
    compute: Compute
    link: Link
    last_token_apart: bool
    sources: dict[str, Any] = field(default_factory=dict)

    def memory(self, budget_bytes: int) -> Memory:
        return Memory(budget_bytes, self.weights_bytes, self.slack_bytes)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Calibration:
        return cls(Geometry(**data["geometry"]), data["weights_bytes"], data["slack_bytes"],
                   Workspace(**data["workspace"]), Compute(**data["compute"]), Link(**data["link"]),
                   data["last_token_apart"], dict(data.get("sources", {})))


DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}
# Contiguous room kept for the largest attention mask, in masks (Workspace):
# on the r3 and r4 B2/B3 runs (106 points) any factor in (1.20, 1.38] leaves
# no OOM predicted to fit and no new run predicted not to; below it r4's one
# false fit (16K, C = 8192, a 256 MiB mask) stays, above it 32K at C = 4096
# with 4 resident layers, which ran, would be refused
# (docs/B3_JOINT_OPTIMIZATION.md 4.11).
FRAGMENTATION = 1.25

SPILL_BYTES = 256 << 20  # shared memory beyond the page-locked host memory above which a run spilled
POOL_SLAB = 64 << 20     # the bench's CPU pool slab on CUDA


def locked_bytes(run: Mapping[str, Any]) -> int:
    """Page-locked host memory of a run: WDDM counts it in the process's
    shared usage. ``host_locked_bytes`` when the bench recorded it; for
    older results, the tiered cache's CPU pool rounded up to a power of two
    (PyTorch's caching host allocator) and nothing for the other methods."""
    if run.get("host_locked_bytes") is not None:
        return int(run["host_locked_bytes"])
    info = run.get("layout") or {}
    if not info.get("slot_bytes"):
        return 0
    pool = host_bytes(Geometry(1, info["bytes_per_token"], info["block_bytes"] // info["bytes_per_token"]),
                      info["streaming_layers"], info["slot_bytes"], POOL_SLAB)
    return 1 << (pool - 1).bit_length()


def spilled(record: Mapping[str, Any]) -> bool:
    """Whether a result row or run used more than ``SPILL_BYTES`` of shared
    memory beyond its page-locked host memory (``shared_usage_bytes_peak``,
    recorded on Windows by the device's sampler; absent elsewhere). Under
    WDDM that excess is device memory that fell back to system memory."""
    shared = record.get("shared_usage_bytes_peak")
    if not shared:
        return False
    runs = record.get("runs")
    locked = max((locked_bytes(r) for r in runs), default=0) if runs is not None else locked_bytes(record)
    return shared - locked > SPILL_BYTES


def expand_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows as ``b3_bench.py`` writes them, also from a compact relay: a
    layout's run-length ``forwards_rle`` ([[length, count], ...]) becomes
    ``forwards``, and repeats sent without a layout (the same point, so the
    same layout) take the first run's. The input is not changed."""
    out = []
    for row in rows:
        row = dict(row)
        runs, layout_seen = [], None
        for run in row.get("runs") or []:
            run = dict(run)
            info = run.get("layout")
            if info is not None and "forwards" not in info and "forwards_rle" in info:
                info = dict(info)
                info["forwards"] = [length for length, count in info.pop("forwards_rle") for _ in range(count)]
                run["layout"] = info
            if info is None and layout_seen is not None:
                run["layout"] = layout_seen
            layout_seen = run.get("layout") or layout_seen
            runs.append(run)
        if "runs" in row:
            row["runs"] = runs
        out.append(row)
    return out


def _ok_runs(rows: Iterable[Mapping[str, Any]], keep: Callable[[Mapping[str, Any]], bool]
             ) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    return [(row["point"], run) for row in rows
            if row.get("outcome") == "ok" and keep(row["point"]) and not spilled(row)
            for run in row["runs"] if not spilled(run)]


def link_from(rows: Sequence[Mapping[str, Any]], block_bytes: int, *, duplex: bool | None = None) -> Link:
    """Bandwidths of ``b3_bench.py link`` at the size closest to a block.
    ``duplex=None`` decides from the concurrent measurement: full duplex if
    both directions together move at least 1.5 times one direction alone."""
    best = min(rows, key=lambda r: abs(math.log(r["bytes"] / block_bytes)))
    if duplex is None:
        both = best.get("duplex_bytes_per_s")
        duplex = both is None or both >= 1.5 * max(best["h2d_bytes_per_s"], best["d2h_bytes_per_s"])
    return Link(best["h2d_bytes_per_s"], best["d2h_bytes_per_s"], duplex=duplex)


def forward_times(run: Mapping[str, Any]) -> list[tuple[int, int, int, float]]:
    """``(chunk, history, layers, seconds)`` per forward, from per-call rows
    or per-forward sums."""
    if run.get("layer_calls"):
        out: list[tuple[int, int, int, float]] = []
        for call in run["layer_calls"]:
            if out and out[-1][:2] == (call["chunk"], call["history"]):
                chunk, history, layers, seconds = out[-1]
                out[-1] = (chunk, history, layers + 1, seconds + call["seconds"])
            else:
                out.append((call["chunk"], call["history"], 1, call["seconds"]))
        return out
    return [(f["chunk"], f["history"], f["layers"], f["seconds"]) for f in run.get("layer_forwards") or []]


def calibrate(rows: Iterable[Mapping[str, Any]], link: Link, *, fragmentation: float | None = None,
              transfer_costs: Sequence[float] = (
        0.0, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4), submit_costs: Sequence[float] = (
        0.0, 1e-5, 2e-5, 5e-5, 1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4)) -> Calibration:
    """Fit the models to calibration results of one model, device and
    software stack (see the module docstring). ``link`` gives bandwidths;
    the per-copy channel and host costs are the pair from ``transfer_costs``
    x ``submit_costs`` whose simulation best matches the B2 runs' TTFT and
    TPOT (both: a channel cost hides under compute in long prefill forwards,
    while host cost shows in decode, where each step re-submits every
    streamed block)."""
    rows = expand_rows(rows)
    conditions = set()
    for row in rows:
        point = row["point"]
        if row.get("outcome") != "ok" or point["method"] not in ("B2", "B3"):
            continue
        env = row.get("env") or {}
        conditions.add((env.get("gpu"), env.get("torch"), env.get("transformers"), env.get("cuda"),
                        point.get("model"), point.get("revision"), point.get("dtype", "bfloat16"),
                        point.get("attn", "sdpa"), point.get("sdpa_backend", "auto"), point.get("block_tokens"),
                        point.get("single_gather", False)))
    if len(conditions) > 1:
        raise ValueError("cannot fit different devices, software stacks, models, dtypes, kernels, block sizes or gather modes together")
    fields = ("gpu", "torch", "transformers", "cuda", "model", "revision", "dtype", "attn", "sdpa_backend", "block_tokens", "single_gather")
    measured = dict(zip(fields, next(iter(conditions), ())))
    if fragmentation is None:
        # Preserve historical 5060 Ti fits (older fixtures have no device metadata).
        gpu = measured.get("gpu")
        legacy = gpu is None or gpu == "NVIDIA GeForce RTX 5060 Ti"
        fragmentation = FRAGMENTATION if legacy else 0.0
        fragmentation_source = "legacy_r4" if legacy else "no_device_measurement"
    else:
        if not math.isfinite(fragmentation) or fragmentation < 0:
            raise ValueError("fragmentation must be finite and nonnegative")
        fragmentation_source = "explicit"
    allres = [(p, r) for p, r in _ok_runs(rows, lambda p: p["method"] == "B3")
              if r["layout"]["streaming_layers"] == 0]
    if not allres:
        raise ValueError("calibration needs B3 runs with every layer resident")
    first = allres[0][1]["layout"]
    layers = len(first["resident"])
    geometry = Geometry(layers, first["bytes_per_token"], allres[0][0]["block_tokens"],
                        single_gather=allres[0][0].get("single_gather", False))
    last_token_apart = False  # which schedule generate ran: Transformers 4.5x or 5
    for point, run in allres:
        observed = (list(run["layout"]["forwards"]), run["layout"]["prefill_forwards"])
        apart = schedule(point["prompt"], point["new"], point["chunk"], last_token_apart=True)
        if observed == apart and apart != schedule(point["prompt"], point["new"], point["chunk"]):
            last_token_apart = True
    weights = int(statistics.median(r["base_allocated_bytes"] for _, r in allres))
    # The caching allocator's free cached memory (reserved - allocated) is not
    # charged: under the cap it frees cached blocks and retries before raising
    # OOM, so the bound is the allocated peak; fragmentation that cannot be
    # freed is left to the workspace margin. Charging the largest observed gap
    # (953 MiB in r4) predicted 14 of 60 measured points that ran as not
    # fitting; charging none predicted no point that ran out of memory as
    # fitting (docs/B3_JOINT_OPTIMIZATION.md 4.10).
    slack = 0
    cached = max(r["peak_reserved_bytes"] - r["peak_allocated_bytes"] for _, r in allres)
    space = []
    times: dict[tuple[int, int], list[float]] = {}
    prefill_over, decode_over = [], []
    for point, run in allres:
        info = run["layout"]
        widest_at, history = (0, 0), 0
        for size in info["forwards"]:  # the peak comes from the forward with the most query x key pairs
            history += size
            if size * history > widest_at[0] * widest_at[1]:
                widest_at = (size, history)
        space.append((*widest_at, run["peak_allocated_bytes"] - run["base_allocated_bytes"] - info["buffer_bytes"]
                      - info["gather_bytes"]))
        forwards = forward_times(run)
        for chunk, history, count, seconds in forwards:
            times.setdefault((chunk, history + chunk), []).append(seconds / count)
        if forwards:
            prefill_calls = sum(f[3] for f in forwards[: info["prefill_forwards"]])
            decode_calls = sum(f[3] for f in forwards[info["prefill_forwards"]:])
            prefill_over.append((run["ttft_seconds"] - prefill_calls) / info["prefill_forwards"])
            steps = len(info["forwards"]) - info["prefill_forwards"]
            if steps:
                decode_over.append((run["decode_seconds"] - decode_calls) / steps)
    dtypes = {point.get("dtype", "bfloat16") for point, _ in allres}
    if len(dtypes) != 1 or next(iter(dtypes)) not in DTYPE_BYTES:
        raise ValueError(f"calibration runs need one known dtype, got {sorted(map(str, dtypes))}")
    workspace = replace(fit_workspace(space), mask_bytes=DTYPE_BYTES[dtypes.pop()], fragmentation=fragmentation)
    layer_points = [(c, s, statistics.median(v)) for (c, s), v in times.items()]
    compute = fit_compute(layer_points,
                          prefill_overhead=max(0.0, statistics.median(prefill_over)) if prefill_over else 0.0,
                          decode_overhead=max(0.0, statistics.median(decode_over)) if decode_over else 0.0)
    streamed = _ok_runs(rows, lambda p: p["method"] == "B2")
    fitted = replace(link, seconds_per_transfer=0.0, submit_seconds=0.0)
    streaming_errors: dict[str, float] = {}
    if streamed:
        def errors(candidate: Link) -> dict[str, list[float]]:
            out: dict[str, list[float]] = {"ttft": [], "tpot": []}
            for _, run in streamed:
                info = run["layout"]
                timeline = simulate(geometry, info["forwards"], info["prefill_forwards"], (), compute, candidate)
                out["ttft"].append(timeline.ttft / run["ttft_seconds"] - 1)
                if timeline.tpot and run.get("tpot_seconds"):
                    out["tpot"].append(timeline.tpot / run["tpot_seconds"] - 1)
            return out

        def loss(candidate: Link) -> float:
            return sum(e * e for values in errors(candidate).values() for e in values)

        fitted = min((replace(link, seconds_per_transfer=c, submit_seconds=h)
                      for c in transfer_costs for h in submit_costs), key=loss)
        streaming_errors = {name: sum(abs(e) for e in values) / len(values)
                            for name, values in errors(fitted).items() if values}
    return Calibration(geometry, weights, slack, workspace, compute, fitted,
                       last_token_apart, dict(conditions=measured, fragmentation_source=fragmentation_source,
                                              resident_runs=len(allres), streaming_runs=len(streamed),
                                              workspace_points=len(space), compute_points=len(times),
                                              streaming_errors=streaming_errors, cached_bytes_max=cached,
                                              compute_errors=relative_errors(compute.layer, layer_points),
                                              workspace_errors=relative_errors(
                                                  lambda c, n: workspace.bytes(c, n) - workspace.margin, space)))


# -------------------------------------------------------------- evaluation


def bytes_choice(calibration: Calibration, prompt: int, new: int, budget_bytes: int,
                 chunk_sizes: Sequence[int | None]) -> Plan:
    """B3-J: ``residency.choose`` (fewest bytes moved) with the cache budget
    each chunk size leaves under the same memory model."""
    from .residency import choose

    memory = calibration.memory(budget_bytes)
    budgets = {}
    for chunk in chunk_sizes:
        lengths, _ = schedule(prompt, new, chunk, last_token_apart=calibration.last_token_apart)
        budgets[chunk or prompt] = (memory.budget_bytes - memory.weights_bytes - memory.slack_bytes
                                    - calibration.workspace.peak(lengths))
    return choose(calibration.geometry, prompt, new, budgets)


def evaluation_points(calibration: Calibration, prompt: int, new: int, budget_bytes: int, *,
                      chunk_sizes: Sequence[int | None] | None = None, objective: str = "e2e") -> list[dict[str, Any]]:
    """The measurement points of docs/B3_JOINT_OPTIMIZATION.md section 4.4 for
    one (prompt, budget): the oracle grid, B3 at every chunk size that fits
    with ``{0, L/4, L/2, 3L/4}`` resident layers (those that fit) and the
    most that fit (which contains B3-C's and B3-R's options), labelled with
    the adaptive choice for ``objective`` and the bytes-only choice (a point of its own when it
    is off the grid); the placement ablation (the adaptive ``r`` and ``C``
    with the first and the last ``r`` layers); and native and HF offloaded
    with every chunk size."""
    sizes = list(chunk_sizes) if chunk_sizes is not None else candidate_chunks(prompt)
    memory = calibration.memory(budget_bytes)
    model = calibration.geometry
    layers = model.layers
    best, candidates = decide(model, prompt, new, memory, calibration.workspace, calibration.compute,
                              calibration.link, chunk_sizes=sizes, objective=objective,
                              last_token_apart=calibration.last_token_apart)
    try:
        frugal: Plan | None = bytes_choice(calibration, prompt, new, budget_bytes, sizes)
    except ValueError:
        frugal = None
    points: list[dict[str, Any]] = []

    def add(chunk: int | None, resident: tuple[int, ...], labels: list[str]) -> None:
        if frugal is not None and (chunk or prompt) == frugal.chunk and resident == tuple(frugal.resident):
            labels.append("bytes")
        predicted = evaluate(model, prompt, new, chunk, resident, memory, calibration.workspace,
                             calibration.compute, calibration.link, last_token_apart=calibration.last_token_apart)
        points.append(dict(method="B3", prompt=prompt, new=new, chunk=chunk, single_gather=model.single_gather,
                           resident=",".join(map(str, resident)), budget_bytes=budget_bytes,
                           label="+".join(labels), predicted_e2e=predicted.timeline.e2e,
                           predicted_ttft=predicted.timeline.ttft, predicted_tpot=predicted.timeline.tpot,
                           predicted_gpu_bytes=predicted.gpu_bytes))

    for choice in candidates:
        top = len(choice.resident)
        for count in sorted({c for c in (0, layers // 4, layers // 2, 3 * layers // 4) if c <= top} | {top}):
            resident = spread(layers, count)
            labels = ["grid"]
            if choice.chunk == best.chunk and resident == best.resident:
                labels.append("adaptive")
            add(choice.chunk, resident, labels)
    if frugal is not None and not any("bytes" in point["label"] for point in points):
        add(None if frugal.chunk == prompt else frugal.chunk, tuple(frugal.resident), [])
    count = len(best.resident)
    if 0 < count < layers:
        add(best.chunk, tuple(range(count)), ["placement-first"])
        add(best.chunk, tuple(range(layers - count, layers)), ["placement-last"])
    for method in ("native", "offloaded"):
        for chunk in sizes:
            points.append(dict(method=method, prompt=prompt, new=new, chunk=chunk, resident="",
                               budget_bytes=budget_bytes, label=method))
    return points
