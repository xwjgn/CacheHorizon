"""B3: choose the resident layers and the prefill chunk size together.

RESEARCH_PLAN section 3. A B3 ``TieredCache`` keeps a set ``R`` of layers
resident on the GPU and streams the others through two layer slots (B2);
``generate(..., prefill_chunk_size=C)`` prefills ``C`` tokens per forward.
Both compete for GPU memory: every resident layer needs its whole KV on the
GPU, and a bigger ``C`` needs more activation and attention workspace. In
return each resident layer saves all of its loads and write-backs, and a
bigger ``C`` re-reads the history fewer times (EXECUTION_PLAN section 4).

``traffic`` gives the exact bytes the B3 cache moves for one request of
``prompt`` tokens prefilled in chunks of ``chunk`` and ``new`` generated
tokens: per streaming layer and update, a load of every token already
cached and a write-back of exactly the new tokens (B1's incremental rule);
nothing for a resident layer. It is exact for the cache's ``load_bytes`` and
``writeback_bytes``. On top of it, the last forward's last streaming layer
prefetches the first streaming layer for a forward that never comes: at
most one layer's KV, counted in ``wasted_prefetch_bytes``.

GPU memory of the cache, at the request's longest layer (``prompt + new - 1``
tokens): ``cache_bytes`` gives the two slots and the resident region,
rounded to blocks and the slot alignment (the buffers ``LayerSlotBackend``
allocates); ``gather_bytes`` gives the transient of every ``update``, which
hands attention a contiguous copy of the layer's whole KV: the concatenated
token rows and the key and value copies made from them by default, or only
one layer of KV when gathering directly into the final key and value tensors. Only one layer's copies are alive at a time (attention drops
them before the next layer), but at long contexts they are as big as a slot
each, so leaving them out underestimates the peak by two layers' KV.

``choose`` takes, for each candidate chunk size, the GPU bytes left for the
cache when prefilling with it (``budgets``): what the device can give minus
weights, framework buffers and the measured activation and attention
workspace peak at that chunk size and the request's full length (eager
attention's workspace grows with the history, and its GQA ``repeat_kv``
expands the keys and values to every query head), not counting any KV
storage or KV copies; the planner adds this cache's own (slots, resident
region, gather copies). DEVELOPMENT.md section 5.1 counts everything in one
peak; the caching allocator's rounding and fragmentation are not modelled,
so calibrate with ``torch.cuda.max_memory_reserved`` on a measured run.
For each candidate it keeps the most resident layers that fit, then
picks the candidate with the smallest cost: total bytes moved, or, given a
``Link``, the transfer time (optionally the prefill time under a per-token
decode limit). These estimates count transfers only, without compute or
overlap, so they rank candidates; they do not predict wall time and must be
calibrated with measured runs (RESEARCH_PLAN section 3).

Resident layers are spread evenly over the depth: in B3 the prefetch skips
resident layers, so each one lengthens the time the next streaming layer's
load can overlap with compute.

If not even two slots fit (two slots, the gather copies and the workspace
exceed the budget), the request is beyond the first version's boundary and ``choose``
raises instead of trimming history.

Standard library only; ``make_cache`` imports the cache when called.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

if TYPE_CHECKING:
    from .cache import TieredCache


@dataclass(frozen=True)
class Geometry:
    """KV geometry of one model and cache configuration."""

    layers: int
    bytes_per_token: int   # one layer, keys and values, all KV heads
    block_tokens: int
    alignment: int = 256   # LayerSlotBackend extent alignment
    single_gather: bool = False

    def __post_init__(self) -> None:
        if min(self.layers, self.bytes_per_token, self.block_tokens, self.alignment) <= 0:
            raise ValueError("geometry values must be positive")

    @property
    def block_bytes(self) -> int:
        """GPU bytes of one block reservation."""
        raw = self.block_tokens * self.bytes_per_token
        return -(-raw // self.alignment) * self.alignment

    def blocks(self, tokens: int) -> int:
        return -(-tokens // self.block_tokens)


@dataclass(frozen=True)
class Traffic:
    """Bytes a B3 cache moves for one request (all streaming layers)."""

    h2d_prefill: int
    h2d_decode: int
    d2h_prefill: int
    d2h_decode: int
    decode_steps: int
    h2d_last_step: int     # the longest decode step's load

    @property
    def h2d(self) -> int:
        return self.h2d_prefill + self.h2d_decode

    @property
    def d2h(self) -> int:
        return self.d2h_prefill + self.d2h_decode

    @property
    def total(self) -> int:
        return self.h2d + self.d2h


@dataclass(frozen=True)
class Link:
    """Measured effective bandwidths (bytes per second)."""

    h2d_bytes_per_s: float
    d2h_bytes_per_s: float


@dataclass(frozen=True)
class Plan:
    """A chosen (resident set, chunk size) and what it implies."""

    chunk: int
    resident: tuple[int, ...]
    slot_bytes: int        # each of the two slots
    resident_bytes: int
    buffer_bytes: int      # both slots plus the resident region: what the slot backend allocates
    gather_bytes: int      # the per-update transient: the gathered copy of one layer's KV
    gpu_bytes: int         # buffer_bytes + gather_bytes: the peak the cache adds
    budget: int            # what the candidate chunk size left for the cache
    traffic: Traffic
    prefill_seconds: float | None = None    # transfer-only estimates, given a Link
    step_seconds: float | None = None       # the longest decode step, transfer only


def chunks(prompt: int, chunk: int) -> list[int]:
    """Forward lengths of a chunked prefill (the last chunk may be shorter)."""
    if prompt <= 0 or chunk <= 0:
        raise ValueError("prompt and chunk must be positive")
    return [min(chunk, prompt - start) for start in range(0, prompt, chunk)]


def traffic(geometry: Geometry, prompt: int, new: int, chunk: int, resident: int) -> Traffic:
    """Exact bytes for ``prompt`` tokens prefilled in chunks of ``chunk``, then
    ``new`` generated tokens (``new - 1`` decode forwards), with ``resident``
    resident layers. Each streaming layer loads its whole history and writes
    back only the new tokens at every update. This is Transformers 5's
    schedule; ``traffic_of`` takes any other."""
    if new < 1:
        raise ValueError("new must be at least 1")
    prefill = chunks(prompt, chunk)
    return traffic_of(geometry, prefill + [1] * (new - 1), len(prefill), resident)


def traffic_of(geometry: Geometry, lengths: Sequence[int], prefill: int, resident: int) -> Traffic:
    """Exact bytes for explicit forward ``lengths``, the first ``prefill`` of
    which come before the first generated token. (Transformers 4.5x prefills
    all but the last prompt token in chunks and runs that token alone.)"""
    if not 0 < prefill <= len(lengths) or min(lengths) < 1:
        raise ValueError("need positive lengths and 0 < prefill <= len(lengths)")
    if not 0 <= resident <= geometry.layers:
        raise ValueError("resident must be within [0, layers]")
    streaming = (geometry.layers - resident) * geometry.bytes_per_token
    h2d, d2h = [0, 0], [0, 0]
    history = last = 0
    for index, size in enumerate(lengths):
        part = int(index >= prefill)
        h2d[part] += history  # the history loaded before this forward
        d2h[part] += size     # its new tokens written back
        if part:
            last = history
        history += size
    return Traffic(h2d[0] * streaming, h2d[1] * streaming, d2h[0] * streaming, d2h[1] * streaming,
                   len(lengths) - prefill, last * streaming)


def cache_bytes(geometry: Geometry, prompt: int, new: int, resident: int) -> tuple[int, int]:
    """(bytes per slot, resident region bytes) for the request's longest layer."""
    layer = geometry.blocks(prompt + new - 1) * geometry.block_bytes
    slot = layer if resident < geometry.layers else geometry.alignment  # B3 always has two slots
    return slot, resident * layer


def gather_bytes(geometry: Geometry, prompt: int, new: int) -> int:
    """Peak transient bytes of one ``update`` at the request's longest layer:
    The direct path allocates only the final K and V. The legacy estimate
    reserves space for concatenated token rows as well (conservative for one
    block). Both estimates exclude allocator rounding."""
    copies = 1 if geometry.single_gather else 2
    return copies * (prompt + new - 1) * geometry.bytes_per_token


def spread(layers: int, count: int) -> tuple[int, ...]:
    """``count`` layer indices spread evenly over ``layers``."""
    if not 0 <= count <= layers:
        raise ValueError("count must be within [0, layers]")
    return tuple(i for i in range(layers) if (i + 1) * count // layers > i * count // layers)


def choose(geometry: Geometry, prompt: int, new: int, budgets: Mapping[int, int], *,
           link: Link | None = None, step_limit: float | None = None) -> Plan:
    """The best (resident set, chunk size) among ``budgets``' chunk sizes.

    Cost: total bytes moved; with ``link``, the transfer seconds of prefill
    plus every decode step; with ``step_limit`` as well, the prefill seconds
    among plans whose longest decode step stays within the limit. Ties go to
    the larger chunk (fewer forwards), then to the smaller GPU footprint.
    """
    if step_limit is not None and link is None:
        raise ValueError("step_limit needs a link")
    best: tuple[tuple[float, int, int], Plan] | None = None
    for chunk, budget in budgets.items():
        plan = _fit(geometry, prompt, new, chunk, budget, link)
        if plan is None:
            continue
        flow = plan.traffic
        if link is None:
            cost = float(flow.total)
        elif step_limit is not None:
            assert plan.step_seconds is not None and plan.prefill_seconds is not None
            if plan.step_seconds > step_limit:
                continue
            cost = plan.prefill_seconds
        else:
            cost = flow.h2d / link.h2d_bytes_per_s + flow.d2h / link.d2h_bytes_per_s
        key = (cost, -min(chunk, prompt), plan.gpu_bytes)
        if best is None or key < best[0]:
            best = (key, plan)
    if best is None:
        raise ValueError("no candidate fits: two slots of one layer's KV plus its gather copies "
                         "exceed every budget (beyond the first version's range)")
    return best[1]


def layout(geometry: Geometry, prompt: int, new: int, chunk: int, resident: Iterable[int]) -> Plan:
    """The plan for an explicit resident set, any layers (``choose`` spreads
    them; an ablation may keep the first ones instead). Its ``budget`` is its
    own ``gpu_bytes``."""
    chosen = tuple(sorted(set(resident)))
    if not all(0 <= layer < geometry.layers for layer in chosen):
        raise ValueError(f"resident layers {chosen} outside [0, {geometry.layers})")
    slot, region = cache_bytes(geometry, prompt, new, len(chosen))
    transient = gather_bytes(geometry, prompt, new)
    buffers = 2 * slot + region
    return Plan(chunk, chosen, slot, region, buffers, transient, buffers + transient,
                buffers + transient, traffic(geometry, prompt, new, chunk, len(chosen)))


def host_bytes(geometry: Geometry, streaming: int, slot_bytes: int,
               slab_bytes: int = 2 * 1024 * 1024) -> int:
    """CPU page-pool bytes for the master copies of ``streaming`` layers of
    ``slot_bytes`` each: blocks at power-of-two size classes (the pool's
    rounding), plus one slab."""
    size_class = max(256, 1 << (geometry.block_tokens * geometry.bytes_per_token - 1).bit_length())
    blocks = streaming * (slot_bytes // geometry.block_bytes)
    return (-(-blocks * size_class // slab_bytes) + 1) * slab_bytes


def _fit(geometry: Geometry, prompt: int, new: int, chunk: int, budget: int,
         link: Link | None) -> Plan | None:
    """The plan with the most resident layers that fits ``budget``, if any."""
    transient = gather_bytes(geometry, prompt, new)
    for resident in range(geometry.layers, -1, -1):
        slot, region = cache_bytes(geometry, prompt, new, resident)
        if 2 * slot + region + transient <= budget:
            plan = layout(geometry, prompt, new, chunk, spread(geometry.layers, resident))
            prefill = step = None
            if link is not None:
                flow = plan.traffic
                prefill = flow.h2d_prefill / link.h2d_bytes_per_s + flow.d2h_prefill / link.d2h_bytes_per_s
                per_token = (geometry.layers - resident) * geometry.bytes_per_token
                step = (flow.h2d_last_step / link.h2d_bytes_per_s + per_token / link.d2h_bytes_per_s
                        if flow.decode_steps else 0.0)
            return replace(plan, budget=budget, prefill_seconds=prefill, step_seconds=step)
    return None


def make_cache(plan: Plan, geometry: Geometry, *, device: Any, cpu_bytes: int | None = None,
               slab_bytes: int = 2 * 1024 * 1024, **options: Any) -> TieredCache:
    """A B3 ``TieredCache`` laid out for ``plan``; ``options`` go to
    ``build_allocator`` (``run_on_poll``, ``pinned``, ``clock``) or the cache
    (``record``, ``model``, ...). ``cpu_bytes`` defaults to the streaming
    layers' blocks at power-of-two size classes (the CPU page pool's
    rounding), plus one slab."""
    from .cache import TieredCache, build_allocator

    if cpu_bytes is None:
        cpu_bytes = host_bytes(geometry, geometry.layers - len(plan.resident), plan.slot_bytes, slab_bytes)
    cache_keys = {"record", "profile", "model", "weights_revision", "tokenizer", "demand_meter", "tiering"}
    cache_options = {k: v for k, v in options.items() if k in cache_keys}
    alloc_options = {k: v for k, v in options.items() if k not in cache_keys}
    allocator = build_allocator(cpu_bytes=cpu_bytes, slot_bytes=2 * plan.slot_bytes, device=device,
                                slab_bytes=slab_bytes, slots=2, resident_bytes=plan.resident_bytes,
                                asynchronous=True, alignment=geometry.alignment, **alloc_options)
    return TieredCache(geometry.layers, allocator, level="B3", block_tokens=geometry.block_tokens,
                       resident=plan.resident, single_gather=geometry.single_gather, **cache_options)
