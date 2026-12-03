"""Mode B's tiered KV cache for Transformers v5.24.1 (ARCHITECTURE section 4.4).

``TieredCache`` is a ``transformers.cache_utils.Cache`` whose layers keep the
full KV in a CPU master copy managed by the unified allocator
(``proj21_core.allocator``) and bring layers into GPU layer slots
(``LayerSlotBackend``) when the model's attention asks for them. The copies
themselves are planned and accounted by ``transfer.TransferEngine``:

* B0: every ``update`` loads the layer's blocks CPU -> GPU, appends the new
  tokens in the slot, hands attention the layer's keys and values, then
  writes the whole layer back GPU -> CPU and frees the slot. The correctness
  reference for every later level.
* B1: the same, but the write-back copies only what the CPU copy lacks: the
  new tokens of a partly filled block (an incremental ``submit_writeback``)
  and blocks created in this step. Unchanged blocks are simply dropped from
  the slot. Must match B0 bit for bit.
* B2: B1's write-back on two slots with asynchronous copies. While a layer is
  computed in one slot, the next layer (in call order, the last one wrapping
  to layer 0 for the next forward) is prefetched into the other, and
  write-backs run without being waited for. ``update`` waits only for the
  layer's own loads. Needs a ``LayerSlotBackend`` with two slots, each able
  to hold one layer, normally asynchronous. Must match B0 bit for bit.
* B3: B2 plus a set of resident layers (``resident``) whose KV stays in the
  slot backend's resident region and nowhere else, like ``DynamicCache``:
  no loads, no write-backs, no CPU copy. The other layers stream as in B2,
  and prefetch skips resident layers, so a resident layer's compute also
  hides the next streaming layer's load. ``residency.choose`` picks the set
  and the prefill chunk size for a GPU budget. With the same chunking B3 must
  match B0 bit for bit; a different chunk size is checked with the second
  tier of DEVELOPMENT.md section 5.2.

Storage layout. A block holds ``block_tokens`` tokens of one layer, token
major: each token's bytes are its keys then its values, each laid out
``[batch, kv_heads, head_dim]`` in the KV dtype. Token-major is what makes
appends and incremental write-backs contiguous byte ranges. Attention gets
what the stock ``DynamicCache`` gives it: contiguous ``[batch, kv_heads,
seq, head_dim]`` tensors on the compute device, built from the slot with one
device-side gather per layer (DEVELOPMENT.md section 5.1: a changed layout must
be verified numerically; see ``tests/integration/hf``). The returned tensors
never alias slot memory, so the gather is the slot's last reader.

Ownership. Each block holds one allocator reference owned by its layer;
``release()`` (or ``reset()``) drops them and the allocator frees the space.
In B0/B1 the slot holds a layer only during its ``update``. In B2 a slot may
also hold the prefetched next layer and blocks still being written back;
``flush()`` waits for every copy and empties the slots (B3's resident region
keeps its layers), and ``master()`` waits for the layer's write-backs before
reading the CPU copy (a resident layer's copy is read from the GPU).

Cost accounting. Every ``update`` adds its host time to the layer's
``LayerStats.host_seconds`` and the part blocked on the device to
``blocked_seconds``. With ``profile=True`` on CUDA it also records events on
the compute stream around the two stretches where the GPU can only wait for
the host: from entry until the layer's loads are ready (submission, metadata
and the wait), and from the gathered KV until ``update`` returns (write-back
and prefetch submission). The elapsed time between each pair is compute
stream idle time caused by the cache; ``stats()`` resolves it into
``stall_seconds``. Four events per layer and forward: off by default.

Heat and cold blocks (optional, ``tiering.py``). With ``tiering=`` a
``HotnessTiering`` sees every ``update`` (which blocks attention read, which
tokens were written, counted in forwards) and, when the allocator also has an
SSD tier, keeps the warm blocks' master copy in the CPU tier and moves the
cold ones to the SSD (levels B1-B3; B0 rewrites every layer to the CPU and is
kept as the plain reference). A cold block is staged back to the CPU for its
load and dropped from the CPU after the update. Without ``tiering`` the cost
is one attribute check per ``update``.

Errors. A ``TieredCacheError`` (a tier ran out of space, a transfer failed)
leaves the cache unusable: every transfer already submitted is waited for, so
nothing is in flight, but a layer may be half updated (in B0 a block whose
CPU copy was dropped for the rewrite may exist only in the slot). The only
valid next call is ``release()``, which frees everything.

Scope (first version, DEVELOPMENT.md section 2): one request, full-attention
dense GQA layers, greedy or sampling without beams. Sliding windows, beam
reordering and cropping are refused rather than approximated.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable, Iterable
import weakref

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from proj21_core.allocator import Allocator
from proj21_core.identity import BlockHandle, Namespace
from proj21_core.tiers import Tier, default_clock

from .layer_slots import LayerSlotBackend
from .single_gather import gather_kv
from .transfer import LayerStats, TieredCacheError, TransferEngine, TransferRecord

if TYPE_CHECKING:
    from .demand import DemandMeter
    from .tiering import HotnessTiering

__all__ = ["LEVELS", "LayerStats", "TieredCache", "TieredCacheError", "TieredLayer", "TransferRecord",
           "build_allocator"]

LEVELS = ("B0", "B1", "B2", "B3")
ASYNC_LEVELS = ("B2", "B3")


class TieredLayer(CacheLayerMixin):
    """One decoder layer: CPU master blocks plus a GPU slot during ``update``."""

    is_compileable = False
    is_croppable = False
    is_sliding = False

    def __init__(self, cache: TieredCache, layer_index: int) -> None:
        super().__init__()
        self._cache = weakref.ref(cache)  # no cycle: the cache frees its slots and pool when dropped
        self.layer_index = layer_index
        self.blocks: list[BlockHandle] = []
        self.length = 0
        self.stats = LayerStats()
        self.namespace: Namespace | None = None
        self.shape: tuple[int, int, int] | None = None  # batch, kv_heads, head_dim
        self.dtype: torch.dtype | None = None

    @property
    def cache(self) -> TieredCache:
        cache = self._cache()
        if cache is None:
            raise ReferenceError(f"the TieredCache of layer {self.layer_index} no longer exists")
        return cache

    # ------------------------------------------------------- HF layer contract

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape != value_states.shape or key_states.dtype != value_states.dtype:
            raise ValueError("keys and values must have the same shape and dtype")
        batch, heads, _, head_dim = key_states.shape
        self.shape = (int(batch), int(heads), int(head_dim))
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.namespace = self.cache.namespace_for(self.layer_index, self.dtype, self.shape)
        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args: Any,
               **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self.cache
        begin, blocked = time.perf_counter(), cache.engine.blocked
        tiering = cache.tiering
        meter = cache.demand_meter
        if meter is not None:
            meter.begin(self, int(key_states.shape[-2]))
        try:
            if tiering is not None:
                result = tiering.update(self, key_states, value_states)
            else:
                result = self._update(cache, key_states, value_states)
        except BaseException:
            if meter is not None:
                meter.abort()
            raise
        if meter is not None:
            meter.finish(cache.allocator.clock())
        self.stats.host_seconds += time.perf_counter() - begin
        self.stats.blocked_seconds += cache.engine.blocked - blocked
        return result

    def update_layer(self, key_states: torch.Tensor,
                     value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``update`` without the tiering hook (the tiering calls it)."""
        return self._update(self.cache, key_states, value_states)

    def _update(self, cache: TieredCache, key_states: torch.Tensor,
                value_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert self.shape is not None
        if (key_states.shape[0], key_states.shape[1], key_states.shape[3]) != self.shape \
                or key_states.dtype != self.dtype or key_states.shape != value_states.shape:
            raise ValueError(f"layer {self.layer_index}: KV shape or dtype changed")
        if key_states.device != self.cache.slots.device:
            raise ValueError(f"layer {self.layer_index}: KV on {key_states.device}, "
                             f"slots on {self.cache.slots.device}")
        engine, index, level = cache.engine, self.layer_index, cache.level
        following = cache.next_layer(index)
        if self.resident:  # B3: the KV lives in the resident region only
            engine.resident_demand(index)
            assert cache.slots.resident_slot is not None
            self._append(key_states, value_states, cache.slots.resident_slot)
            keys, values = self._gather()
            gathered = cache._mark()
            if following is not None:  # normally already prefetched by the streaming layer before
                engine.prefetch(following, cache.tiered_layers[following].blocks, engine.last_slot)
            cache._stall(index, gathered)
            return keys, values
        entered = cache._mark()
        demand = engine.now()
        asynchronous = level in ASYNC_LEVELS
        if asynchronous:
            slot = engine.acquire(index, self.blocks, demand)
        else:
            slot = 0
            engine.load(index, self.blocks, demand)
        cache._stall(index, entered)
        self._append(key_states, value_states, slot)
        keys, values = self._gather()
        gathered = cache._mark()
        engine.write_back(index, self.blocks, level, slot=slot, wait=not asynchronous)
        if asynchronous and following is not None:
            engine.prefetch(following, cache.tiered_layers[following].blocks, slot)
        cache._stall(index, gathered)
        return keys, values

    def get_mask_sizes(self, query_length: int | torch.Tensor) -> tuple[int, int]:
        """Transformers 5 passes the query length; 4.5x passes the query's
        cache positions (one per query token)."""
        if isinstance(query_length, torch.Tensor):
            query_length = query_length.shape[0]
        return self.length + int(query_length), 0

    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return -1

    def get_max_cache_shape(self) -> int:
        """Older Transformers (4.5x) declare this abstract; unbounded, like ``get_max_length``."""
        return -1

    def reset(self) -> None:
        """Drop every block; the layer becomes empty (its geometry is kept)."""
        self.cache.engine.forget(self.layer_index)
        if self.cache.tiering is not None:
            self.cache.tiering.forget(self.layer_index)
        self.release()

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError("TieredCache supports a single sequence without beam search")

    def crop(self, tokens_to_remove: int) -> None:
        raise NotImplementedError("TieredCache cannot crop")

    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError("TieredCache does not expand batches")

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError("TieredCache does not select batch entries")

    def offload(self) -> None:
        """No-op: the CPU master copy is always complete."""

    def prefetch(self) -> None:
        """No-op: B0/B1 load in ``update``; B2 prefetches from the previous layer's ``update``."""

    # ---------------------------------------------------------- our helpers

    def release(self) -> None:
        """Drop this layer's block references; the allocator frees their space.
        Only with nothing of the layer in flight (``TieredCache.release`` and
        ``reset`` see to that)."""
        alloc = self.cache.allocator
        while self.blocks:
            alloc.release(self.blocks.pop())
        self.length = 0

    @property
    def resident(self) -> bool:
        """B3: the layer's KV stays in the resident region."""
        return self.layer_index in self.cache.resident

    @property
    def bytes_per_token(self) -> int:
        assert self.shape is not None and self.dtype is not None
        batch, heads, head_dim = self.shape
        return 2 * batch * heads * head_dim * torch.empty((), dtype=self.dtype).element_size()

    def master(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The CPU master copy as ``[batch, kv_heads, seq, head_dim]`` keys and
        values (copies, for checks), read through each block's CPU replica
        once the layer's write-backs have finished. A resident layer's only
        copy is in the resident region; it is read from there."""
        if self.resident:
            parts = []
            for handle in self.blocks:
                slot, start, end = self._slot_tokens(handle)
                parts.append(slot[: end - start].clone().cpu())
            return self._to_hf(parts, torch.device("cpu"))
        engine = self.cache.engine
        engine.settle(self.layer_index)
        if engine.ssd:  # cold blocks: read them through a staged CPU copy
            engine.stage(self.layer_index, self.blocks)
        alloc = self.cache.allocator
        parts = []
        for handle in self.blocks:
            info = alloc.info(handle)
            filled = info.token_end - info.token_start
            # settle() above waited for every write-back of this layer, so the CPU
            # replica holds all of [token_start, token_end); view() alone would not
            # notice a replica still being extended (B1 keeps the old tokens readable)
            raw = alloc.view(handle, tier=Tier.CPU, token_start=info.token_start,
                             token_end=info.token_end)
            parts.append(self._tokens(torch.frombuffer(raw, dtype=torch.uint8), filled).clone())
        if engine.ssd:
            engine.release_staged(self.layer_index)
        return self._to_hf(parts, torch.device("cpu"))

    # -------------------------------------------------------------- internals

    def _tokens(self, raw: torch.Tensor, n: int) -> torch.Tensor:
        """View ``n`` tokens of token-major bytes as ``[n, 2, batch, heads, head_dim]``."""
        assert self.shape is not None and self.dtype is not None
        return raw[: n * self.bytes_per_token].view(self.dtype).view(n, 2, *self.shape)

    def _to_hf(self, parts: list[torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.shape is not None and self.dtype is not None
        batch, heads, head_dim = self.shape
        if parts:
            tokens = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        else:
            tokens = torch.empty((0, 2, batch, heads, head_dim), dtype=self.dtype, device=device)
        # clone, not contiguous(): with one token the permuted view is already
        # contiguous and contiguous() would hand attention slot memory
        keys = tokens[:, 0].permute(1, 2, 0, 3).clone(memory_format=torch.contiguous_format)
        values = tokens[:, 1].permute(1, 2, 0, 3).clone(memory_format=torch.contiguous_format)
        return keys, values

    def _slot_tokens(self, handle: BlockHandle) -> tuple[torch.Tensor, int, int]:
        """The block's slot copy as token rows, with its token range."""
        alloc = self.cache.allocator
        [replica] = alloc.current(handle, Tier.GPU)
        raw = self.cache.slots.tensor(replica.location)  # type: ignore[arg-type]
        start, end = alloc.token_range(handle)
        return self._tokens(raw, self.cache.block_tokens), start, end

    def _append(self, keys: torch.Tensor, values: torch.Tensor, slot_index: int) -> None:
        """Write the new tokens into the slot copies, opening blocks in slot ``slot_index``."""
        alloc = self.cache.allocator
        block_tokens = self.cache.block_tokens
        total = int(keys.shape[-2])
        done = 0
        rows = torch.stack((keys, values), dim=0).permute(3, 0, 1, 2, 4)  # [n, 2, b, h, d]
        while done < total:
            if not self.blocks or self.length % block_tokens == 0:
                self._open_block(slot_index)
            handle = self.blocks[-1]
            slot, start, end = self._slot_tokens(handle)
            filled = end - start
            n = min(block_tokens - filled, total - done)
            slot[filled:filled + n].copy_(rows[done:done + n])
            alloc.append(handle, n, tier=Tier.GPU)
            done += n
            self.length += n

    def _open_block(self, slot: int) -> None:
        assert self.namespace is not None
        parent = self.blocks[-1] if self.blocks else None
        self.blocks.append(self.cache.engine.allocate(
            self.layer_index, self.namespace, slot=slot, capacity_tokens=self.cache.block_tokens,
            bytes_per_token=self.bytes_per_token, token_start=self.length, parent=parent))

    def _gather(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather independent, contiguous K and V for attention on the current stream."""
        parts = []
        for handle in self.blocks:
            slot, start, end = self._slot_tokens(handle)
            parts.append(slot[: end - start])
        if self.cache.single_gather and parts:
            return gather_kv(parts)
        return self._to_hf(parts, self.cache.slots.device)


class TieredCache(Cache):
    """Mode B cache: CPU master copy plus GPU layer slots, levels B0 to B3.

    ``allocator`` must place ``Tier.CPU`` in a core-managed CPU backend
    (``proj21_storage.cpu_backend.CpuPoolBackend``) and ``Tier.GPU`` in a
    ``LayerSlotBackend`` on the compute device (two slots for B2/B3, and a
    resident region for B3's ``resident`` layers); ``build_allocator`` makes
    one. ``record=True`` keeps a ``TransferRecord`` per transfer in
    ``records``. ``tiering`` (a ``tiering.HotnessTiering``, used by one cache
    only) adds heat monitoring and, with an SSD tier in the allocator, cold
    blocks on the SSD; it needs level B1-B3. The caller owns the cache and
    calls ``release()`` when done with it.
    """

    def __init__(self, num_layers: int, allocator: Allocator, *, level: str = "B0",
                 block_tokens: int = 16, resident: Iterable[int] = (), record: bool = False,
                 profile: bool = False, model: str = "unknown", weights_revision: str = "unknown",
                 tokenizer: str = "unknown", tiering: HotnessTiering | None = None,
                 demand_meter: DemandMeter | None = None, single_gather: bool = False) -> None:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        slots = allocator.backend(Tier.GPU)
        if not isinstance(slots, LayerSlotBackend):
            raise TypeError("the allocator's GPU tier must be a LayerSlotBackend")
        if level in ASYNC_LEVELS and slots.slot_count < 2:
            raise ValueError(f"{level} needs a LayerSlotBackend with two slots")
        self.resident = frozenset(resident)
        if self.resident and level != "B3":
            raise ValueError("resident layers need level B3")
        if not self.resident <= set(range(num_layers)):
            raise ValueError(f"resident layers {sorted(self.resident)} outside [0, {num_layers})")
        if self.resident and slots.resident_slot is None:
            raise ValueError("resident layers need a LayerSlotBackend with resident_bytes")
        allocator.backend(Tier.CPU)  # a CPU master tier is required
        self.allocator = allocator
        self.slots = slots
        self.level = level
        self.block_tokens = block_tokens
        self.single_gather = single_gather
        self.identity = (model, weights_revision, tokenizer)
        self.profile = profile and slots.device.type == "cuda"
        self._stalls: list[tuple[int, Any, Any]] = []  # layer, start event, end event
        self.tiered_layers = layers = [TieredLayer(self, i) for i in range(num_layers)]
        # the engine reaches the layers, not the cache: no reference cycle, so dropping
        # the cache frees the GPU slots and the pinned pool at once, without gc
        self.engine = TransferEngine(allocator, slots, [layer.stats for layer in layers],
                                     lambda i: layers[i].blocks, record=record)
        self.demand_meter = demand_meter
        if demand_meter is not None:
            self.engine.on_used_load = demand_meter.used_load
        self.tiering = tiering
        if tiering is not None:
            if level == "B0":
                raise ValueError("tiering needs level B1-B3 (B0 rewrites every layer to the CPU)")
            tiering.bind(self.engine, block_tokens)
        super().__init__(layers=list(self.tiered_layers), offloading=False)

    def namespace_for(self, layer: int, dtype: torch.dtype, shape: tuple[int, int, int]) -> Namespace:
        model, revision, tokenizer = self.identity
        batch, heads, head_dim = shape
        return Namespace(model, revision, tokenizer, str(dtype).removeprefix("torch."),
                         f"token-major:b{batch}:h{heads}:d{head_dim}", self.block_tokens,
                         layer=layer)

    def next_layer(self, layer: int) -> int | None:
        """The streaming layer whose ``update`` normally comes next after
        ``layer`` (B2/B3 prefetch it), wrapping to the next forward."""
        count = len(self.tiered_layers)
        for step in range(1, count):
            candidate = (layer + step) % count
            if candidate not in self.resident:
                return candidate
        return None

    @property
    def records(self) -> list[TransferRecord] | None:
        return self.engine.records

    def flush(self) -> None:
        """Wait for every transfer and empty the slots; the CPU master copy is
        then complete. Unused prefetches are dropped and counted as wasted."""
        self.engine.flush()

    def release(self) -> None:
        """Drop every block reference held by the cache; also the way out after
        a ``TieredCacheError``. Space comes back once nothing reads it."""
        self.engine.reset()
        if self.tiering is not None:
            self.tiering.forget()
        for layer in self.tiered_layers:
            layer.release()
        self.allocator.poll_completions()  # settle anything still finishing

    def stats(self) -> LayerStats:
        """The sum over layers (resolving profiled stalls first: this waits
        for the device to reach the events recorded so far)."""
        self._resolve_stalls()
        total = LayerStats()
        for layer in self.tiered_layers:
            total.add(layer.stats)
        return total


    # ------------------------------------------------------------ profiling

    def _mark(self) -> Any:
        """A timing event on the current (compute) stream, if profiling."""
        if not self.profile:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def _stall(self, layer: int, start: Any) -> None:
        """Close a stretch opened by ``_mark``: the compute stream idles from
        reaching ``start`` until the host records the end event."""
        if start is not None:
            self._stalls.append((layer, start, self._mark()))

    def _resolve_stalls(self) -> None:
        if not self._stalls:
            return
        self._stalls[-1][2].synchronize()
        for layer, start, end in self._stalls:
            self.tiered_layers[layer].stats.stall_seconds += start.elapsed_time(end) / 1e3
        self._stalls.clear()


def build_allocator(*, cpu_bytes: int, slot_bytes: int, device: str | torch.device,
                    slab_bytes: int = 2 * 1024 * 1024, pinned: bool | None = None, slots: int = 1,
                    resident_bytes: int = 0, asynchronous: bool = False, run_on_poll: bool = False,
                    alignment: int = 256, ssd_path: Any = None, ssd_bytes: int = 0,
                    ssd_options: dict[str, Any] | None = None, ssd_workers: int = 0,
                    ssd_max_inflight_bytes: int | None = None, coalesce_h2d: bool = False,
                    clock: Callable[[], float] = default_clock) -> Allocator:
    """An allocator with a CPU page pool (the master copy) and GPU layer slots.

    ``cpu_bytes`` must be a multiple of ``slab_bytes``. ``pinned`` picks the
    host arena: pinned memory when CUDA is used (default), plain memory else.
    ``slot_bytes`` is split into ``slots`` slots (B2/B3: two, asynchronous;
    see ``LayerSlotBackend`` for ``run_on_poll``); ``resident_bytes`` is B3's
    resident region. ``ssd_path`` and ``ssd_bytes`` add an SSD tier (a
    preallocated file of that size, ``proj21_storage.ssd_backend``) for cold
    blocks; see ``tiering.py``; ``ssd_options`` go to ``SsdExtentStore``
    (for example ``delete_on_close=True``). Positive ``ssd_workers`` runs file I/O on
    background workers bounded by ``ssd_max_inflight_bytes``. All parts share ``clock``.
    """
    if ssd_workers < 0 or (ssd_workers and ssd_path is None):
        raise ValueError("SSD workers require a file path and a nonnegative worker count")
    if ssd_max_inflight_bytes is not None and (not ssd_workers or ssd_max_inflight_bytes < 1):
        raise ValueError("an SSD active-byte budget requires workers and a positive size")
    from proj21_storage.cpu_backend import CpuPoolBackend

    device = torch.device(device)
    if pinned is None:
        pinned = device.type == "cuda"
    cpu = CpuPoolBackend.create(cpu_bytes, backend="pinned" if pinned else "torch",
                                slab_bytes=slab_bytes, min_class=256, clock=clock)
    gpu = LayerSlotBackend(slot_bytes, device=device, slots=slots, resident_bytes=resident_bytes,
                           asynchronous=asynchronous, run_on_poll=run_on_poll, alignment=alignment,
                           coalesce_h2d=coalesce_h2d, clock=clock)
    backends: dict[Tier, Any] = {Tier.CPU: cpu, Tier.GPU: gpu}
    if ssd_path is not None:
        from proj21_storage.ssd_backend import SsdBackend

        if ssd_bytes <= 0:
            raise ValueError("an SSD tier needs ssd_bytes > 0")
        options = dict(ssd_options or {})
        if ssd_workers:
            from proj21_storage.aio import AsyncSsdBackend

            backends[Tier.SSD] = AsyncSsdBackend.create(ssd_path, ssd_bytes, workers=ssd_workers,
                                                        max_inflight_bytes=ssd_max_inflight_bytes,
                                                        clock=clock, **options)
        else:
            backends[Tier.SSD] = SsdBackend.create(ssd_path, ssd_bytes, clock=clock, **options)
    return Allocator(backends, clock=clock)
