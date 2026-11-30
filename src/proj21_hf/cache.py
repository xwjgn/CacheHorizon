"""Mode B's tiered KV cache for Transformers v5.24.1 (ARCHITECTURE section 4.4).

``TieredCache`` is a ``transformers.cache_utils.Cache`` whose layers keep the
full KV in a CPU master copy managed by the unified allocator
(``proj21_core.allocator``) and bring one layer at a time into GPU layer slots
(``LayerSlotBackend``) when the model's attention asks for it:

* B0: every ``update`` loads the layer's blocks CPU -> GPU, appends the new
  tokens in the slot, hands attention the layer's keys and values, then
  writes the whole layer back GPU -> CPU and frees the slot. The correctness
  reference for every later level.
* B1: the same, but the write-back copies only what the CPU copy lacks: the
  new tokens of a partly filled block (an incremental ``submit_writeback``)
  and blocks created in this step. Unchanged blocks are simply dropped from
  the slot. Must match B0 bit for bit.

Storage layout. A block holds ``block_tokens`` tokens of one layer, token
major: each token's bytes are its keys then its values, each laid out
``[batch, kv_heads, head_dim]`` in the KV dtype. Token-major is what makes
appends and incremental write-backs contiguous byte ranges. Attention gets
what the stock ``DynamicCache`` gives it: contiguous ``[batch, kv_heads,
seq, head_dim]`` tensors on the compute device, built from the slot with one
device-side gather per layer (DEVELOPMENT.md section 5.1: a changed layout must
be verified numerically; see ``tests/integration/hf``).

Ownership. Each block holds one allocator reference owned by its layer;
``release()`` (or ``reset()``) drops them and the allocator frees the space.
The slot holds a layer only during its ``update``: B0 is synchronous, so the
returned tensors never alias slot memory and the slot can be reused by the
next layer at once.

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

from dataclasses import dataclass
from typing import Any, Iterable

import torch
from transformers.cache_utils import Cache, CacheLayerMixin

from proj21_core.allocator import Allocator
from proj21_core.identity import BlockHandle, Namespace
from proj21_core.lifecycle import Transfer, TransferState
from proj21_core.tiers import Tier

from .layer_slots import LayerSlotBackend

LEVELS = ("B0", "B1")


class TieredCacheError(RuntimeError):
    """A transfer of the tiered cache failed or a tier ran out of space."""


@dataclass
class LayerStats:
    """Bytes the layer moved, as recorded by its finished transfers."""

    loads: int = 0
    load_bytes: int = 0
    writebacks: int = 0
    writeback_bytes: int = 0


class TieredLayer(CacheLayerMixin):
    """One decoder layer: CPU master blocks plus a GPU slot during ``update``."""

    is_compileable = False
    is_croppable = False
    is_sliding = False

    def __init__(self, cache: TieredCache, layer_index: int) -> None:
        super().__init__()
        self.cache = cache
        self.layer_index = layer_index
        self.blocks: list[BlockHandle] = []
        self.length = 0
        self.stats = LayerStats()
        self.namespace: Namespace | None = None
        self.shape: tuple[int, int, int] | None = None  # batch, kv_heads, head_dim
        self.dtype: torch.dtype | None = None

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
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert self.shape is not None
        if (key_states.shape[0], key_states.shape[1], key_states.shape[3]) != self.shape \
                or key_states.dtype != self.dtype or key_states.shape != value_states.shape:
            raise ValueError(f"layer {self.layer_index}: KV shape or dtype changed")
        if key_states.device != self.cache.slots.device:
            raise ValueError(f"layer {self.layer_index}: KV on {key_states.device}, "
                             f"slots on {self.cache.slots.device}")
        self._load()
        self._append(key_states, value_states)
        keys, values = self._gather()
        self._write_back()
        return keys, values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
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
        """No-op in B0/B1: ``update`` loads the layer synchronously."""

    # ---------------------------------------------------------- our helpers

    def release(self) -> None:
        """Drop this layer's block references; the allocator frees their space."""
        alloc = self.cache.allocator
        while self.blocks:
            alloc.release(self.blocks.pop())
        self.length = 0

    @property
    def bytes_per_token(self) -> int:
        assert self.shape is not None and self.dtype is not None
        batch, heads, head_dim = self.shape
        return 2 * batch * heads * head_dim * torch.empty((), dtype=self.dtype).element_size()

    def master(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The CPU master copy as ``[batch, kv_heads, seq, head_dim]`` keys and
        values (copies, for checks), read through each block's CPU replica."""
        alloc = self.cache.allocator
        parts = []
        for handle in self.blocks:
            info = alloc.info(handle)
            filled = info.token_end - info.token_start
            raw = alloc.view(handle, tier=Tier.CPU, token_start=info.token_start,
                             token_end=info.token_end)  # the current CPU copy, or raises
            parts.append(self._tokens(torch.frombuffer(raw, dtype=torch.uint8), filled).clone())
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
        keys = tokens[:, 0].permute(1, 2, 0, 3).contiguous()
        values = tokens[:, 1].permute(1, 2, 0, 3).contiguous()
        return keys, values

    def _slot_tokens(self, handle: BlockHandle) -> tuple[torch.Tensor, int, int]:
        """The block's slot copy as token rows, with its token range."""
        info = self.cache.allocator.info(handle)
        [replica] = info.current(Tier.GPU)
        raw = self.cache.slots.tensor(replica.location)  # type: ignore[arg-type]
        capacity = self.cache.block_tokens
        return self._tokens(raw, capacity), info.token_start, info.token_end

    def _load(self) -> None:
        """Synchronous H2D of every block of the layer into the slot."""
        alloc = self.cache.allocator
        tids: list[int] = []
        for handle in self.blocks:
            tid = alloc.submit_migration(handle, to=Tier.GPU, source=Tier.CPU, move=False)
            if tid is None:
                self.cache.wait(tids, strict=False)  # leave nothing in flight
                raise TieredCacheError(f"layer {self.layer_index} does not fit in the GPU slot")
            tids.append(tid)
        for transfer in self.cache.wait(tids):
            self.stats.loads += 1
            self.stats.load_bytes += transfer.nbytes

    def _append(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Write the new tokens into the slot copies, opening blocks as needed."""
        alloc = self.cache.allocator
        block_tokens = self.cache.block_tokens
        total = int(keys.shape[-2])
        done = 0
        rows = torch.stack((keys, values), dim=0).permute(3, 0, 1, 2, 4)  # [n, 2, b, h, d]
        while done < total:
            if not self.blocks or self.length % block_tokens == 0:
                self._open_block()
            handle = self.blocks[-1]
            slot, start, end = self._slot_tokens(handle)
            filled = end - start
            n = min(block_tokens - filled, total - done)
            slot[filled:filled + n].copy_(rows[done:done + n])
            alloc.append(handle, n, tier=Tier.GPU)
            done += n
            self.length += n

    def _open_block(self) -> None:
        assert self.namespace is not None
        alloc = self.cache.allocator
        parent = self.blocks[-1] if self.blocks else None
        handle = alloc.allocate(self.namespace, tier=Tier.GPU, capacity_tokens=self.cache.block_tokens,
                                bytes_per_token=self.bytes_per_token, token_start=self.length,
                                parent=parent)
        if handle is None:
            raise TieredCacheError(f"layer {self.layer_index} does not fit in the GPU slot")
        self.blocks.append(handle)

    def _gather(self) -> tuple[torch.Tensor, torch.Tensor]:
        parts = []
        for handle in self.blocks:
            slot, start, end = self._slot_tokens(handle)
            parts.append(slot[: end - start])
        return self._to_hf(parts, self.cache.slots.device)

    def _write_back(self) -> None:
        """GPU -> CPU, then the slot is free. B0 rewrites the whole layer; B1
        copies only what the CPU copy lacks."""
        alloc = self.cache.allocator
        tids: list[int] = []
        for handle in self.blocks:
            info = alloc.info(handle)
            cpu = [r for r in info.replicas if r.tier == Tier.CPU]
            if self.cache.level == "B0":
                if cpu:
                    alloc.evict(handle, Tier.CPU)
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.GPU, move=True)
            elif info.current(Tier.CPU):
                alloc.evict(handle, Tier.GPU)  # unchanged: nothing to write
                continue
            elif cpu:
                tid = alloc.submit_writeback(handle, to=Tier.CPU, source=Tier.GPU)
            else:
                tid = alloc.submit_migration(handle, to=Tier.CPU, source=Tier.GPU, move=True)
            if tid is None:
                self.cache.wait(tids, strict=False)  # leave nothing in flight
                raise TieredCacheError("the CPU master tier is full")
            tids.append(tid)
        for transfer in self.cache.wait(tids):
            self.stats.writebacks += 1
            self.stats.writeback_bytes += transfer.nbytes
        for handle in self.blocks:  # B1 write-backs leave the slot copy behind
            if alloc.info(handle).current(Tier.GPU):
                alloc.evict(handle, Tier.GPU)


class TieredCache(Cache):
    """Mode B cache: CPU master copy plus GPU layer slots, levels B0 and B1.

    ``allocator`` must place ``Tier.CPU`` in a core-managed CPU backend
    (``proj21_storage.cpu_backend.CpuPoolBackend``) and ``Tier.GPU`` in a
    ``LayerSlotBackend`` on the compute device; ``build_allocator`` makes one.
    The caller owns the cache and calls ``release()`` when done with it.
    """

    def __init__(self, num_layers: int, allocator: Allocator, *, level: str = "B0",
                 block_tokens: int = 16, model: str = "unknown", weights_revision: str = "unknown",
                 tokenizer: str = "unknown") -> None:
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        slots = allocator.backend(Tier.GPU)
        if not isinstance(slots, LayerSlotBackend):
            raise TypeError("the allocator's GPU tier must be a LayerSlotBackend")
        allocator.backend(Tier.CPU)  # a CPU master tier is required
        self.allocator = allocator
        self.slots = slots
        self.level = level
        self.block_tokens = block_tokens
        self.identity = (model, weights_revision, tokenizer)
        self.tiered_layers = [TieredLayer(self, i) for i in range(num_layers)]
        super().__init__(layers=list(self.tiered_layers), offloading=False)

    def namespace_for(self, layer: int, dtype: torch.dtype, shape: tuple[int, int, int]) -> Namespace:
        model, revision, tokenizer = self.identity
        batch, heads, head_dim = shape
        return Namespace(model, revision, tokenizer, str(dtype).removeprefix("torch."),
                         f"token-major:b{batch}:h{heads}:d{head_dim}", self.block_tokens,
                         layer=layer)

    def wait(self, tids: Iterable[int], *, strict: bool = True) -> list[Transfer]:
        """Poll until every given transfer has ended. With ``strict`` each one
        must have published; otherwise ``TieredCacheError`` is raised, but only
        after all of them ended, so none is left in flight."""
        pending = set(tids)
        ended: list[Transfer] = []
        for _ in range(1000):
            if not pending:
                break
            for transfer in self.allocator.poll_completions():
                if transfer.tid in pending:
                    pending.discard(transfer.tid)
                    ended.append(transfer)
        if pending:
            raise TieredCacheError(f"transfers {sorted(pending)} did not complete")
        failed = [t for t in ended if t.state is not TransferState.PUBLISHED]
        if strict and failed:
            raise TieredCacheError("; ".join(f"transfer {t.tid} ended {t.state.name}: {t.reason}"
                                             for t in failed))
        return ended

    def release(self) -> None:
        """Drop every block reference held by the cache; also the way out after
        a ``TieredCacheError``. Space comes back once nothing reads it."""
        for layer in self.tiered_layers:
            layer.release()
        self.allocator.poll_completions()  # settle anything still finishing

    def stats(self) -> LayerStats:
        total = LayerStats()
        for layer in self.tiered_layers:
            s = layer.stats
            total.loads += s.loads
            total.load_bytes += s.load_bytes
            total.writebacks += s.writebacks
            total.writeback_bytes += s.writeback_bytes
        return total


def build_allocator(*, cpu_bytes: int, slot_bytes: int, device: str | torch.device,
                    slab_bytes: int = 2 * 1024 * 1024, pinned: bool | None = None) -> Allocator:
    """An allocator with a CPU page pool (the master copy) and GPU layer slots.

    ``cpu_bytes`` must be a multiple of ``slab_bytes``. ``pinned`` picks the
    host arena: pinned memory when CUDA is used (default), plain memory else.
    """
    from proj21_storage.cpu_backend import CpuPoolBackend

    device = torch.device(device)
    if pinned is None:
        pinned = device.type == "cuda"
    cpu = CpuPoolBackend.create(cpu_bytes, backend="pinned" if pinned else "torch",
                                slab_bytes=slab_bytes, min_class=256)
    slots = LayerSlotBackend(slot_bytes, device=device)
    return Allocator({Tier.CPU: cpu, Tier.GPU: slots})
