"""Mode B experiments: one measured generation (docs/B3_JOINT_OPTIMIZATION.md).

``run_point`` loads a pinned local Qwen3 checkpoint or builds the preset
with seeded random weights. It runs ``generate`` with one KV method and
returns what the experiment design records:

* the time of every generated token (TTFT, TPOT, end to end, throughputs);
* the peak GPU memory, allocated and reserved, and the weights' share;
* for the tiered methods, the bytes moved and the waits of
  ``TieredCache.stats()``, split at the first token into prefill and decode,
  and the exact bytes ``residency.traffic_of`` predicts for the forwards
  that actually ran;
* for the tiered methods, the cost of copying per block (``decode_step``,
  ``transfer_cost``): copies per decode step and their mean size, CUDA
  events, host time in the cache split into blocked on the device and
  submission plus metadata, and with ``profile`` the compute stream's idle
  time inside the cache (``stall_seconds``);
* optionally the time of every decoder layer call (CUDA events, which do
  not synchronize), with its chunk length and history, for calibration,
  also summed per forward (``layer_forwards``);
* the outcome: ``ok``, ``oom`` (the CUDA allocator ran out under the
  budget) or ``error``.

Methods: ``native`` (``DynamicCache``, the whole KV on the GPU), ``offloaded``
(Transformers' own layer offloading, ``DynamicCache(offloading=True)``) and
the tiered cache levels ``B0``-``B3`` (``B3`` with an explicit resident set).
The GPU budget caps the CUDA caching allocator with
``torch.cuda.set_per_process_memory_fraction`` for every method alike.

``scripts/b3_bench.py`` runs each point in its own process, so that an OOM
or a leaked buffer cannot affect the next point.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import hashlib
import inspect
import os
import platform
import re
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import torch

from proj21_core.tiers import default_clock

from .cache import TieredCache, TieredCacheError, build_allocator
from .residency import Geometry, cache_bytes, host_bytes, layout, make_cache, spread, traffic_of
from .transfer import LayerStats

SDPA_BACKENDS = ("auto", "efficient", "math", "flash", "cudnn")
METHODS = ("native", "offloaded", "B0", "B1", "B2", "B3")
TIERED = ("B0", "B1", "B2", "B3")
GIB = 1 << 30

# Architectures from the official config.json of each model (random weights).
PRESETS: dict[str, dict[str, Any]] = {
    # This checkpoint alternates six global and six masked-local layers (window 256).
    "gpt-neo-125m": dict(vocab_size=50257, hidden_size=768, num_layers=12, num_heads=12,
                         window_size=256, attention_layers=["global", "local"] * 6),
    "tiny": dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                 num_attention_heads=4, num_key_value_heads=2, head_dim=8),
    "qwen3-0.6b": dict(vocab_size=151936, hidden_size=1024, intermediate_size=3072, num_hidden_layers=28,
                       num_attention_heads=16, num_key_value_heads=8, head_dim=128,
                       tie_word_embeddings=True),
    "qwen3-4b-2507": dict(vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36,
                          num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                          tie_word_embeddings=True),
}


@dataclass(frozen=True)
class Point:
    """One configuration to measure."""

    method: str
    model: str
    prompt: int
    new: int
    chunk: int | None = None        # prefill_chunk_size; None prefills the prompt at once
    resident: str = ""              # B3: "spread:N", "first:N", "last:N" or "1,5,9"
    block_tokens: int = 1024        # 4 MiB blocks for Qwen3 bf16: few transfers per layer at long contexts
    dtype: str = "bfloat16"
    attn: str = "sdpa"
    sdpa_backend: str = "auto"      # pin one SDPA kernel: "efficient", "math", "flash", "cudnn"; "auto" lets torch pick
    budget_bytes: int | None = None  # cap on the CUDA caching allocator
    device: str = "cuda"
    seed: int = 0
    repeats: int = 1
    warmup: bool = True
    layer_events: bool = False
    profile: bool = False           # tiered methods: compute stream stalls (TieredCache profile=True)
    label: str = ""                 # free text carried into the results (e.g. "grid+adaptive")

    checkpoint: str | None = None   # local snapshot; its directory name is the full commit
    revision: str | None = None     # model and tokenizer come from the same snapshot
    prompt_file: str | None = None  # UTF-8 corpus for checkpoint inputs, tokenized without a chat template
    coalesce_h2d: bool = False       # group physically contiguous H2D transfers on B2/B3

    single_gather: bool = False      # gather slot views directly into final K and V

    def __post_init__(self) -> None:
        if self.single_gather and self.method not in TIERED:
            raise ValueError("single gather requires a tiered cache")
        if self.coalesce_h2d and self.method not in ("B2", "B3"):
            raise ValueError("H2D coalescing requires B2 or B3")
        if self.checkpoint is not None:
            if not self.revision or not re.fullmatch(r"[0-9a-f]{40}", self.revision):
                raise ValueError("checkpoint requires a full 40-character lowercase Git revision")
            snapshot = Path(self.checkpoint).resolve()
            if not snapshot.is_dir() or snapshot.name != self.revision:
                raise ValueError("checkpoint must be a local snapshot directory named for its revision")
            object.__setattr__(self, "checkpoint", str(snapshot))
            if self.prompt_file is not None:
                object.__setattr__(self, "prompt_file", str(Path(self.prompt_file).resolve()))
        elif self.revision is not None or self.prompt_file is not None:
            raise ValueError("revision and prompt_file require a local checkpoint")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.model not in PRESETS:
            raise ValueError(f"model must be one of {sorted(PRESETS)}")
        if self.model == "gpt-neo-125m" and (self.checkpoint is None or self.attn != "eager"):
            raise ValueError("gpt-neo-125m requires a real checkpoint and eager attention")
        if self.prompt < 1 or self.new < 1 or (self.chunk is not None and self.chunk < 1):
            raise ValueError("prompt, new and chunk must be positive")
        if self.resident and self.method != "B3":
            raise ValueError("a resident set needs method B3")
        if self.sdpa_backend not in SDPA_BACKENDS:
            raise ValueError(f"sdpa_backend must be one of {SDPA_BACKENDS}")


def resident_layers(spec: str, layers: int) -> tuple[int, ...]:
    """Parse ``Point.resident``: ``spread:N`` (``residency.spread``),
    ``first:N``, ``last:N`` or an explicit comma-separated list."""
    spec = spec.strip()
    if not spec:
        return ()
    if ":" in spec:
        kind, _, count_text = spec.partition(":")
        count = int(count_text)
        if not 0 <= count <= layers:
            raise ValueError(f"resident count {count} outside [0, {layers}]")
        if kind == "spread":
            return spread(layers, count)
        if kind == "first":
            return tuple(range(count))
        if kind == "last":
            return tuple(range(layers - count, layers))
        raise ValueError(f"unknown resident spec {spec!r}")
    chosen = tuple(sorted({int(part) for part in spec.split(",")}))
    if not all(0 <= layer < layers for layer in chosen):
        raise ValueError(f"resident layers {chosen} outside [0, {layers})")
    return chosen


def geometry_of(config: Any, dtype: torch.dtype, block_tokens: int, *, single_gather: bool = False) -> Geometry:
    """KV geometry of a decoder config: keys and values of every KV head."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    element = torch.empty((), dtype=dtype).element_size()
    return Geometry(layers=config.num_hidden_layers, bytes_per_token=2 * kv_heads * head_dim * element,
                    block_tokens=block_tokens, single_gather=single_gather)


def build_model(point: Point) -> Any:
    """Load the named snapshot locally, or build the historical seeded random preset."""
    from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM

    if point.checkpoint is not None:
        config = AutoConfig.from_pretrained(point.checkpoint, local_files_only=True, trust_remote_code=False)
        model_class = Qwen3ForCausalLM
        model_type = "qwen3"
        if point.model == "gpt-neo-125m":
            from transformers import GPTNeoForCausalLM
            model_class, model_type = GPTNeoForCausalLM, "gpt_neo"
        if config.model_type != model_type or any(getattr(config, key, None) != value
                                                  for key, value in PRESETS[point.model].items()):
            raise ValueError(f"checkpoint geometry does not match preset {point.model}")
        if point.prompt + point.new > config.max_position_embeddings:
            raise ValueError("input and requested generation exceed the checkpoint context window")
        model, loading = model_class.from_pretrained(
            point.checkpoint, config=config, local_files_only=True, use_safetensors=True, output_loading_info=True,
            dtype=getattr(torch, point.dtype), attn_implementation=point.attn,
        )
        problems = {k: loading[k] for k in ("missing_keys", "mismatched_keys", "error_msgs") if loading.get(k)}
        if problems:
            raise ValueError(f"incomplete or incompatible checkpoint: {problems}")
        return model.to(point.device).eval()

    config = Qwen3Config(**PRESETS[point.model], max_position_embeddings=max(4096, 2 * (point.prompt + point.new)),
                         use_sliding_window=False, attention_dropout=0.0, bos_token_id=1, eos_token_id=None,
                         pad_token_id=0, use_cache=True)
    config._attn_implementation = point.attn
    dtype = getattr(torch, point.dtype)
    torch.manual_seed(point.seed)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(point.device):
            model = Qwen3ForCausalLM(config)
    finally:
        torch.set_default_dtype(previous)
    return model.eval()


def prepare_inputs(point: Point, model: Any) -> tuple[torch.Tensor, dict[str, Any]]:
    """Make the exact-length batch and identify its original token IDs (little-endian int64)."""
    if point.checkpoint is None:
        generator = torch.Generator(device="cpu").manual_seed(point.seed + 1)
        ids = torch.randint(3, model.config.vocab_size, (1, point.prompt), generator=generator)
        provenance = dict(weights="random", model_revision=None, tokenizer_revision=None,
                          input_source="seeded_random_ids")
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(point.checkpoint, local_files_only=True, trust_remote_code=False)
        if point.prompt_file is not None:
            text = Path(point.prompt_file).read_text(encoding="utf-8")
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) < point.prompt:
                raise ValueError(f"prompt file supplies {len(token_ids)} tokens, need {point.prompt}")
            source = "utf8_file"
        else:
            # Numbered records give different blocks distinguishable contents, with
            # the same prefix across lengths. Tokenize records independently.
            token_ids = []
            first = 0
            while len(token_ids) < point.prompt:
                texts = [f"Record {i}: request {i * 17 + 3} read page {i % 97} and stored {i % 13} values.\n"
                         for i in range(first, first + 64)]
                batches = tokenizer(texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                count = len(token_ids)
                for batch in batches:
                    token_ids.extend(batch)
                if len(token_ids) == count:
                    raise ValueError("tokenizer returned no tokens for the benchmark corpus")
                first += len(texts)
            source = "numbered_records_v1"
        ids = torch.tensor([token_ids[:point.prompt]], dtype=torch.int64)
        if ids.min().item() < 0 or ids.max().item() >= model.config.vocab_size:
            raise ValueError("tokenizer produced IDs outside the checkpoint vocabulary")
        provenance = dict(weights="checkpoint", model_revision=point.revision, tokenizer_revision=point.revision,
                          input_source=source)
    provenance["input_ids_sha256"] = hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    return ids.to(point.device), provenance


def _uses_cache_keyword(model: Any) -> bool:
    """Transformers 5 renamed ``past_key_values`` to ``cache``."""
    return "cache" in inspect.signature(model.forward).parameters


def make_kv_cache(point: Point, model: Any) -> tuple[Any, dict[str, Any], Geometry | None]:
    """The KV cache object of ``point.method``, a description of its layout
    and, for the tiered methods, its geometry."""
    from transformers import DynamicCache

    if point.method == "native":
        return DynamicCache(config=model.config), {}, None
    if point.method == "offloaded":
        return DynamicCache(config=model.config, offloading=True), {}, None
    dtype = getattr(torch, point.dtype)
    geometry = geometry_of(model.config, dtype, point.block_tokens, single_gather=point.single_gather)
    chunk = point.chunk or point.prompt
    slab = 64 * 1024 * 1024 if point.device != "cpu" else 2 * 1024 * 1024
    if point.method == "B3":
        plan = layout(geometry, point.prompt, point.new, chunk, resident_layers(point.resident, geometry.layers))
        cache = make_cache(plan, geometry, device=point.device, slab_bytes=slab, profile=point.profile,
                           coalesce_h2d=point.coalesce_h2d)
        streaming = geometry.layers - len(plan.resident)
        info = dict(resident=list(plan.resident), slot_bytes=plan.slot_bytes, resident_bytes=plan.resident_bytes,
                    buffer_bytes=plan.buffer_bytes, gather_bytes=plan.gather_bytes)
    else:
        slots = 2 if point.method == "B2" else 1
        slot = cache_bytes(geometry, point.prompt, point.new, 0)[0]
        allocator = build_allocator(cpu_bytes=host_bytes(geometry, geometry.layers, slot, slab),
                                    slot_bytes=slots * slot, device=point.device, slab_bytes=slab, slots=slots,
                                    asynchronous=slots == 2, alignment=geometry.alignment,
                                    coalesce_h2d=point.coalesce_h2d)
        cache = TieredCache(geometry.layers, allocator, level=point.method, block_tokens=point.block_tokens,
                            profile=point.profile, single_gather=point.single_gather)
        plan = layout(geometry, point.prompt, point.new, chunk, ())
        streaming = geometry.layers
        info = dict(resident=[], slot_bytes=slot, resident_bytes=0, buffer_bytes=slots * slot,
                    gather_bytes=plan.gather_bytes)
    info.update(bytes_per_token=geometry.bytes_per_token, block_bytes=geometry.block_bytes,
                streaming_layers=streaming)
    return cache, info, geometry


class _Forwards:
    """Records the length of every model forward ``generate`` runs. The
    schedule differs between versions: Transformers 4.5x prefills all but the
    last prompt token in chunks and runs that token alone."""

    def __init__(self, model: Any) -> None:
        self.lengths: list[int] = []
        self._handle = model.base_model.register_forward_pre_hook(self._record, with_kwargs=True)

    def _record(self, module: Any, args: Any, kwargs: Any) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        self.lengths.append(int(ids.shape[-1]))

    def close(self) -> None:
        self._handle.remove()


class _Clock:
    """Logits processor that timestamps every generated token after the
    device finished its forward, and notes at the first token (the end of the
    prefill) how many forwards ran and the tiered cache's statistics."""

    def __init__(self, device: torch.device, cache: Any, forwards: _Forwards) -> None:
        self.device = device
        self.cache = cache
        self.forwards = forwards
        self.times: list[float] = []
        self.prefill_forwards: int | None = None
        self.prefill_stats: LayerStats | None = None
        self.prefill_counters: dict[str, int] | None = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.times.append(default_clock())
        if self.prefill_forwards is None:
            self.prefill_forwards = len(self.forwards.lengths)
            if isinstance(self.cache, TieredCache):
                self.prefill_stats = self.cache.stats()
                self.prefill_counters = self.cache.slots.counters()
        return scores


class _LayerEvents:
    """Times every decoder layer call: CUDA events on the compute stream
    (no synchronization), or the host clock on the CPU."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.cuda = device.type == "cuda"
        self.history = 0
        self.calls: list[tuple[int, int, int, Any, Any]] = []  # layer, chunk, history, start, end
        self._handles = [model.base_model.register_forward_pre_hook(self._forward, with_kwargs=True)]
        decoder = model.base_model
        layers = decoder.h if model.config.model_type == "gpt_neo" else decoder.layers
        for index, layer in enumerate(layers):
            self._handles.append(layer.register_forward_pre_hook(self._pre(index)))
            self._handles.append(layer.register_forward_hook(self._post(index)))
        self._pending: dict[int, tuple[int, Any]] = {}
        self._length = 0

    def _stamp(self) -> Any:
        if self.cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            return event
        return default_clock()

    def _forward(self, module: Any, args: Any, kwargs: Any) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        self.history += self._length
        self._length = int(ids.shape[-1])

    def _pre(self, index: int) -> Any:
        def hook(module: Any, args: Any) -> None:
            self._pending[index] = (self._length, self._stamp())
        return hook

    def _post(self, index: int) -> Any:
        def hook(module: Any, args: Any, output: Any) -> None:
            length, start = self._pending.pop(index)
            self.calls.append((index, length, self.history, start, self._stamp()))
        return hook

    def close(self) -> list[dict[str, Any]]:
        for handle in self._handles:
            handle.remove()
        if self.cuda:
            torch.cuda.synchronize()
        rows = []
        for index, length, history, start, end in self.calls:
            seconds = start.elapsed_time(end) / 1e3 if self.cuda else end - start
            rows.append(dict(layer=index, chunk=length, history=history, seconds=seconds))
        return rows


@contextlib.contextmanager
def _sdpa_kernel(point: Point) -> Iterator[None]:
    """Pin the SDPA kernel. With ``"auto"`` torch picks per call and may fall
    back to the math kernel, which materializes the whole score matrix (heads
    x chunk x positions): one 8K-token prefill of the 4B model then needs
    tens of GiB. A pinned kernel that cannot run a shape raises instead.

    Support for native grouped-query SDPA depends on the kernel, platform
    and input shape. For pinned non-flash kernels, let Transformers prepare
    compatible Q/K/V instead of requesting native GQA. This can expand KV
    heads for prefill or pack Q for single-token decode, depending on the
    Transformers version. The temporary tensors contribute to peak memory."""
    if point.sdpa_backend == "auto" or point.attn != "sdpa":
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = dict(efficient=SDPBackend.EFFICIENT_ATTENTION, math=SDPBackend.MATH,
                   flash=SDPBackend.FLASH_ATTENTION, cudnn=SDPBackend.CUDNN_ATTENTION)[point.sdpa_backend]
    module: Any = None
    if point.sdpa_backend != "flash":
        try:
            import transformers.integrations.sdpa_attention as module
        except ImportError:
            module = None
    original = getattr(module, "use_gqa_in_sdpa", None)
    if original is not None:
        module.use_gqa_in_sdpa = lambda *args, **kwargs: False
    try:
        with sdpa_kernel([backend]):
            yield
    finally:
        if original is not None:
            module.use_gqa_in_sdpa = original


def _generate(model: Any, ids: torch.Tensor, cache: Any, point: Point, processors: list[Any]) -> torch.Tensor:
    from transformers import LogitsProcessorList

    keyword = "cache" if _uses_cache_keyword(model) else "past_key_values"
    with torch.inference_mode(), _sdpa_kernel(point):
        output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **{keyword: cache},
                                prefill_chunk_size=point.chunk, disable_compile=True, use_cache=True,
                                do_sample=False, num_beams=1, max_new_tokens=point.new,
                                eos_token_id=None, pad_token_id=0,
                                logits_processor=LogitsProcessorList(processors))
    tokens = output[0, ids.shape[-1]:]
    if tokens.numel() != point.new:
        raise ValueError(f"generation produced {tokens.numel()} tokens, expected {point.new}")
    return tokens


def _release(cache: Any) -> None:
    if isinstance(cache, TieredCache):
        cache.release()


def _stats_dict(stats: LayerStats | None) -> dict[str, Any] | None:
    return None if stats is None else asdict(stats)


def _difference(after: LayerStats, before: LayerStats) -> LayerStats:
    return LayerStats(**{name: getattr(after, name) - getattr(before, name)
                         for name in LayerStats.__dataclass_fields__})


def measure_once(model: Any, point: Point, ids: torch.Tensor) -> dict[str, Any]:
    """One generation with a fresh cache; the cache is released afterwards."""
    device = torch.device(point.device)
    cuda = device.type == "cuda"
    gc.collect()  # whatever an earlier run left in reference cycles (Transformers objects) goes first
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device) if cuda else None
    free = torch.cuda.mem_get_info(device)[0] if cuda else None
    setup_start = default_clock()
    cache, info, geometry = make_kv_cache(point, model)
    setup = default_clock() - setup_start
    forwards = _Forwards(model)
    clock = _Clock(device, cache, forwards)
    events = _LayerEvents(model, device) if point.layer_events else None
    try:
        start = default_clock()
        tokens = _generate(model, ids, cache, point, [clock])
        end = clock.times[-1]
        flush = None
        final_stats = None
        if isinstance(cache, TieredCache):
            decode_stats, decode_counters = cache.stats(), cache.slots.counters()  # before the flush
            flush_start = default_clock()
            cache.flush()
            flush = default_clock() - flush_start
            final_stats = cache.stats()
        if cuda:
            torch.cuda.synchronize(device)
        layer_rows = events.close() if events is not None else None
        events = None
    finally:
        forwards.close()
        if events is not None:
            events.close()
        _release(cache)
    assert clock.prefill_forwards is not None
    info.update(forwards=forwards.lengths, prefill_forwards=clock.prefill_forwards)
    if geometry is not None:  # the exact bytes for the schedule that actually ran
        info["traffic"] = asdict(traffic_of(geometry, forwards.lengths, clock.prefill_forwards,
                                            len(info["resident"])))
    times = [t - start for t in clock.times]
    ttft = times[0]
    decode = times[-1] - times[0]
    generated = tokens.cpu().tolist()
    result: dict[str, Any] = dict(
        setup_seconds=setup, ttft_seconds=ttft, e2e_seconds=end - start, decode_seconds=decode,
        tpot_seconds=decode / (point.new - 1) if point.new > 1 else None,
        token_seconds=times, flush_seconds=flush,
        prefill_tokens_per_s=point.prompt / ttft,
        decode_tokens_per_s=(point.new - 1) / decode if point.new > 1 and decode > 0 else None,
        generated_tokens_per_s=point.new / (end - start),
        generated_token_ids=generated, tokens_sha256=hashlib.sha256(str(generated).encode()).hexdigest(),
        layout=info,
    )
    if cuda:
        result.update(base_allocated_bytes=base, device_free_bytes=free,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    if cuda:
        result["host_locked_bytes"] = host_locked_bytes(cache)
    if final_stats is not None:
        prefill = clock.prefill_stats or LayerStats()
        result.update(stats_prefill=_stats_dict(prefill), stats_decode=_stats_dict(_difference(final_stats, prefill)),
                      stats_total=_stats_dict(final_stats))
        before = clock.prefill_counters or {name: 0 for name in decode_counters}
        steps = len(forwards.lengths) - clock.prefill_forwards
        result.update(counters_prefill=before, counters_total=cache.slots.counters(),
                      decode_step=transfer_cost(_difference(decode_stats, prefill),
                                                {k: decode_counters[k] - before[k] for k in decode_counters}, steps))
    if layer_rows is not None:
        result["layer_calls"] = layer_rows
        result["layer_forwards"] = layer_forwards(layer_rows)
    return result


def host_locked_bytes(cache: Any) -> int | None:
    """Page-locked host memory held by this process (WDDM counts it in the
    process's shared GPU memory, next to any device memory that spilled):
    the tiered cache's registered pool plus the peak of PyTorch's caching
    host allocator (pinned tensors, HF offloading's copies, a pool that fell
    back to ``pin_memory``). ``None`` if that allocator reports nothing."""
    from proj21_core.tiers import Tier

    locked = 0
    arena = None
    if isinstance(cache, TieredCache):
        arena = cache.allocator.backend(Tier.CPU).pool.arena  # type: ignore[attr-defined]
        if getattr(arena, "pin_method", None) == "register":
            locked += int(arena.locked_bytes)
    try:
        stats = torch.cuda.host_memory_stats()  # type: ignore[attr-defined]
        return locked + int(stats.get("reserved_bytes.peak", stats.get("reserved_bytes.current", 0)))
    except (AttributeError, RuntimeError):
        if arena is not None and arena.pinned and getattr(arena, "pin_method", None) != "register":
            return locked + (1 << (arena.nbytes - 1).bit_length())
        return locked if arena is not None else None


def transfer_cost(stats: LayerStats, counters: Mapping[str, int], steps: int) -> dict[str, Any] | None:
    """Per decode step: copies, their mean size, CUDA events, host time in
    the cache, the part blocked on the device, the rest (submission and
    metadata), compute stream stalls and the host-measured load wait
    (the review of 2026-12-01; see transfer.py and cache.py)."""
    if steps <= 0:
        return None
    copies = counters["copies_h2d"] + counters["copies_d2h"]
    moved = counters["bytes_h2d"] + counters["bytes_d2h"]
    result = dict(steps=steps, copies=copies / steps, copies_h2d=counters["copies_h2d"] / steps,
                copies_d2h=counters["copies_d2h"] / steps, mean_copy_bytes=moved / copies if copies else None,
                events=counters["events"] / steps, host_seconds=stats.host_seconds / steps,
                blocked_seconds=stats.blocked_seconds / steps,
                submit_seconds=(stats.host_seconds - stats.blocked_seconds) / steps,
                stall_seconds=stats.stall_seconds / steps, wait_seconds=stats.wait_seconds / steps,
                device_wait_seconds=stats.device_wait_seconds / steps)
    if "logical_h2d" in counters:
        result.update(logical_h2d_per_step=counters["logical_h2d"] / steps,
                      physical_h2d_per_step=counters["copies_h2d"] / steps,
                      h2d_copies_saved_per_step=counters["h2d_copies_saved"] / steps)
    return result


def layer_forwards(calls: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``layer_calls`` summed per forward: what the planner's calibration
    needs (and what is sent back from a device that cannot push the raw
    per-layer rows). Calls of one forward share ``history`` and ``chunk``."""
    rows: list[dict[str, Any]] = []
    key = None
    for call in calls:
        if (call["chunk"], call["history"]) != key:
            key = (call["chunk"], call["history"])
            rows.append(dict(chunk=call["chunk"], history=call["history"], layers=0, seconds=0.0,
                             min_seconds=call["seconds"], max_seconds=call["seconds"],
                             first_seconds=call["seconds"]))
        row = rows[-1]
        row["layers"] += 1
        row["seconds"] += call["seconds"]
        row["min_seconds"] = min(row["min_seconds"], call["seconds"])
        row["max_seconds"] = max(row["max_seconds"], call["seconds"])
    return rows


def host_memory_bytes() -> int | None:
    """Physical memory of the host (the pinned master copies live there)."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "available", "page_total", "page_available",
                                                            "virtual_total", "virtual_available", "extended")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            getattr(ctypes, "windll").kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.total)
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None


def environment(device: str = "cuda") -> dict[str, Any]:
    """Versions and the device, for the manifest of every result."""
    import transformers

    info: dict[str, Any] = dict(python=sys.version.split()[0], platform=platform.platform(),
                                torch=torch.__version__, transformers=transformers.__version__,
                                cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                                host_memory_bytes=host_memory_bytes())
    if device != "cpu" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.device(device))
        info.update(gpu=props.name, gpu_total_bytes=props.total_memory,
                    capability=f"{props.major}.{props.minor}", multiprocessors=props.multi_processor_count)
    return info


def run_point(point: Point) -> dict[str, Any]:
    """Build the model, optionally warm up, measure ``point.repeats`` times."""
    device = torch.device(point.device)
    cuda = device.type == "cuda"
    result: dict[str, Any] = dict(point=asdict(point), env=environment(point.device), runs=[])
    try:
        if cuda:  # under WDDM the desktop holds device memory too: an "oom" below the budget is cudaMalloc's
            free, total = torch.cuda.mem_get_info(device)
            result.update(device_free_bytes_at_start=free, device_total_bytes=total)
        if cuda and point.budget_bytes is not None:
            index = device.index if device.index is not None else torch.cuda.current_device()
            total = torch.cuda.get_device_properties(index).total_memory
            # an index, not torch.device("cuda"): torch 2.8 refuses a device without one
            torch.cuda.set_per_process_memory_fraction(min(1.0, point.budget_bytes / total), index)
        model = build_model(point)
        if cuda:
            torch.cuda.synchronize(device)
        result["weights_bytes"] = torch.cuda.memory_allocated(device) if cuda else None
        ids, result["provenance"] = prepare_inputs(point, model)
        if point.warmup:  # kernels, cuBLAS handles; not measured
            small = Point(**{**asdict(point), "prompt": min(point.prompt, 64), "new": 2,
                             "chunk": min(point.chunk or 64, 32), "layer_events": False, "warmup": False,
                             "profile": False,
                             "resident": point.resident})
            measure_once(model, small, ids[:, :small.prompt])
        for _ in range(point.repeats):
            result["runs"].append(measure_once(model, point, ids))
        result["outcome"] = "ok"
    except torch.cuda.OutOfMemoryError as error:  # the CUDA caching allocator, under the budget
        result.update(outcome="oom", error=str(error).splitlines()[0], traceback=traceback.format_exc(limit=-24))
    except (TieredCacheError, RuntimeError, ValueError, OSError) as error:  # host memory, tiers, anything else
        result.update(outcome="error", error=f"{type(error).__name__}: {error}"[:2000],
                      traceback=traceback.format_exc(limit=12))
    return result


@dataclass
class Ladder:
    """Capacity search state: the largest verified prompt length."""

    verified: int | None = None
    failed: int | None = None
    probes: list[tuple[int, str]] = field(default_factory=list)


def ladder_lengths(start: int, step: int, limit: int) -> list[int]:
    """Coarse lengths ``start, start + step, ...`` up to ``limit``."""
    if start < 1 or step < 1:
        raise ValueError("start and step must be positive")
    return list(range(start, limit + 1, step))


def search_capacity(probe: Any, start: int, step: int, limit: int, refine: int | None = None) -> Ladder:
    """Largest prompt length for which ``probe(length)`` returns ``"ok"``:
    coarse steps until the first failure, then (``refine``) finer steps in
    between, then the largest success is probed again (EXECUTION_PLAN 5.2)."""
    ladder = Ladder()

    def check(length: int) -> bool:
        outcome = probe(length)
        ladder.probes.append((length, outcome))
        return outcome == "ok"

    for length in ladder_lengths(start, step, limit):
        if check(length):
            ladder.verified = length
        else:
            ladder.failed = length
            break
    if refine and ladder.failed is not None:
        low = ladder.verified or 0
        for length in range(low + refine, ladder.failed, refine):
            if check(length):
                ladder.verified = length
            else:
                ladder.failed = length
                break
    if ladder.verified is not None and not check(ladder.verified):
        ladder.failed, ladder.verified = ladder.verified, None  # not reproducible: report no verified length
    return ladder


def link_bandwidth(device: str = "cuda", sizes: tuple[int, ...] = (1 << 16, 1 << 20, 1 << 24, 1 << 26),
                   repeats: int = 20) -> list[dict[str, Any]]:
    """Pinned host <-> device copy bandwidth per size: H2D alone, D2H alone,
    and both at once on two streams (bytes per second)."""
    target = torch.device(device)
    rows = []
    for size in sizes:
        host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        back = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        gpu = torch.empty(size, dtype=torch.uint8, device=target)
        gpu2 = torch.empty(size, dtype=torch.uint8, device=target)
        h2d_stream, d2h_stream = torch.cuda.Stream(target), torch.cuda.Stream(target)

        def timed(copies: list[tuple[Any, Any, Any]]) -> float:
            torch.cuda.synchronize(target)
            begin = time.perf_counter()
            for _ in range(repeats):
                for stream, dst, src in copies:
                    with torch.cuda.stream(stream):
                        dst.copy_(src, non_blocking=True)
            torch.cuda.synchronize(target)
            return (time.perf_counter() - begin) / repeats

        timed([(h2d_stream, gpu, host)])  # warm up
        h2d = timed([(h2d_stream, gpu, host)])
        d2h = timed([(d2h_stream, back, gpu2)])
        both = timed([(h2d_stream, gpu, host), (d2h_stream, back, gpu2)])
        rows.append(dict(bytes=size, h2d_bytes_per_s=size / h2d, d2h_bytes_per_s=size / d2h,
                         duplex_bytes_per_s=2 * size / both))
        del host, back, gpu, gpu2
    return rows
