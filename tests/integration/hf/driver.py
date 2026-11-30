"""Drive ``TieredCache`` layers directly with random KV (no model).

Every ``update`` must return exactly the concatenation of everything the
layer was given so far: the cache only moves bytes, so the check is bit for
bit on any device and dtype. Used by the CPU tests and the CUDA tests.
"""

import torch

from proj21_core.tiers import Tier
from proj21_hf.cache import TieredCache, build_allocator

MIB = 1024 * 1024


def make_cache(level, *, layers=3, block=4, cpu_bytes=MIB, slot_bytes=None, device="cpu",
               asynchronous=None, run_on_poll=False, record=False, resident=(), resident_bytes=None):
    slots = 2 if level in ("B2", "B3") else 1
    if asynchronous is None:
        asynchronous = slots == 2
    if slot_bytes is None:
        slot_bytes = 64 * 1024 * slots
    if resident_bytes is None:
        resident_bytes = 64 * 1024 * len(resident)
    allocator = build_allocator(cpu_bytes=cpu_bytes, slot_bytes=slot_bytes, device=device,
                                slab_bytes=min(cpu_bytes, 64 * 1024), slots=slots,
                                resident_bytes=resident_bytes, asynchronous=asynchronous,
                                run_on_poll=run_on_poll)
    return TieredCache(layers, allocator, level=level, block_tokens=block, record=record,
                       resident=resident)


def resident_bytes_in_use(cache):
    """GPU bytes held by B3's resident layers (their only copy)."""
    total = 0
    for layer in cache.tiered_layers:
        if layer.resident:
            for handle in layer.blocks:
                [replica] = cache.allocator.info(handle).current(Tier.GPU)
                total += replica.location.nbytes
    return total


def drive(test, cache, schedule, *, heads=2, head_dim=8, dtype=torch.float32, device="cpu", seed=0,
          history=None):
    """Run ``schedule``, a list of (layer order, new tokens) forwards, asserting
    every returned KV. Returns the per-layer history of (keys, values)."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if history is None:
        history = {}
    for order, tokens in schedule:
        for layer in order:
            keys, values = (torch.randn(1, heads, tokens, head_dim, generator=generator)
                            .to(dtype=dtype, device=device) for _ in range(2))
            history.setdefault(layer, []).append((keys, values))
            out_k, out_v = cache.layers[layer].update(keys, values)
            want_k = torch.cat([k for k, _ in history[layer]], dim=2)
            want_v = torch.cat([v for _, v in history[layer]], dim=2)
            test.assertEqual(out_k.shape, want_k.shape)
            test.assertTrue(torch.equal(out_k, want_k), f"layer {layer} keys differ")
            test.assertTrue(torch.equal(out_v, want_v), f"layer {layer} values differ")
            test.assertTrue(out_k.is_contiguous() and out_v.is_contiguous())
            buffer = cache.slots.buffer  # what attention gets never aliases a slot
            start, end = buffer.data_ptr(), buffer.data_ptr() + buffer.numel()
            for out in (out_k, out_v):
                test.assertFalse(start <= out.data_ptr() < end, f"layer {layer} returned slot memory")
    return history


def check_master(test, cache, history):
    """The CPU master copy holds every token given to each layer."""
    for layer, parts in history.items():
        keys, values = cache.layers[layer].master()
        test.assertTrue(torch.equal(keys, torch.cat([k for k, _ in parts], dim=2).cpu()))
        test.assertTrue(torch.equal(values, torch.cat([v for _, v in parts], dim=2).cpu()))


def check_released(test, cache):
    """``flush`` empties the slots (resident layers stay); ``release`` frees everything."""
    allocator = cache.allocator
    cache.flush()
    allocator.check_invariants()
    test.assertEqual(allocator.backend(Tier.GPU).usage().allocated_bytes, resident_bytes_in_use(cache))
    test.assertEqual(allocator.table.transfers(), [])
    cache.release()
    allocator.check_invariants()
    test.assertEqual(len(allocator.table), 0)
    for tier in (Tier.CPU, Tier.GPU):
        test.assertEqual(allocator.backend(tier).usage().allocated_bytes, 0)
