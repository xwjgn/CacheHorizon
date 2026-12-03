"""Opt-in per-layer KV demand accounting for short diagnostic runs.

Demand starts on entry to the layer cache update, before tiering or polling.
Only the prior sequence prefix is demanded: new tokens, reservation padding,
and speculative loads that this update never used are excluded. A hit means
a current published GPU replica was already usable at entry. The logical
ready time uses the allocator's publication clock; the update's actual host
return is also retained separately. No extra GPU synchronization is added.
"""
from __future__ import annotations

from collections import Counter
from typing import Any


def layer_demand(layer: int, phase: str, resident: bool, new_tokens: int, demand: float,
                 returned: float, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize one layer update from its valid block ranges and observed readiness."""
    tokens = sum(b["end"] - b["start"] for b in blocks)
    total = sum(b["valid_bytes"] for b in blocks)
    hits = 0
    wait_byte_seconds = wait_token_seconds = last_wait = 0.0
    attribution: Counter[str] = Counter()
    for b in blocks:
        tiers = b["ready_tiers_at_demand"]
        hits += b["valid_bytes"] if "GPU" in tiers else 0
        nearest = next((name for name in ("GPU", "CPU", "SSD") if name in tiers), "in_flight")
        attribution[nearest] += b["valid_bytes"]
        ready = b.get("used_gpu_load_published_at")
        if ready is None and "GPU" not in tiers:
            raise ValueError("missing publication for a demanded historical block")
        wait = max(0.0, ready - demand) if ready is not None else 0.0
        last_wait = max(last_wait, wait)
        wait_byte_seconds += wait * b["valid_bytes"]
        wait_token_seconds += wait * (b["end"] - b["start"])
    return dict(layer=layer, phase=phase, resident=resident, new_tokens=new_tokens,
                demanded_tokens=tokens, demand_bytes=total, gpu_hit_bytes=hits,
                nearest_ready_bytes=dict(attribution), demand_at=demand, returned_at=returned,
                last_ready_wait_s=last_wait, update_return_s=returned - demand,
                wait_byte_seconds=wait_byte_seconds, wait_token_seconds=wait_token_seconds,
                blocks=blocks)


class DemandMeter:
    """Detailed observer for one serial cache/request. Retains raw observations."""
    def __init__(self, prompt_tokens: int) -> None:
        if prompt_tokens < 0:
            raise ValueError("prompt length must be nonnegative")
        self.prompt_tokens = prompt_tokens
        self.rows: list[dict[str, Any]] = []
        self.aborted = 0
        self._active = None

    def begin(self, layer: Any, new_tokens: int) -> None:
        if self._active is not None:
            raise RuntimeError("one demand meter serves one active layer update")
        demand = layer.cache.allocator.clock()
        blocks = {}
        for h in layer.blocks:
            info = layer.cache.allocator.info(h)
            blocks[h] = dict(index=h.index, generation=h.generation, start=info.token_start,
                             end=info.token_end, valid_bytes=info.valid_bytes,
                             ready_tiers_at_demand=[r.tier.name for r in info.current()])
        phase = "prefill" if layer.length < self.prompt_tokens else "decode"
        self._active = (layer.layer_index, phase, layer.resident, new_tokens, demand, blocks)

    def used_load(self, layer: int, handle: Any, ready: float) -> None:
        if self._active is not None and self._active[0] == layer:
            block = self._active[-1].get(handle)
            if block is not None:
                block["used_gpu_load_published_at"] = ready

    def finish(self, returned: float) -> None:
        if self._active is None:
            raise RuntimeError("finish requires an active layer update")
        layer, phase, resident, new_tokens, demand, blocks = self._active
        self._active = None
        self.rows.append(layer_demand(layer, phase, resident, new_tokens, demand, returned, list(blocks.values())))

    def abort(self) -> None:
        self._active = None
        self.aborted += 1

    def summary(self) -> dict[str, dict[str, Any]]:
        result = {}
        for phase in ("prefill", "decode"):
            rows = [row for row in self.rows if row["phase"] == phase]
            wanted = sum(row["demand_bytes"] for row in rows)
            hits = sum(row["gpu_hit_bytes"] for row in rows)
            tokens = sum(row["demanded_tokens"] for row in rows)
            historical = sum(row["demanded_tokens"] > 0 for row in rows)
            total_wait = sum(row["last_ready_wait_s"] for row in rows)
            attribution: Counter[str] = Counter()
            for row in rows:
                attribution.update(row["nearest_ready_bytes"])
            result[phase] = dict(
                layer_updates=len(rows), updates_with_history=historical, layer_history_tokens=tokens,
                demand_bytes=wanted, gpu_hit_bytes=hits, gpu_hit_ratio=hits / wanted if wanted else None,
                nearest_ready_bytes=dict(attribution),
                resident_hit_bytes=sum(r["gpu_hit_bytes"] for r in rows if r["resident"]),
                mean_last_ready_wait_s_per_layer_update=total_wait / len(rows) if rows else None,
                mean_last_ready_wait_s_per_historical_layer=total_wait / historical if historical else None,
                mean_wait_s_per_layer_history_token=sum(r["wait_token_seconds"] for r in rows) / tokens if tokens else None,
                mean_wait_s_per_valid_byte=sum(r["wait_byte_seconds"] for r in rows) / wanted if wanted else None,
                mean_host_update_return_s=sum(r["update_return_s"] for r in rows) / len(rows) if rows else None,
            )
        return result
