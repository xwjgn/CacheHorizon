"""A bounded, prefix-aware cache replay model using only the standard library.

The model serializes requests and admits their complete prompt blocks after
each request. Tiers are logical slot budgets, not physical GPU/CPU/SSD stores.
There are no service times, transfer times, tensors, or generated-token hashes.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, TextIO


@dataclass(frozen=True)
class TraceRequest:
    chat_id: str
    timestamp: float
    input_length: int
    block_hashes: tuple[str, ...]
    category: str


def load_trace(path: Path, block_tokens: int = 16) -> list[TraceRequest]:
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    requests = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            length = int(row["input_length"])
            if length < 0:
                raise ValueError(f"line {line_number}: negative input length")
            hashes = row["hash_ids"]
            complete_blocks = length // block_tokens
            if len(hashes) < complete_blocks:
                raise ValueError(f"line {line_number}: missing full-block hashes")
            requests.append(TraceRequest(
                chat_id=str(row["chat_id"]),
                timestamp=float(row["timestamp"]),
                input_length=length,
                # A final partial block is not eligible for prefix reuse.
                block_hashes=tuple(str(x) for x in hashes[:complete_blocks]),
                category=str(row.get("type", "unknown")),
            ))
    # Sorting is stable for equal arrival times. output_length is never a feature.
    return sorted(requests, key=lambda r: r.timestamp)


def prefix_keys(hashes: Iterable[str], namespace: str) -> Iterator[str]:
    """Include the full preceding prefix in every block identity.

    Identical text blocks after different prefixes must not share KV states.
    A namespace separates datasets/model configurations/layouts.
    """
    parent = hashlib.sha256(namespace.encode()).digest()
    for block_hash in hashes:
        parent = hashlib.sha256(parent + b"\0" + str(block_hash).encode()).digest()
        yield parent.hex()


class TieredLRU:
    """Three exclusive LRU lists with bounded slot counts.

    This is an explicit simulation policy. It is not the vLLM GPU policy and
    does not establish control over vLLM's GPU block pool.
    """

    names = ("gpu_model", "cpu_model", "ssd_model")

    def __init__(self, capacities: tuple[int, int, int]):
        if len(capacities) != 3 or any(n < 0 for n in capacities):
            raise ValueError("supply three nonnegative capacities")
        self.capacities = capacities
        self.pools = [OrderedDict() for _ in capacities]
        self.moves: Counter[str] = Counter()

    def locate(self, key: str) -> int | None:
        for index, pool in enumerate(self.pools):
            if key in pool:
                return index
        return None

    def admit(self, key: str) -> None:
        old = self.locate(key)
        if old is not None:
            del self.pools[old][key]
            if old > 0:
                self.moves[f"promote_from_{self.names[old]}"] += 1
        self._put(0, key)

    def _put(self, tier: int, key: str) -> None:
        if tier == len(self.pools):
            self.moves["discard"] += 1
            return
        if self.capacities[tier] == 0:
            self._put(tier + 1, key)
            return
        pool = self.pools[tier]
        pool[key] = None
        if len(pool) > self.capacities[tier]:
            evicted, _ = pool.popitem(last=False)
            self.moves[f"demote_from_{self.names[tier]}"] += 1
            self._put(tier + 1, evicted)

    def occupancy(self) -> dict[str, int]:
        return {name: len(pool) for name, pool in zip(self.names, self.pools)}


def replay(
    requests: list[TraceRequest],
    capacities: tuple[int, int, int],
    namespace: str,
    block_tokens: int = 16,
    warmup: int = 0,
    events: TextIO | None = None,
) -> dict:
    if warmup < 0 or warmup >= len(requests):
        raise ValueError("warmup must leave at least one measured request")
    cache = TieredLRU(capacities)
    demand = reused = partial_tokens = requests_with_reuse = 0
    sources: Counter[str] = Counter()
    moves_before_measurement: Counter[str] = Counter()
    for index, request in enumerate(requests):
        if index == warmup:
            moves_before_measurement = cache.moves.copy()
        keys = list(prefix_keys(request.block_hashes, namespace))
        hit_sources = []
        # Inspect a consistent pre-request cache snapshot; stop at first miss.
        for key in keys:
            source = cache.locate(key)
            if source is None:
                break
            hit_sources.append(cache.names[source])

        measured = index >= warmup
        if measured:
            demand += len(keys)
            reused += len(hit_sources)
            requests_with_reuse += bool(hit_sources)
            partial_tokens += request.input_length % block_tokens
            sources.update(hit_sources)
        if events is not None:
            event = {
                "request_index": index,
                "chat_id": request.chat_id,
                "timestamp": request.timestamp,
                "category": request.category,
                "measured": measured,
                "complete_input_blocks": len(keys),
                "reused_prefix_blocks": len(hit_sources),
                "prefix_hit_sources": dict(Counter(hit_sources)),
            }
            events.write(json.dumps(event, ensure_ascii=False) + "\n")
        # A cache-only, zero-service-time completion. Real active KV lifetimes,
        # concurrent requests and admission protection are outside this model.
        for key in keys:
            cache.admit(key)

    measured_requests = len(requests) - warmup
    return {
        "scope": "serialized logical prefix-cache replay; not LLM inference or hardware measurement",
        "policy": "exclusive three-tier LRU model",
        "capacities_in_logical_blocks": dict(zip(cache.names, capacities)),
        "block_tokens": block_tokens,
        "namespace": namespace,
        "requests_total": len(requests),
        "warmup_requests": warmup,
        "measured_requests": measured_requests,
        "eligible_complete_input_blocks": demand,
        "reused_prefix_blocks": reused,
        "prefix_reuse_ratio": reused / demand if demand else 0.0,
        "requests_with_any_prefix_reuse": requests_with_reuse,
        "request_reuse_ratio": requests_with_reuse / measured_requests,
        "prefix_hit_sources": dict(sources),
        "excluded_partial_input_tokens": partial_tokens,
        "logical_cache_operations": dict(cache.moves - moves_before_measurement),
        "final_occupancy": cache.occupancy(),
        "not_measured": [
            "GPU demand-ready KV hit ratio", "KV access latency", "inference throughput",
            "maximum context length", "physical I/O bytes", "concurrent active-request behavior",
        ],
    }

