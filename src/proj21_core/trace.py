"""A bounded, prefix-aware cache replay model using only the standard library.

The model serializes requests and admits their complete prompt blocks after
each request. Tiers are logical slot budgets, not physical GPU/CPU/SSD stores.
There are no service times, transfer times, tensors, or generated-token hashes.

Two replays live here:

* ``replay`` with ``TieredLRU`` -- the v4 validation replay, kept unchanged so
  its published numbers stay reproducible.
* ``replay_tiers`` with ``TieredCache`` -- the same exclusive three-tier model
  with a replacement policy per tier from ``proj21_core.policy`` (LRU, LFU,
  ARC). With LRU in every tier and the default admission order it returns the
  same counts as ``replay`` (tested).

``iter_trace`` streams a full trace file in timestamp order without holding
the parsed JSON in memory, and ``intern_prefix_keys`` turns prefix-chain keys
into dense integers so one trace can be replayed under many configurations.
"""

from __future__ import annotations

from array import array
from collections import Counter, OrderedDict
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TextIO

# prefix_keys moved to identity.py (docs/ARCHITECTURE.md 4.1); re-exported here
# unchanged so existing callers and the v4 replay results stay valid.
from .identity import prefix_keys

__all__ = [
    "TraceRequest", "load_trace", "iter_trace", "iter_workload", "prefix_keys", "intern_prefix_keys",
    "TieredLRU", "replay", "TieredCache", "replay_tiers", "TIER_NAMES",
]

TIER_NAMES = ("gpu_model", "cpu_model", "ssd_model")


@dataclass(frozen=True)
class TraceRequest:
    chat_id: str
    timestamp: float
    input_length: int
    block_hashes: tuple[str, ...]
    category: str
    # Conversation turn from the trace (1 = first turn); None when absent.
    turn: int | None = None


def _parse_row(line: str, line_number: int, block_tokens: int) -> tuple[TraceRequest, dict]:
    row = json.loads(line)
    length = int(row["input_length"])
    if length < 0:
        raise ValueError(f"line {line_number}: negative input length")
    hashes = row["hash_ids"]
    complete_blocks = length // block_tokens
    if len(hashes) < complete_blocks:
        raise ValueError(f"line {line_number}: missing full-block hashes")
    turn = row.get("turn")
    request = TraceRequest(
        chat_id=str(row["chat_id"]),
        timestamp=float(row["timestamp"]),
        input_length=length,
        # A final partial block is not eligible for prefix reuse.
        block_hashes=tuple(str(x) for x in hashes[:complete_blocks]),
        category=str(row.get("type", "unknown")),
        turn=None if turn is None else int(turn),
    )
    return request, row


def _rows(path: Path, block_tokens: int) -> Iterator[tuple[TraceRequest, dict]]:
    if block_tokens <= 0:
        raise ValueError("block_tokens must be positive")
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                yield _parse_row(line, line_number, block_tokens)


def load_trace(path: Path, block_tokens: int = 16) -> list[TraceRequest]:
    requests = [request for request, _ in _rows(path, block_tokens)]
    # Sorting is stable for equal arrival times. output_length is never a feature.
    return sorted(requests, key=lambda r: r.timestamp)


def iter_trace(path: Path, block_tokens: int = 16) -> Iterator[TraceRequest]:
    """Stream a trace whose records are already in timestamp order.

    The upstream Qwen trace files are sorted (checked when they are fetched);
    equal timestamps keep file order, which is what ``load_trace``'s stable
    sort gives, so both functions yield the same sequence. An out-of-order
    record raises ``ValueError`` instead of being silently reordered; use
    ``load_trace`` (in-memory sort) for such files.
    """
    for request, _ in iter_workload(path, block_tokens):
        yield request


def iter_workload(path: Path, block_tokens: int = 16) -> Iterator[tuple[TraceRequest, int]]:
    """Like ``iter_trace`` but also yields each record's ``output_length``.

    For simulators only: the output length sets how long a simulated request
    decodes. It is ground truth about the future and must never reach an
    online policy or scheduler (DEVELOPMENT.md section 6.2).
    """
    last = float("-inf")
    for request, row in _rows(path, block_tokens):
        if request.timestamp < last:
            raise ValueError(
                f"{path.name}: timestamp {request.timestamp} after {last}; "
                "the file is not sorted, use load_trace")
        last = request.timestamp
        output = int(row.get("output_length", 0))
        if output < 0:
            raise ValueError(f"{path.name}: negative output length")
        yield request, output


def intern_prefix_keys(requests: Iterable[TraceRequest], namespace: str) -> list[array]:
    """Prefix-chain keys of every request as dense integers.

    Two blocks get the same integer exactly when ``prefix_keys`` gives them the
    same key (same namespace and the same full preceding prefix). The string
    keys are dropped afterwards, so a long trace can be replayed many times
    without recomputing hashes or keeping millions of hex strings alive.
    """
    ids: dict[str, int] = {}
    out = []
    for request in requests:
        out.append(array("q", (ids.setdefault(key, len(ids))
                                for key in prefix_keys(request.block_hashes, namespace))))
    return out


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
        self.pools: list[OrderedDict[str, None]] = [OrderedDict() for _ in capacities]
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



class TieredCache:
    """Exclusive three-tier logical cache with one replacement policy per tier.

    Same model as ``TieredLRU``: a key lives in at most one tier; an access
    promotes it to tier 0; a tier over capacity demotes its policy's victims
    to the next tier, and the last tier discards them. A tier of capacity 0
    is skipped. Lower tiers see only admissions (demotions) and removals
    (promotions), never ``touch``; frequency-based policies there therefore
    see every count at 1.
    """

    names = TIER_NAMES

    def __init__(self, capacities: Sequence[int], policy: str | Sequence[str] = "lru"):
        # Imported here: policy is a sibling package that does not import trace.
        from .policy import make_policy

        if len(capacities) != 3 or any(n < 0 for n in capacities):
            raise ValueError("supply three nonnegative capacities")
        policies = (policy,) * 3 if isinstance(policy, str) else tuple(policy)
        if len(policies) != 3:
            raise ValueError("supply one policy name or three")
        self.capacities = tuple(capacities)
        self.policy_names = policies
        self.tiers = [make_policy(name, cap) for name, cap in zip(policies, capacities)]
        self.moves: Counter[str] = Counter()
        # Keys placed into the last tier (SSD write-back), however they got
        # there: zero-capacity tiers in between are skipped by _put.
        self.last_tier_writes = 0

    def locate(self, key: Hashable) -> int | None:
        for index, tier in enumerate(self.tiers):
            if key in tier:
                return index
        return None

    def admit(self, key: Hashable) -> None:
        """Record a real access: refresh in tier 0 or promote it there."""
        old = self.locate(key)
        if old == 0:
            self.tiers[0].touch(key)
            return
        if old is not None:
            self.tiers[old].remove(key)
            self.moves[f"promote_from_{self.names[old]}"] += 1
        self._put(0, key)

    def _put(self, tier: int, key: Hashable) -> None:
        if tier == len(self.tiers):
            self.moves["discard"] += 1
            return
        if self.capacities[tier] == 0:
            self._put(tier + 1, key)
            return
        if tier == len(self.tiers) - 1:
            self.last_tier_writes += 1
        for victim in self.tiers[tier].insert(key):
            self.moves[f"demote_from_{self.names[tier]}"] += 1
            self._put(tier + 1, victim)

    def occupancy(self) -> dict[str, int]:
        return {name: len(tier) for name, tier in zip(self.names, self.tiers)}


# Called once per request, after its blocks are admitted: request index, the
# request, the source tier of each reused prefix block (in prefix order, as
# seen before admission), and how many blocks its admission placed into the
# last tier (SSD writes), including blocks that skipped an empty middle tier.
RequestHook = Callable[[int, TraceRequest, list[int], int], None]


def replay_tiers(
    requests: Sequence[TraceRequest],
    capacities: Sequence[int],
    policy: str | Sequence[str] = "lru",
    namespace: str = "",
    *,
    keys: Sequence[Sequence[Hashable]] | None = None,
    block_tokens: int = 16,
    warmup: int = 0,
    admit_order: str = "prefix",
    on_request: RequestHook | None = None,
) -> dict:
    """Serialized exclusive three-tier replay under a chosen policy.

    ``keys`` are precomputed prefix-chain keys per request (for example from
    ``intern_prefix_keys``); without them ``prefix_keys(namespace)`` is used.
    ``admit_order`` is ``"prefix"`` (first block admitted first, as in v4, so
    the shared head of a prefix becomes the least recent) or
    ``"suffix_first"`` (last block first, so ancestors stay more recent than
    their descendants, like vLLM's free-block queue).
    """
    if warmup < 0 or warmup >= len(requests):
        raise ValueError("warmup must leave at least one measured request")
    if admit_order not in ("prefix", "suffix_first"):
        raise ValueError("admit_order must be 'prefix' or 'suffix_first'")
    if keys is not None and len(keys) != len(requests):
        raise ValueError("keys must have one entry per request")
    cache = TieredCache(capacities, policy)
    demand = reused = partial_tokens = requests_with_reuse = 0
    sources: Counter[str] = Counter()
    by_category: dict[str, Counter[str]] = {}
    by_turn: dict[str, Counter[str]] = {}
    moves_before_measurement: Counter[str] = Counter()
    for index, request in enumerate(requests):
        if index == warmup:
            moves_before_measurement = cache.moves.copy()
        request_keys = (keys[index] if keys is not None
                        else list(prefix_keys(request.block_hashes, namespace)))
        hit_tiers = []
        # Inspect a consistent pre-request snapshot; stop at the first miss.
        for key in request_keys:
            source = cache.locate(key)
            if source is None:
                break
            hit_tiers.append(source)

        if index >= warmup:
            demand += len(request_keys)
            reused += len(hit_tiers)
            requests_with_reuse += bool(hit_tiers)
            partial_tokens += request.input_length % block_tokens
            sources.update(cache.names[t] for t in hit_tiers)
            turn = "unknown" if request.turn is None else ("1" if request.turn == 1 else "2+")
            for table, label in ((by_category, request.category), (by_turn, turn)):
                row = table.setdefault(label, Counter())
                row["requests"] += 1
                row["blocks"] += len(request_keys)
                row["reused"] += len(hit_tiers)
                for t in hit_tiers:
                    row[cache.names[t]] += 1

        before = cache.last_tier_writes
        order = request_keys if admit_order == "prefix" else reversed(request_keys)
        for key in order:
            cache.admit(key)
        if on_request is not None:
            on_request(index, request, hit_tiers, cache.last_tier_writes - before)

    measured_requests = len(requests) - warmup

    def ratios(table: dict[str, Counter[str]]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for label, row in sorted(table.items()):
            entry: dict[str, float] = dict(row)
            entry["prefix_reuse_ratio"] = row["reused"] / row["blocks"] if row["blocks"] else 0.0
            out[label] = entry
        return out

    return {
        "scope": "serialized logical prefix-cache replay; not LLM inference or hardware measurement",
        "policy": dict(zip(cache.names, cache.policy_names)),
        "hierarchy": "exclusive three-tier; hits promote to tier 0, victims demote one tier",
        "admit_order": admit_order,
        "capacities_in_logical_blocks": dict(zip(cache.names, cache.capacities)),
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
        "by_category": ratios(by_category),
        "by_turn": ratios(by_turn),
        "excluded_partial_input_tokens": partial_tokens,
        "logical_cache_operations": dict(cache.moves - moves_before_measurement),
        "final_occupancy": cache.occupancy(),
        "not_measured": [
            "GPU demand-ready KV hit ratio", "KV access latency", "inference throughput",
            "maximum context length", "physical I/O bytes", "concurrent active-request behavior",
        ],
    }
