"""Logical identity: namespaces, prefix-chain keys and generational handles.

DEVELOPMENT.md section 3.1: a cache identity must separate the model and its
weights, the tokenizer/input context, KV precision and layout, the cache group
or layer, the prefix and the valid token range. Physical block numbers are
reused by their owners, so they are never a long-lived identity; handles carry
a generation so that a late event for an old occupant cannot hit a new one.

Pieces in this module:

* ``Namespace`` -- everything that must match before two KV blocks may be
  shared. Its ``key`` seeds every prefix chain.
* ``prefix_keys`` / ``chain_key`` -- a block's key covers its whole preceding
  prefix (moved here from ``trace.py``; outputs are unchanged).
* ``BlockHandle`` / ``HandleTable`` -- core's logical handles: a reusable index
  plus a generation and the namespace key.
* ``SlotGenerations`` -- generation tags for slot numbers owned by someone else
  (vLLM block ids, HF layer slots), which core only observes.

The token range of a block lives in ``metadata.BlockMeta`` because it grows
with ``append``; the prefix key is fixed once a block is sealed.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
import json
from typing import Generic, TypeVar

__all__ = [
    "CoreError", "StaleHandleError", "Namespace", "chain_key", "prefix_keys",
    "BlockHandle", "HandleTable", "SlotRef", "SlotGenerations",
]

NAMESPACE_SCHEMA = "proj21-namespace/v1"


class CoreError(Exception):
    """Base class of every error raised by proj21_core."""


class StaleHandleError(CoreError, LookupError):
    """A handle or slot tag whose generation is no longer current."""


@dataclass(frozen=True, slots=True)
class Namespace:
    """What must be identical before KV states may be reused.

    ``model`` and ``weights_revision`` pin the weights; ``tokenizer`` pins the
    input context (tokenizer id and revision, chat template if it changes the
    tokens); ``kv_dtype`` and ``kv_layout`` pin precision and physical layout;
    ``block_tokens`` fixes where block boundaries fall, which every prefix key
    depends on; ``cache_group`` is the vLLM KV cache group (or an HF layer
    group); ``layer`` is ``None`` when one block spans every layer of the
    group, and a layer index when a block holds a single layer (mode B).
    ``extras`` carries framework-specific isolation such as a LoRA adapter,
    RoPE scaling, multimodal input hashes or a cache salt (section 3.1); it is
    stored sorted, so the order it is given in does not matter.
    """

    model: str
    weights_revision: str
    tokenizer: str
    kv_dtype: str
    kv_layout: str
    block_tokens: int
    cache_group: str = "0"
    layer: int | None = None
    extras: tuple[tuple[str, str], ...] = ()
    key: str = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("model", "weights_revision", "tokenizer", "kv_dtype", "kv_layout", "cache_group"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Namespace.{name} must be a non-empty string")
        if isinstance(self.block_tokens, bool) or not isinstance(self.block_tokens, int) or self.block_tokens <= 0:
            raise ValueError("Namespace.block_tokens must be a positive integer")
        if self.layer is not None and (
            isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0
        ):
            raise ValueError("Namespace.layer must be None or a nonnegative integer")
        extras = self.extras.items() if isinstance(self.extras, Mapping) else self.extras
        pairs = tuple(sorted((str(k), str(v)) for k, v in extras))
        names = [k for k, _ in pairs]
        if len(names) != len(set(names)):
            raise ValueError("Namespace.extras has a repeated key")
        if any(not k for k in names):
            raise ValueError("Namespace.extras keys must be non-empty")
        object.__setattr__(self, "extras", pairs)
        object.__setattr__(self, "key", "ns1:" + hashlib.sha256(self.canonical().encode()).hexdigest()[:32])

    def canonical(self) -> str:
        """Stable JSON text of every identity field; ``key`` is its digest."""
        return json.dumps({
            "schema": NAMESPACE_SCHEMA,
            "model": self.model,
            "weights_revision": self.weights_revision,
            "tokenizer": self.tokenizer,
            "kv_dtype": self.kv_dtype,
            "kv_layout": self.kv_layout,
            "block_tokens": self.block_tokens,
            "cache_group": self.cache_group,
            "layer": self.layer,
            "extras": [list(pair) for pair in self.extras],
        }, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def with_layer(self, layer: int | None) -> Namespace:
        """The same namespace narrowed to one layer (or widened with ``None``)."""
        return Namespace(self.model, self.weights_revision, self.tokenizer, self.kv_dtype,
                         self.kv_layout, self.block_tokens, self.cache_group, layer, self.extras)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> Namespace:
        """Build from a config table (TOML); unknown keys are rejected."""
        allowed = {"model", "weights_revision", "tokenizer", "kv_dtype", "kv_layout",
                   "block_tokens", "cache_group", "layer", "extras"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown namespace fields: {sorted(unknown)}")
        values = dict(data)
        if "cache_group" in values:
            values["cache_group"] = str(values["cache_group"])
        return cls(**values)  # type: ignore[arg-type]


def _namespace_text(namespace: str | Namespace) -> str:
    return namespace.key if isinstance(namespace, Namespace) else namespace


def chain_key(parent: str | None, block_hash: object, namespace: str | Namespace) -> str:
    """Key of one block given its parent's key (``None`` for the first block).

    The namespace only seeds the chain, so ``namespace`` is ignored when a
    parent key is given; ``prefix_keys`` is ``chain_key`` applied in order.
    """
    if parent is None:
        seed = hashlib.sha256(_namespace_text(namespace).encode()).digest()
    else:
        seed = bytes.fromhex(parent)
    return hashlib.sha256(seed + b"\0" + str(block_hash).encode()).hexdigest()


def prefix_keys(hashes: Iterable[object], namespace: str | Namespace) -> Iterator[str]:
    """Include the full preceding prefix in every block identity.

    Identical text blocks after different prefixes must not share KV states.
    A namespace separates datasets/model configurations/layouts. A string
    namespace gives exactly the keys of the v4 validation package; a
    ``Namespace`` is used through its ``key``.
    """
    parent = hashlib.sha256(_namespace_text(namespace).encode()).digest()
    for block_hash in hashes:
        parent = hashlib.sha256(parent + b"\0" + str(block_hash).encode()).digest()
        yield parent.hex()


@dataclass(frozen=True, slots=True, order=True)
class BlockHandle:
    """Core's long-lived name for one logical KV block.

    ``index`` is reused after the block is destroyed; ``generation`` grows
    each time, so a handle kept past its block's lifetime is detected as
    stale. ``namespace`` is the ``Namespace.key`` the block was created in.
    """

    index: int
    generation: int
    namespace: str

    def __str__(self) -> str:
        return f"block#{self.index}.g{self.generation}"


T = TypeVar("T")


class HandleTable(Generic[T]):
    """Dense table of live values addressed by generational handles.

    Not thread-safe: every caller runs on the owner's serial path.
    """

    __slots__ = ("_values", "_generations", "_namespaces", "_free", "_live")

    def __init__(self) -> None:
        self._values: list[T | None] = []
        self._generations: list[int] = []
        self._namespaces: list[str | None] = []
        self._free: list[int] = []
        self._live = 0

    def issue(self, namespace: str, value: T) -> BlockHandle:
        if self._free:
            index = self._free.pop()
        else:
            index = len(self._values)
            self._values.append(None)
            self._generations.append(0)
            self._namespaces.append(None)
        self._values[index] = value
        self._namespaces[index] = namespace
        self._live += 1
        return BlockHandle(index, self._generations[index], namespace)

    def _check(self, handle: BlockHandle) -> int:
        index = handle.index
        if not (0 <= index < len(self._values)) or self._namespaces[index] is None:
            raise StaleHandleError(f"{handle} is not live")
        if self._generations[index] != handle.generation:
            raise StaleHandleError(
                f"{handle} is stale: slot {index} is at generation {self._generations[index]}")
        if self._namespaces[index] != handle.namespace:
            raise StaleHandleError(f"{handle} names namespace {handle.namespace!r}, "
                                   f"slot holds {self._namespaces[index]!r}")
        return index

    def get(self, handle: BlockHandle) -> T:
        return self._values[self._check(handle)]  # type: ignore[return-value]

    def is_live(self, handle: BlockHandle) -> bool:
        try:
            self._check(handle)
        except StaleHandleError:
            return False
        return True

    def retire(self, handle: BlockHandle) -> T:
        """Free the slot; the next handle issued for it has a newer generation."""
        index = self._check(handle)
        value = self._values[index]
        self._values[index] = None
        self._namespaces[index] = None
        self._generations[index] += 1
        self._free.append(index)
        self._live -= 1
        return value  # type: ignore[return-value]

    def handles(self) -> Iterator[BlockHandle]:
        for index, namespace in enumerate(self._namespaces):
            if namespace is not None:
                yield BlockHandle(index, self._generations[index], namespace)

    def __len__(self) -> int:
        return self._live


@dataclass(frozen=True, slots=True)
class SlotRef:
    """A slot number of an external owner tagged with its generation."""

    slot: int
    generation: int


class SlotGenerations:
    """Generation counters for slot numbers that another component reuses.

    Core does not allocate or free these slots (for example vLLM BlockPool
    block ids); the adapter calls ``bump`` when it observes the owner free or
    reassign a slot. Events captured earlier carry an older ``SlotRef`` and
    fail ``check``, so they cannot be applied to the new occupant.
    """

    __slots__ = ("_generations",)

    def __init__(self) -> None:
        self._generations: dict[int, int] = {}

    def tag(self, slot: int) -> SlotRef:
        if slot < 0:
            raise ValueError("slot numbers are nonnegative")
        return SlotRef(slot, self._generations.get(slot, 0))

    def bump(self, slot: int) -> SlotRef:
        if slot < 0:
            raise ValueError("slot numbers are nonnegative")
        self._generations[slot] = self._generations.get(slot, 0) + 1
        return SlotRef(slot, self._generations[slot])

    def is_current(self, ref: SlotRef) -> bool:
        return self._generations.get(ref.slot, 0) == ref.generation

    def check(self, ref: SlotRef) -> None:
        if not self.is_current(ref):
            raise StaleHandleError(
                f"slot {ref.slot} generation {ref.generation} is stale "
                f"(current {self._generations.get(ref.slot, 0)})")
