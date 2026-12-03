"""An intentionally CPU-only Cache extension used to probe the HF interface.

This is a correctness probe, not the proposed tiered allocator or GPU-slot
implementation. It retains full tensors on the compute device (CPU here).
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import Cache, CacheLayerMixin


class ProbeLayer(CacheLayerMixin):
    """Implement the CacheLayerMixin contract and record every real update."""

    is_compileable = False
    is_croppable = False
    is_sliding = False

    def __init__(self, layer_index: int, events: list[dict], phase: dict):
        super().__init__()
        self.layer_index = layer_index
        self.events = events
        self.phase = phase

    def lazy_initialization(
        self, key_states: torch.Tensor, value_states: torch.Tensor
    ) -> None:
        if key_states.device.type != "cpu" or value_states.device.type != "cpu":
            raise ValueError("This interface probe deliberately supports CPU only")
        self.device = key_states.device
        self.keys = key_states.new_empty((*key_states.shape[:-2], 0, key_states.shape[-1]))
        self.values = value_states.new_empty(
            (*value_states.shape[:-2], 0, value_states.shape[-1])
        )
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        before = self.get_seq_length()
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        assert self.keys is not None and self.values is not None
        added = int(key_states.shape[-2])
        self.keys = torch.cat((self.keys, key_states), dim=-2)
        self.values = torch.cat((self.values, value_states), dim=-2)
        self.events.append(
            {
                "phase": self.phase["name"],
                "layer_index": self.layer_index,
                "before": before,
                "append_tokens": added,
                "after": self.get_seq_length(),
                "key_shape": list(self.keys.shape),
                "value_shape": list(self.values.shape),
                "device": str(self.keys.device),
                "dtype": str(self.keys.dtype),
                "extra_positional_count": len(args),
                "extra_keyword_names": sorted(kwargs),
                "received_kwargs_keyword": "kwargs" in kwargs,
            }
        )
        return self.keys, self.values

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.get_seq_length() + int(query_length), 0

    def get_seq_length(self) -> int:
        if not self.is_initialized or self.keys is None:
            return 0
        return int(self.keys.shape[-2])

    def get_max_length(self) -> int:
        return -1


class ProbeCache(Cache):
    """An actual third-party Cache subclass, with third-party layer subclasses."""

    def __init__(self, num_layers: int):
        self.events: list[dict] = []
        self.phase = {"name": "initial"}
        layers = [ProbeLayer(i, self.events, self.phase) for i in range(num_layers)]
        super().__init__(layers=layers, offloading=False)

    def set_phase(self, name: str) -> None:
        self.phase["name"] = name
