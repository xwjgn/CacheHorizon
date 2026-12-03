"""Gather populated token-major block views directly into attention's K and V."""
from __future__ import annotations

import torch


def gather_kv(parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return owned contiguous [batch, heads, tokens, dim] tensors for a nonempty layer.

    The slot may be recycled immediately after the current stream reads it. Both
    outputs therefore own their storage, even for one token or one block. Only
    the two final outputs allocate layer-sized device storage.
    """
    first = parts[0]
    _, _, batch, heads, dim = first.shape
    shape = (batch, heads, sum(part.shape[0] for part in parts), dim)

    def gather_component(component: int) -> torch.Tensor:
        output = first.new_empty(shape)
        views = [part[:, component].permute(1, 2, 0, 3) for part in parts]
        torch.cat(views, dim=2, out=output)
        return output

    return gather_component(0), gather_component(1)
