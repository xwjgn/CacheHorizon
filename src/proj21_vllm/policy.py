"""Out-of-tree CPU policy for the vLLM 0.32.0 primary offload tier."""

from vllm.v1.kv_offload.cpu.policies.base import order_request_keys
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy


class ReuseFirstLRU(LRUCachePolicy):
    """On request completion, rank reused prefix chunks above newly inserted chunks.

    Both groups preserve upstream prefix ordering. The parent owns transfer
    pins and atomic eviction. No extra reference is acquired by this policy.
    """

    def on_request_finished(self, key_groups, insertion_only_keys, reused_keys, req_context):
        ordered = order_request_keys(key_groups, req_context)
        super().touch((key for key in ordered if key not in reused_keys), req_context)
        super().touch((key for key in ordered if key in reused_keys), req_context)
