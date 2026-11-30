"""Factory-loaded plugin examples for a separate vLLM v0.32.0 CPU environment.

ProbeSecondaryTier is the official in-memory example under an external name.
It is deliberately NOT an SSD backend and must not be reported as disk I/O.
"""
from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager


class ProbeCachePolicy(LRUCachePolicy):
    pass


class ProbeSecondaryTier(ExampleSecondaryTierManager):
    pass
