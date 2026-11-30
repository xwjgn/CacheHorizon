"""Shared, framework-independent core of CacheHorizon (standard library only).

Modules so far:

* ``identity``  -- namespaces, prefix-chain keys, generational block handles
* ``tiers``     -- tiers, resource owners and the ``TierBackend`` protocol
* ``metadata``  -- logical block metadata and the replica table
* ``lifecycle`` -- references, copy-on-write and the migration state machine
* ``trace``     -- trace parsing and the three-tier logical LRU replay

This package has no dependency on torch, Transformers, vLLM, or a GPU runtime.
It records logical state and decides when physical space may be reclaimed;
the space itself belongs to ``proj21_storage``, the adapters or the framework
(docs/ARCHITECTURE.md section 3).
"""

__version__ = "0.1.0"
