"""Shared, framework-independent core of CacheHorizon (standard library only).

Modules so far:

* ``identity``  -- namespaces, prefix-chain keys, generational block handles
* ``tiers``     -- tiers, resource owners and the ``TierBackend`` protocol
* ``metadata``  -- logical block metadata and the replica table
* ``lifecycle`` -- references, copy-on-write and the migration state machine
* ``allocator`` -- the unified logical allocation interface and migration transactions
* ``trace``     -- trace parsing/streaming and the three-tier logical replay
* ``policy``    -- replacement policies (LRU, LFU, ARC)
* ``scheduling`` -- recovery schedulers (demand_first, fixed_window, edf, deadline)
* ``sim``       -- the P1 discrete-event simulation of KV recovery
* ``telemetry`` -- one event structure, off / benchmark / debug recording
* ``hotness``   -- explainable heat of KV blocks per layer and head (T1)
* ``placement`` -- heat-ranked GPU/CPU/SSD placement plans (T2 policy)
* ``migration`` -- carrying a placement plan out through the allocator

This package has no dependency on torch, Transformers, vLLM, or a GPU runtime.
It records logical state and decides when physical space may be reclaimed;
the space itself belongs to ``proj21_storage``, the adapters or the framework
(docs/ARCHITECTURE.md section 3).
"""

__version__ = "0.1.0"
