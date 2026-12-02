"""Mode B adapter for Transformers v5.24.1 (environment B; ARCHITECTURE section 4.4).

Modules: ``layer_slots`` (GPU layer slots as the allocator's GPU tier),
``transfer`` (every copy of the tiered cache and its statistics), ``cache``
(``TieredCache``: CPU master copy plus GPU slots, levels B0 to B3),
``residency`` and ``planner`` (B3's byte formulas and adaptive choice of the
resident layers and chunk size, standard library only) and ``bench`` (one
measured generation, for ``scripts/b3_bench.py``). Importing ``cache``,
``layer_slots``, ``transfer`` or ``bench`` needs torch; importing this
package, ``residency`` or ``planner`` does not. Also runs on Transformers
4.57.1 (the user's GPU machine), with ``past_key_values`` for ``cache``.
"""
