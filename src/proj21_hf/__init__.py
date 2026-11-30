"""Mode B adapter for Transformers v5.24.1 (environment B; ARCHITECTURE section 4.4).

Modules: ``layer_slots`` (GPU layer slots as the allocator's GPU tier) and
``cache`` (``TieredCache``: CPU master copy plus GPU slots, levels B0 and B1).
Importing a submodule needs torch; importing this package does not.
"""
