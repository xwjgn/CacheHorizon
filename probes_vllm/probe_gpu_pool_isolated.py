#!/usr/bin/env python3
"""Run selected, unmodified v0.32.0 metadata classes in source isolation.

This is NOT a vLLM import, engine integration, GPU-memory test or performance
test. No torch/vLLM installation is needed. The selected class/function bodies
come from checksum-verified source. Imports are replaced by stdlib bindings;
annotations are postponed. Events and metrics are disabled. A SimpleNamespace
request supplies already-computed hashes. Only equal hash/block sizes are used.
"""
from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import logging
from pathlib import Path
import sys
import types
from typing import NewType

PIN = "5df63a7203cdb9328d824a27b682e77c7b9928be"
SOURCES = {
    "vllm/v1/core/kv_cache_utils.py": "af4164bca819f1cdc416077522a7019936fd38a523a482283eb91b08dae0e57a",
    "vllm/v1/core/block_pool.py": "6d1e0d89b43e3b2ae396906b9c2f0551dbe192b60d05f8c1ca2d93a91bbbeea3",
}


def load_nodes(path: Path, names: set[str], namespace: dict) -> list[dict]:
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in selected} == names
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *selected], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    return [{"name": n.name, "lines": [n.lineno, n.end_lineno]} for n in selected]


def exercise_pool(BlockPool, make_hash) -> dict:
    pool = BlockPool(num_gpu_blocks=5, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(4)  # block 0 is the null sentinel
    req = types.SimpleNamespace(block_hashes=[f"key-{i}".encode() for i in range(4)])
    pool.cache_full_blocks(req, blocks, 0, 4, 16, 0)
    pool.free_blocks(blocks)
    order = lambda: [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    before = order()
    free_before = pool.get_num_free_blocks()
    hot = blocks[0]
    assert hot.ref_cnt == 0 and not hot.is_null and hot.block_hash is not None

    # Candidate metadata refresh, synchronously on a scheduler-owned pool.
    # Balanced touch/free, no yield, no long-lived pin, no queue pointer edits.
    pool.touch([hot])
    try:
        assert hot.ref_cnt == 1
        assert pool.get_num_free_blocks() == free_before - 1
    finally:
        pool.free_blocks([hot])

    after = order()
    assert before == [1, 2, 3, 4]
    assert after == [2, 3, 4, 1]
    assert pool.get_num_free_blocks() == free_before == 4
    assert hot.ref_cnt == 0
    victim = pool.get_new_blocks(1)[0]
    assert victim.block_id == 2
    assert pool.cached_block_hash_to_block.get_one_block(make_hash(b"key-0", 0)) is hot
    assert pool.cached_block_hash_to_block.get_one_block(make_hash(b"key-1", 0)) is None

    # Explicit invalidation is different: it removes hash lookup metadata,
    # without selecting the next allocation victim or freeing active blocks.
    free_before_invalidation = pool.get_num_free_blocks()
    queue_before_invalidation = order()
    pool.evict_blocks({hot.block_id})
    assert pool.get_num_free_blocks() == free_before_invalidation
    assert order() == queue_before_invalidation
    assert pool.cached_block_hash_to_block.get_one_block(make_hash(b"key-0", 0)) is None
    assert hot.ref_cnt == 0
    assert victim.ref_cnt == 1

    return {
        "queue_before_refresh": before,
        "queue_after_balanced_touch_free": after,
        "free_blocks_before_and_after_refresh": [free_before, 4],
        "next_allocation_victim": victim.block_id,
        "hot_block_survived_next_allocation": True,
        "refresh_leaked_references": False,
        "invalidation_changed_free_count_or_queue_order": False,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent / "upstream")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    hashes = {}
    for rel, expected in SOURCES.items():
        digest = hashlib.sha256((args.source_dir / rel).read_bytes()).hexdigest()
        assert expected and digest == expected, (rel, expected, digest)
        hashes[rel] = digest

    m = types.ModuleType("proj21_source_isolated_pool")
    sys.modules[m.__name__] = m
    ns = m.__dict__
    ns.update(dataclass=dataclasses.dataclass, field=dataclasses.field,
              MEDIUM_GPU="GPU", logger=logging.getLogger("isolated_probe"),
              BlockHash=NewType("BlockHash", bytes),
              BlockHashWithGroupId=NewType("BlockHashWithGroupId", bytes))
    nodes = {}
    nodes["kv_cache_utils.py"] = load_nodes(args.source_dir / "vllm/v1/core/kv_cache_utils.py", {
        "KVCacheBlock", "FreeKVCacheBlockQueue", "make_block_hash_with_group_id",
        "get_block_hash", "get_group_id", "resolve_block_hashes"}, ns)
    nodes["block_pool.py"] = load_nodes(args.source_dir / "vllm/v1/core/block_pool.py", {
        "BlockHashToBlockMap", "BlockPool"}, ns)
    result = {
        "status": "passed", "kind": "source-isolated CPU metadata mechanism probe",
        "tag": "v0.32.0", "commit": PIN,
        "vllm_imported": False, "gpu_executed": False,
        "selected_source_sha256": hashes, "selected_definitions": nodes,
        "isolation": ["stdlib/type bindings replace source imports",
                      "postponed annotations; class and method bodies unchanged",
                      "metrics and events disabled", "SimpleNamespace request with synthetic hashes",
                      "no scheduler loop, admission, async DMA or CUDA graph exercised"],
        "observations": exercise_pool(ns["BlockPool"], ns["make_block_hash_with_group_id"]),
        "conclusion": "Balanced touch/free can move a cached idle block to the free-queue tail without a lasting reference or capacity loss in this isolated mechanism; full engine correctness remains unverified."
    }
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(encoded)
    print(encoded)


if __name__ == "__main__":
    main()
