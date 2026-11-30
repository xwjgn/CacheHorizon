#!/usr/bin/env python3
"""Passed in an isolated, normally installed official vLLM 0.32.0+cpu environment.

Imports the real BlockPool classes, but still only tests CPU metadata with a
synthetic request. This is not a full engine or GPU integration test.
"""
from importlib.metadata import version
import json
from packaging.version import Version

assert Version(version("vllm")).base_version == "0.32.0"
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from probe_gpu_pool_isolated import exercise_pool

print(json.dumps({"kind": "installed-vLLM CPU metadata probe; not engine integration",
                  "vllm": version("vllm"), "gpu_executed": False,
                  "observations": exercise_pool(BlockPool, make_block_hash_with_group_id)}, indent=2))
