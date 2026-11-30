#!/usr/bin/env python3
"""Passed: real official factories in an isolated vLLM 0.32.0+cpu environment.

No model, GPU operation, SSD test or full scheduler is exercised.
"""
from importlib.metadata import version
import json
from types import SimpleNamespace
from packaging.specifiers import SpecifierSet
from packaging.version import Version

assert Version(version("vllm")).base_version == "0.32.0"
assert Version(version("transformers")) in SpecifierSet(">=5.16.1,<5.20.0")
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory

Policy = CachePolicyFactory.get_cache_policy_cls("ProbeCachePolicy", "probe_plugins")
policy = Policy(cache_capacity=2)
assert policy.__class__.__name__ == "ProbeCachePolicy"

config = {"type": "ProbeSecondaryTier", "module_path": "probe_plugins", "custom_param": 7}
cpu_bytes = bytearray(32)
primary = memoryview(cpu_bytes).cast("B", shape=[2, 16])
tier = SecondaryTierFactory.create_secondary_tier(config, primary, SimpleNamespace())
assert tier.__class__.__name__ == "ProbeSecondaryTier"
assert tier.block_size_bytes == 16

# Negative control: this is not the official secondary-tier loading key.
bad = {"type": "ProbeSecondaryTier", "fs_backend_module_path": "probe_plugins"}
try:
    SecondaryTierFactory.get_tier_class(bad)
except ValueError as exc:
    assert "module_path" in str(exc)
    bad_rejected = True
else:
    raise AssertionError("Unexpected accepted legacy/incorrect loader key")

# Built-in secondary-tier type has priority over module_path.
Builtin = SecondaryTierFactory.get_tier_class({"type": "fs", "module_path": "probe_plugins"})
assert Builtin.__name__ == "FileSystemTierManager"
tier.shutdown()
print(json.dumps({"kind": "installed-vLLM official factory import/constructor probe",
                  "vllm": version("vllm"), "transformers": version("transformers"),
                  "policy_class": Policy.__module__ + "." + Policy.__name__,
                  "tier_class": tier.__class__.__module__ + "." + tier.__class__.__name__,
                  "wrong_key_rejected": bad_rejected,
                  "builtin_fs_precedence": Builtin.__name__,
                  "gpu_executed": False, "ssd_exercised": False}, indent=2))
