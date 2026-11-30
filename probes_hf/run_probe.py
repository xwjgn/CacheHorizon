#!/usr/bin/env python3
"""Run tiny, random-weight HF v5.24.1 integration checks without network or GPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback
from datetime import datetime, timezone

# Config/model constructors are used; no tokenizer, Hub ID, or weights are loaded.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
import transformers
from transformers import (
    DynamicCache,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from probe_cache import ProbeCache


PROMPT_LENGTH = 19
PREFIX_LENGTH = 6
CHUNK_SIZE = 7
NEW_TOKENS = 6
ATOL = 1e-6
RTOL = 1e-5
SEED = 314159


def tensor_comparison(a: torch.Tensor, b: torch.Tensor) -> dict:
    same_shape = a.shape == b.shape
    return {
        "same_shape": same_shape,
        "exact_equal": same_shape and bool(torch.equal(a, b)),
        "allclose": same_shape and bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL)),
        "max_abs_difference": float((a - b).abs().max()) if same_shape else None,
        "shape": list(a.shape),
    }


def model_factory(name: str):
    torch.manual_seed(SEED)
    shared = dict(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=None,
        use_cache=True,
    )
    if name == "llama":
        config = LlamaConfig(**shared)
        cls = LlamaForCausalLM
    else:
        config = Qwen3Config(**shared, use_sliding_window=False)
        cls = Qwen3ForCausalLM
    config._attn_implementation = "eager"
    return cls(config).eval().to(device="cpu", dtype=torch.float32)


def run_one(model, input_ids, kind: str, chunk_size: int | None, prefix_length: int):
    cache = (
        ProbeCache(model.config.num_hidden_layers)
        if kind == "custom"
        else DynamicCache(config=model.config)
    )
    calls: list[dict] = []
    phase = {"name": "prefix" if prefix_length else "generate"}

    def observe(module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args:
            ids = args[0]
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("position_ids")
        passed_cache = kwargs.get("cache")
        calls.append(
            {
                "phase": phase["name"],
                "input_tokens": int(ids.shape[-1]),
                "mask_shape": list(mask.shape) if mask is not None else None,
                "position_ids": positions.tolist() if positions is not None else None,
                "cache_class": type(passed_cache).__name__,
                "same_cache_object": passed_cache is cache,
                "cache_length_before": int(passed_cache.get_seq_length()),
            }
        )

    hook = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        with torch.inference_mode():
            if prefix_length:
                if isinstance(cache, ProbeCache):
                    cache.set_phase("prefix")
                model(
                    input_ids=input_ids[:, :prefix_length],
                    attention_mask=torch.ones_like(input_ids[:, :prefix_length]),
                    cache=cache,
                    use_cache=True,
                    return_dict=True,
                )
            phase["name"] = "generate"
            if isinstance(cache, ProbeCache):
                cache.set_phase("generate")
            output = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                cache=cache,
                cache_implementation=None,
                prefill_chunk_size=chunk_size,
                disable_compile=True,
                use_cache=True,
                do_sample=False,
                num_beams=1,
                max_new_tokens=NEW_TOKENS,
                return_dict_in_generate=True,
                output_logits=True,
                eos_token_id=None,
                pad_token_id=0,
            )
    finally:
        hook.remove()

    remaining = input_ids.shape[1] - prefix_length
    prefill_chunks = (
        [remaining]
        if chunk_size is None
        else [min(chunk_size, remaining - i) for i in range(0, remaining, chunk_size)]
    )
    expected_generate_calls = prefill_chunks + [1] * (NEW_TOKENS - 1)
    expected_length = input_ids.shape[1] + NEW_TOKENS - 1
    generation_calls = [call for call in calls if call["phase"] == "generate"]
    actual_generate_calls = [call["input_tokens"] for call in generation_calls]
    layer_lengths = [int(layer.get_seq_length()) for layer in cache.layers]
    expected_layer_appends = ([prefix_length] if prefix_length else []) + expected_generate_calls
    layer_traces = []
    if isinstance(cache, ProbeCache):
        for index in range(model.config.num_hidden_layers):
            events = [event for event in cache.events if event["layer_index"] == index]
            actual = [event["append_tokens"] for event in events]
            layer_traces.append(
                {
                    "layer_index": index,
                    "append_tokens": actual,
                    "expected_append_tokens": expected_layer_appends,
                    "append_trace_matches": actual == expected_layer_appends,
                    "all_received_kwargs_keyword": all(event["received_kwargs_keyword"] for event in events),
                    "length_transitions_valid": all(event["before"] + event["append_tokens"] == event["after"] for event in events),
                }
            )
    checks = {
        "expected_model_call_shapes": actual_generate_calls == expected_generate_calls,
        "same_cache_passed_to_every_forward": all(call["same_cache_object"] for call in calls),
        "same_cache_returned": output.cache is cache,
        "all_layer_lengths_correct": all(length == expected_length for length in layer_lengths),
        "generation_length_correct": output.sequences.shape[1] == input_ids.shape[1] + NEW_TOKENS,
        "logits_count_correct": len(output.logits) == NEW_TOKENS,
        "custom_layer_traces_correct": all(item["append_trace_matches"] and item["all_received_kwargs_keyword"] and item["length_transitions_valid"] for item in layer_traces),
    }
    report = {
        "cache_kind": kind,
        "cache_class": type(cache).__name__,
        "chunk_size": chunk_size,
        "prefix_length": prefix_length,
        "generated_tokens": output.sequences[:, input_ids.shape[1] :].tolist(),
        "final_sequence_length": int(output.sequences.shape[1]),
        "expected_cache_length": expected_length,
        "final_cache_layer_lengths": layer_lengths,
        "generate_input_chunks": actual_generate_calls,
        "expected_generate_input_chunks": expected_generate_calls,
        "forward_calls": calls,
        "custom_layer_traces": layer_traces,
        "custom_update_events": cache.events if isinstance(cache, ProbeCache) else [],
        "checks": checks,
        "passed": all(checks.values()),
    }
    return report, output, cache


def compare_runs(reference, candidate):
    _, ref_output, ref_cache = reference
    _, out, cache = candidate
    logits = [tensor_comparison(a, b) for a, b in zip(ref_output.logits, out.logits)]
    kv = [
        {
            "layer_index": i,
            "keys": tensor_comparison(a.keys, b.keys),
            "values": tensor_comparison(a.values, b.values),
        }
        for i, (a, b) in enumerate(zip(ref_cache.layers, cache.layers))
    ]
    same_tokens = bool(torch.equal(ref_output.sequences, out.sequences))
    passed = (
        same_tokens
        and len(logits) == NEW_TOKENS
        and all(item["allclose"] for item in logits)
        and all(item["keys"]["allclose"] and item["values"]["allclose"] for item in kv)
    )
    return {
        "greedy_sequences_equal": same_tokens,
        "logits": logits,
        "all_logits_exact_equal": all(item["exact_equal"] for item in logits),
        "max_logit_abs_difference": max(item["max_abs_difference"] for item in logits),
        "cached_kv": kv,
        "passed": passed,
    }


def check_audited_sources():
    manifest = Path(__file__).with_name("audited_source_checksums.json")
    records = json.loads(manifest.read_text())
    package_root = Path(transformers.__file__).parent
    output = []
    for record in records:
        relative = record["path"].removeprefix("src/transformers/")
        target = package_root / relative
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        output.append(
            {
                "path": record["path"],
                "expected_sha256": record["sha256"],
                "actual_sha256": actual,
                "matches_audited_commit": actual == record["sha256"],
            }
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("runtime_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
    source_checks = check_audited_sources()
    report = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "CPU runtime interface verification, not GPU offloading or long-context performance validation",
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "venv_prefix": sys.prefix,
            "base_prefix": sys.base_prefix,
            "isolated_venv": sys.prefix != sys.base_prefix,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "nvidia_smi_path": shutil.which("nvidia-smi"),
            "nvidia_device_files": list(map(str, Path("/dev").glob("nvidia*"))),
            "gpu_execution": "skipped; CPU-only wheel and no NVIDIA device exposure observed",
            "dependencies": dict(sorted(versions.items(), key=lambda item: item[0].lower())),
        },
        "settings": {
            "device": "cpu",
            "dtype": "float32",
            "attention_implementation": "eager",
            "threads": 1,
            "seed": SEED,
            "prompt_length": PROMPT_LENGTH,
            "prefix_length_in_resume_case": PREFIX_LENGTH,
            "chunk_size": CHUNK_SIZE,
            "new_tokens": NEW_TOKENS,
            "atol": ATOL,
            "rtol": RTOL,
            "weights": "random initialization; no pretrained weights or tokenizer downloaded",
        },
        "audited_transformers_commit": "e68083bdf4035ba6d75976a3b7ce15c98a61f278",
        "installed_source_checks": source_checks,
        "version_and_source_match": transformers.__version__ == "5.24.1" and all(item["matches_audited_commit"] for item in source_checks),
        "cases": [],
        "limitations": [
            "CPU-only, random tiny configurations, float32 eager attention, batch 1, greedy generation.",
            "The custom Cache is a contract probe retaining full CPU tensors; it is not a CPU-master/GPU-slot allocator.",
            "No H2D/D2H, pinned memory, GPU slot reuse, SSD I/O, real-model weights, long-context capacity or throughput was tested.",
            "No torch.compile, CUDA Graph, beam/speculative decoding, sliding-window, mixed batch, or multi-GPU compatibility claim.",
            "The last selected generated token has not itself been forwarded; the cache length is prompt + new_tokens - 1.",
            "Success in this pinned version is not a long-term stable third-party extension guarantee.",
            "No vLLM is installed here; HF 5.24.1 and a vLLM environment requiring Transformers < 5.20 remain separate.",
        ],
    }
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
    input_ids = torch.randint(3, 97, (1, PROMPT_LENGTH), generator=generator)
    report["input_ids"] = input_ids.tolist()
    for name in ("llama", "qwen3"):
        for prefix_length in (0, PREFIX_LENGTH):
            case = {"model_family": name, "scenario": "fresh" if not prefix_length else "resume_existing_cache"}
            try:
                model = model_factory(name)
                case["model_config"] = model.config.to_dict()
                baseline = run_one(model, input_ids, "native", None, prefix_length)
                native_chunked = run_one(model, input_ids, "native", CHUNK_SIZE, prefix_length)
                custom_chunked = run_one(model, input_ids, "custom", CHUNK_SIZE, prefix_length)
                case["runs"] = {
                    "native_full_prefill": baseline[0],
                    "native_chunked_prefill": native_chunked[0],
                    "custom_chunked_prefill": custom_chunked[0],
                }
                case["comparisons"] = {
                    "native_full_vs_native_chunked": compare_runs(baseline, native_chunked),
                    "native_full_vs_custom_chunked": compare_runs(baseline, custom_chunked),
                    "native_chunked_vs_custom_chunked": compare_runs(native_chunked, custom_chunked),
                }
                case["passed"] = all(item["passed"] for item in case["runs"].values()) and all(item["passed"] for item in case["comparisons"].values())
            except Exception as exc:
                case["passed"] = False
                case["error"] = repr(exc)
                case["traceback"] = traceback.format_exc()
            report["cases"].append(case)
            print(json.dumps({"case": name + "/" + case["scenario"], "passed": case["passed"], "error": case.get("error")}), flush=True)
    report["passed"] = report["version_and_source_match"] and all(case["passed"] for case in report["cases"])
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": report["passed"], "results": str(args.output)}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
