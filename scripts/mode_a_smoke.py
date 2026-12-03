"""Run one vLLM 0.32 engine with deterministic shared and private prefixes.

Use distinct --output directories for native and tiered. Compare token_ids
request by request. These short serial requests test storage and correctness;
they are not a serving throughput benchmark.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time


def main():
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    import torch
    import vllm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--natural-input", type=Path, help="use three exact excerpts from this UTF-8 text")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tiered", action="store_true")
    modes.add_argument("--cpu-only", action="store_true")
    parser.add_argument(
        "--cold-readback",
        action="store_true",
        help="fsync, evict file pages, measure Linux worker read_bytes",
    )
    parser.add_argument(
        "--inspect-fences",
        action="store_true",
        help="read-only pinned-version diagnostic; requires probes_vllm on PYTHONPATH",
    )
    args = parser.parse_args()
    if args.inspect_fences and not args.tiered:
        parser.error("--inspect-fences requires --tiered")
    if args.cold_readback and not args.tiered:
        parser.error("--cold-readback requires --tiered")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    extra = dict(
        spec_name="TieringOffloadingSpec",
        cpu_bytes_to_use=24 * 2**20,
        blocks_per_chunk=1,
        trace_scheduler=True,
        eviction_policy="ReuseFirstLRU",
        cache_policy_module_path="proj21_vllm.policy",
        secondary_tiers=[
            dict(
                type="ExtentDiskTier",
                module_path="proj21_vllm.ssd",
                directory=str(root),
                capacity_bytes=160 * 2**20,
                cold_readback=args.cold_readback,
                events_path=str(root / "disk-events.jsonl"),
            )
        ],
    )
    if args.cpu_only:
        extra = {k: v for k, v in extra.items() if k != "secondary_tiers"}
        extra["spec_name"] = "CPUOffloadingSpec"
    use_connector = args.tiered or args.cpu_only
    config = (
        KVTransferConfig(
            kv_connector="RetentionFenceProbe" if args.inspect_fences else "HorizonOffloadingConnector",
            kv_role="kv_both",
            kv_connector_module_path=(
                "retention_fence_probe" if args.inspect_fences else "proj21_vllm.connector"
            ),
            kv_connector_extra_config=extra,
        )
        if use_connector
        else None
    )
    settings = dict(
        model=str(args.model.resolve()),
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=128,
        block_size=16,
        num_gpu_blocks_override=18,
        enable_prefix_caching=True,
        max_num_seqs=1,
        max_num_batched_tokens=128,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=42,
    )
    natural = None
    if args.natural_input is not None:
        from transformers import AutoTokenizer

        raw = args.natural_input.read_bytes()
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        text_ids = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False)
        if len(text_ids) < 600:
            raise ValueError("need at least 600 authentic source tokens")
        natural = dict(
            path=str(args.natural_input),
            sha256=hashlib.sha256(raw).hexdigest(),
            token_offsets=[(0, 81), (0, 97), (512, 593)],
            added_special_tokens=False,
        )
    (root / "config.json").write_text(
        json.dumps(
            dict(
                settings=settings,
                extra=extra if use_connector else None,
                vllm=vllm.__version__,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),
                checkpoint_revision=args.model.name,
                natural_input=natural,
            ),
            indent=2,
        )
    )
    llm = LLM(**settings, kv_transfer_config=config)
    output_length = 1 if args.inspect_fences else (8 if natural else 4)
    params = SamplingParams(max_tokens=output_length, temperature=0, ignore_eos=True)
    rng = random.Random(571)

    def prefix():
        return [rng.randrange(1000, 30000) for _ in range(80)]

    base = prefix()
    requests = [("cold", base + [701]), ("warm_shared", base + [702])]
    requests.extend((f"unique_{n}", prefix() + [703]) for n in range(8))
    requests.append(("reused_after_pressure", base + [704]))
    if natural:
        requests = [
            (f"document_{i}", text_ids[start:end]) for i, (start, end) in enumerate(natural["token_offsets"])
        ]
    with (root / "requests.jsonl").open("x", buffering=1) as f:
        for label, ids in requests:
            start = time.monotonic()
            out = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
            generated = list(out.outputs[0].token_ids)
            assert len(generated) == output_length
            if list(out.prompt_token_ids) != ids:
                raise ValueError("engine changed input IDs")
            f.write(
                json.dumps(
                    dict(
                        label=label,
                        req_id=out.request_id,
                        input_ids=ids,
                        input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        tokens=generated,
                        cached_tokens=out.num_cached_tokens,
                        seconds=time.monotonic() - start,
                    )
                )
                + "\n"
            )
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
