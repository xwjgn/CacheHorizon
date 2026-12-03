"""Small, repeatable HTTP streaming experiment using anonymized token-length traces.

Usage: python scripts/mode_a_trace.py --mode native|builtin|tiered --model SNAPSHOT --output NEW_DIR
The paired private case changes only the first 16-token block of each request.
Cache salts isolate repetitions while preserving request token IDs across runs.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time


def workload(trace):
    rows = []
    for idx, line in enumerate(trace.read_text().splitlines()):
        r = json.loads(line)
        if 64 <= r["input_length"] <= 384 and 4 <= r["output_length"] <= 32:
            rows.append((idx, r))
        if len(rows) == 10:
            break
    if len(rows) != 10:
        raise ValueError("trace has fewer than 10 eligible rows")
    rng = random.Random(2718)
    first_ids = list(range(1000, 30000))
    rng.shuffle(first_ids)
    blocks = {}

    def encode(key):
        if key not in blocks:
            blocks[key] = [first_ids.pop(), *(rng.randrange(1000, 30000) for _ in range(15))]
        return blocks[key]

    events = []
    for idx, r in rows:
        count = (r["input_length"] + 15) // 16
        keys = [("block", h) for h in r["hash_ids"][:count]]
        missing = count - len(keys)
        keys.extend(("tail", idx, i) for i in range(missing))
        shared = [token for key in keys for token in encode(key)][: r["input_length"]]
        private = (encode(("private", idx)) + shared[16:])[: r["input_length"]]
        events.append(
            dict(
                row=idx,
                timestamp=r["timestamp"],
                output=r["output_length"],
                shared=shared,
                private=private,
                padded_blocks=missing,
            )
        )
    return events


async def measure(url, root, events, speedup, process):
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup; see {root / 'server.log'}")
            try:
                async with session.get(url + "/health") as response:
                    if response.status == 200:
                        break
            except aiohttp.ClientConnectionError:
                pass
            await asyncio.sleep(1)
        else:
            raise RuntimeError("server did not become healthy")

        async def request(ids, n, salt):
            sent = time.monotonic()
            data = dict(
                model="cachehorizon",
                prompt=ids,
                max_tokens=n,
                min_tokens=n,
                temperature=0,
                ignore_eos=True,
                stream=True,
                cache_salt=salt,
                return_token_ids=True,
                stream_options={"include_usage": True},
                add_special_tokens=False,
            )
            tokens, times, actual_prompt, usage, response_id = [], [], None, None, None
            async with session.post(url + "/v1/completions", json=data) as response:
                if response.status != 200:
                    raise RuntimeError((await response.text())[:1200])
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        break
                    body = json.loads(payload)
                    if "error" in body:
                        raise RuntimeError(body["error"])
                    response_id = body.get("id") or response_id
                    usage = body.get("usage") or usage
                    for choice in body.get("choices", []):
                        if choice.get("prompt_token_ids") is not None:
                            actual_prompt = choice["prompt_token_ids"]
                        delta = choice.get("token_ids") or []
                        if delta:
                            tokens.extend(delta)
                            times.extend([time.monotonic()] * len(delta))
            if (
                actual_prompt != ids
                or len(tokens) != n
                or usage["completion_tokens"] != n
                or usage["prompt_tokens"] != len(ids)
            ):
                raise ValueError(
                    f"server token accounting failed: prompt={None if actual_prompt is None else len(actual_prompt)}, output={len(tokens)}, usage={usage}"
                )
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            return dict(
                response_id=response_id,
                input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                tokens=tokens,
                input=len(ids),
                cached=cached,
                ttft=times[0] - sent,
                tpot=(times[-1] - times[0]) / (n - 1),
                first_token=times[0],
                last_token=times[-1],
                sent=sent,
                received=time.monotonic(),
            )

        await request([4321] * 64, 4, "cachehorizon-http-warmup")
        summary = []
        with (root / "requests.jsonl").open("x", buffering=1) as log:
            for rep in range(3):
                order = ("shared", "private") if rep % 2 == 0 else ("private", "shared")
                for case in order:
                    start = time.monotonic()

                    async def scheduled(e):
                        target = (e["timestamp"] - events[0]["timestamp"]) / speedup
                        await asyncio.sleep(max(0, start + target - time.monotonic()))
                        out = await request(e[case], e["output"], f"cachehorizon-trace-{case}-{rep}")
                        out.update(
                            case=case,
                            repeat=rep,
                            row=e["row"],
                            target_offset=target,
                            dispatch_lag=out["sent"] - start - target,
                        )
                        log.write(json.dumps(out) + "\n")
                        return out

                    rows = await asyncio.gather(*(scheduled(e) for e in events))
                    elapsed = max(row["received"] for row in rows) - start
                    total = sum(row["input"] for row in rows)
                    cached = sum(row["cached"] for row in rows)
                    gen = sum(len(row["tokens"]) for row in rows)
                    summary.append(
                        dict(
                            case=case,
                            repeat=rep,
                            arrivals=len(rows),
                            elapsed_s=elapsed,
                            generated=gen,
                            out_tokens_per_s=gen / elapsed,
                            cached_tokens=cached,
                            input_tokens=total,
                            cached_fraction=cached / total,
                            ttft_median_s=statistics.median(row["ttft"] for row in rows),
                            tpot_median_s=statistics.median(row["tpot"] for row in rows),
                            max_dispatch_lag_s=max(row["dispatch_lag"] for row in rows),
                        )
                    )
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["native", "builtin", "tiered"], required=True)
    parser.add_argument("--trace", type=Path, default=Path("data/samples/qwen_traceA_head1000.jsonl"))
    parser.add_argument("--speedup", type=float, default=200)
    parser.add_argument(
        "--batch-invariant", action="store_true", help="use vLLM's batch-invariant kernel path"
    )
    args = parser.parse_args()
    if args.speedup <= 0:
        parser.error("speedup must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    events = workload(args.trace)
    (root / "workload.json").write_text(json.dumps(events))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    argv = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(args.model.resolve()),
        "--served-model-name",
        "cachehorizon",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--max-model-len",
        "448",
        "--block-size",
        "16",
        "--num-gpu-blocks-override",
        "48",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "448",
        "--gpu-memory-utilization",
        "0.25",
        "--generation-config",
        "vllm",
        "--seed",
        "42",
    ]
    scratch = tempfile.TemporaryDirectory(dir=root, prefix="scratch-")
    if args.mode != "native":
        extra = dict(spec_name="CPUOffloadingSpec", cpu_bytes_to_use=48 * 2**20, blocks_per_chunk=1)
        config = dict(kv_connector="OffloadingConnector", kv_role="kv_both", kv_connector_extra_config=extra)
        if args.mode == "tiered":
            extra.update(
                spec_name="TieringOffloadingSpec",
                eviction_policy="ReuseFirstLRU",
                cache_policy_module_path="proj21_vllm.policy",
                trace_scheduler=True,
                secondary_tiers=[
                    dict(
                        type="ExtentDiskTier",
                        module_path="proj21_vllm.ssd",
                        directory=scratch.name,
                        capacity_bytes=256 * 2**20,
                        events_path=str(root / "disk-events.jsonl"),
                    )
                ],
            )
            config.update(
                kv_connector="HorizonOffloadingConnector", kv_connector_module_path="proj21_vllm.connector"
            )
        argv += ["--kv-transfer-config", json.dumps(config)]
    env = {**os.environ, "VLLM_BATCH_INVARIANT": "1" if args.batch_invariant else "0"}
    (root / "config.json").write_text(
        json.dumps(
            dict(
                args=argv,
                batch_invariant=args.batch_invariant,
                trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                speedup=args.speedup,
                workload_sha256=hashlib.sha256((root / "workload.json").read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )
    with (root / "server.log").open("x") as log:
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            result = asyncio.run(measure(f"http://127.0.0.1:{port}", root, events, args.speedup, proc))
            (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            scratch.cleanup()


if __name__ == "__main__":
    main()
