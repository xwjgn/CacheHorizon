# B3 GPU round 1 (RTX 5060 Ti, user's Windows machine)

Read-only runs in the existing cws env (torch 2.8.0+cu128, Transformers 4.57.1, Python 3.12.16), commit 3e8e261 of the PR #15/#17 branch.

- `b3_link.json`: env + pinned copy bandwidth (PCIe Gen4 x8, ~14.3 GB/s; both directions at once also total ~14.3 GB/s).
- `probe.json`: SDPA backends (no flash on Windows wheel), pinned allocator rounding (3 MiB+1 -> 4 MiB), WDDM idle usage.
- `b3_smoke.jsonl`: smoke phase, 8/8 ok. The archive retains the first 16 hex characters of each token SHA-256, which agree across all 8 points. B1–B3 traffic matches prediction byte for byte.
  `b3_smoke.compact.txt` is the CRC-verified relay it was expanded from.

The device can only relay text, so results are compacted there: floats to 6 significant digits, tokens_sha256 to
16 hex digits (`tokens_sha256_prefix16`), and per-layer spans aggregated per forward as `layer_forwards`
[{chunk, history, layers, seconds (sum over layers), min_seconds, max_seconds, first_seconds}] plus
`layer_seconds_total` (per layer, summed over forwards). Every relayed line was CRC32-checked.
