# B3 GPU r3 (RTX 5060 Ti, user's Windows PC)

- Commit 8d3eb6402b6987080bf301978c3f9f481ac59a69, worktree clean (patch_bench2.py printed "nothing to patch").
- Env: Python 3.12.16, torch 2.8.0+cu128, transformers 4.57.1, CUDA 12.8; budget 10 GiB (set_per_process_memory_fraction); SDPA pinned to mem-efficient.

## calibration (2026-12-01 14:44:44 to 14:50:38 UTC)
- `b3_calibration.jsonl`: 36 rows, expanded from the relayed compact text `b3_calibration.compact.txt`
  (per-line CRC32 all pass; END sha256 e3afede39257278a4da89ff8aa1c0514710eb87fe86a7556b866e69bd0fd426e matches).
- 29 ok, 7 oom (all T=12288: native at every C, B3 spread:36 at C=4096/8192). Traffic had 0 mismatches. Of 12 token groups, 7 matched a successful native reference, 3 agreed across variants only, and 2 lacked a reference and a second successful configuration.
- `gpu_process_memory` per row: device-side WMI sampler (GPUProcessMemory, 10 s spacing, so short points have 0-1 samples).
  SharedUsage = host_locked_bytes + ~78 MiB baseline whenever a sample caught a run; pinned pools count in SharedUsage.
  No spill at any point. Judge spill as SharedUsage - host_locked_bytes - 78 MiB.
- Repeats after the first (none here; repeats=1) would lack layout/stats/layer_forwards by compact2 design.

## baseline (rerun 2026-12-01 19:35:54 UTC)
- `b3_baseline.jsonl`: 36 of 48 points (26 ok, 9 oom, 1 error), 3 repeats each; repeats 2-3 carry timings, stats_total and decode_step only.
  Compact CRC all pass; END sha256 98cf3b7fdfe5c026e9ceef0374d1dac8c2b5b0dba28b7bc954db09c870a860a6 matches. Traffic had 0 mismatches. Of 6 token groups, 2 matched native, 3 agreed across variants only, and all runs in the remaining group failed. The same counts hold after including the continuation.
- oom: native T=16K/32K; offloaded/B0/B1/B2 at T=32768 C=8192 (512 MiB alloc at ~9.2-9.3 GiB). error: offloaded T=32768 C=2048 (async CUDA OOM inside generate).
- The device watchdog stopped the sweep at point 37 (B3 spread:6 T=16384 C=2048) on a false positive (pinned pool estimate);
  every measured point has SharedUsage - host_locked = 61-78 MiB, i.e. no spill. The 12 missing B3 points
  (T 16384/32768 x C 2048/8192 x spread 6/12/18) were run as a continuation: `b3_baseline_cont.jsonl`
  (2026-12-01 20:18:51 UTC, temp config b3_cont.toml sha256 565d89ff952c4f45d3a676440c163111bc7dba6ecfdc48c64917bdd4efeeb330 =
  repo [defaults] + only those 12 points, repeats 3, profile true). 6 ok, 6 oom; END sha256 ec6f416c...ab87 matches; no spill.
  B3 spread:18 at T=32768 needs one 2.58 GiB resident-KV allocation on top of 7.55 GiB, infeasible under 10 GiB.
- Baseline coverage is 48/48 = b3_baseline.jsonl (36) + b3_baseline_cont.jsonl (12).
- First attempt (14:55 UTC, 6 rows, stopped at offloaded T=8192 by a similar false positive) is not archived as data.

## granularity (2026-12-01 19:16:05 UTC, 17 min)
- `b3_granularity.jsonl`: 10 rows (B2, T=16384/32768, D=32, C=2048, block_tokens 16/64/256/1024/4096), all ok.
  Compact CRC all pass; END sha256 d7be61bffabd4acc2fbb6492935655cea7ae02652590b9046cb5d61856552808 matches.
- Traffic had 0 mismatches. At both lengths the B2 block-size variants agreed with each other. This sweep included no native reference. SharedUsage - host_locked = 78 MiB on all 10 points (no spill).
- Rows have no layer_forwards (layer_events=false in this phase).

Tools in `tools/`: compact2.py (device side), verify.py, expand2.py, patch_bench2.py.

## Device cleanup
- %TEMP%\ch-b3-gpu-r3 deleted; pip freeze hash and E:\Projects\CacheHorizon listing hash unchanged; nothing installed or pushed.
- The device-side files are gone; the compact texts here are the only copy of the raw rows.
