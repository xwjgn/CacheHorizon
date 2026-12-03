# B3 GPU r4 calibration (RTX 5060 Ti, user's Windows PC)

- Commit 6fa867c6f6ea05725bd5a74561a4230bad030981 (main after PR #17 + 0b9c22d; before PR #18). worktree_dirty=false, no local patch.
- Config configs/b3_bench.toml sha256 dc5e2f44b6f610c0f7a5390bc2525526c64176b45784716c8c29be65f69fc9ba, phase calibration, 39 points.
- Env: Python 3.12.16, torch 2.8.0+cu128, transformers 4.57.1, CUDA 12.8; 10 GiB cap; SDPA pinned to mem-efficient.
- Sweep 2026-12-02 04:56:57 to 05:03:08 UTC (6 min 11 s).

## Files
- `b3_calibration.compact.txt`: the relayed compact2 text (2 parts concatenated). Per-line CRC32 all pass; END sha256 26edd9547c1fa78f2e8ad6c5873152e5576262506927f216b4a1a37cb29c81f1 matches.
- `b3_calibration.jsonl`: 39 rows expanded with tools/expand2.py, with `gpu_process_memory` per row from `cal_samples.json`.
- `b3_link.json`: link measurement re-run at the same commit (H2D 14.35 / D2H 14.30 GB/s at 64 MiB; duplex total 14.34 GB/s, i.e. half duplex as before). The relay reflowed whitespace only.

## Outcome
- 32 ok, 7 oom (B3 spread:36 T=12288 C=4096/8192; native T=12288 every C). Same OOM set as r3; the new T=C=8192 points all ran.
- Traffic had 0 mismatches. Of 13 token groups, 8 matched native, 3 agreed across variants only, and 2 lacked a reference and a second successful configuration.
- Spill: every sample taken mid-run gives SharedUsage = host_locked_bytes + 78 MiB (B3 64+78, B2 2304+78 or 1280+78, native 78). No point above 256 MiB excess. Points last 5-14 s against a 10 s sampler, so 4 points have no sample and some samples caught model load (113.5 MiB dedicated).
- Test fit at main 83a3b35: `b3_bench.py fit` gives channel 50 us + host submit 50 us per copy; B2 streaming errors TTFT 6.6%, TPOT 5.1%.
- Against r3 (old host code) at the same points: native TPOT within +-5% (mostly +-1%), B2 TPOT mostly 2-9% lower, B3 all-resident TPOT mostly 4-12% lower.

## Device cleanup
- %TEMP%\ch-b3-gpu-r4 deleted; pip freeze hash and E:\Projects\CacheHorizon listing hash unchanged; nothing installed or pushed.

# B3 GPU r4 evaluation (same machine, same conditions)

- Commit 06aff7378a79f13c5e1e51fe24e4b8496c5b781d (PR #21 head; its scripts/ and src/ are identical to main 726faf2 after the merge). worktree_dirty=false.
- Config configs/b3_evaluation_r4.toml sha256 8e0c0f427bd69157e2d42592ef3098db4874b946c33ba06542515d6658d12f93, phase evaluation, 94 points, M = 10 GiB, T in {8K, 16K, 32K}, D = 32, 2 repeats.
- Sweep 2026-12-02 05:25:06 to 06:17:07 UTC (52 min 1 s). WMI sampler on (log only); no point passed the 600 s wall limit and nothing was killed.

## Files
- `b3_evaluation.compact.txt`: relayed compact2 text (5 parts). Per-line CRC32 all pass; END sha256 19c87d03e7485a0b93f131d904404097806c1d08323ff0b58c76380c0523d286 matches. (One transcription slip in part 5 was caught by its CRC and repaired from an identical sibling row before the sha check.)
- `b3_evaluation.jsonl`: 94 rows expanded with tools/expand2.py (sha256 2e10fdaf0971e99ebf22510b003b87f8b3c6624cd0ac7256b81feb8cf3042c2f). `gpu_process_memory` per row = raw sampler list from `ev_samples.json` (t = child age s, ded/shared = DedicatedUsage/SharedUsage bytes), assigned by child birth time.
- `b3_evaluation_check.txt`: `b3_bench.py check --fit results/r4/b3_fit.json` at 06aff73 against this file.

## Outcome
- 73 ok, 17 oom, 4 error.
  - oom: B3 T=16K C=8192 r=14 (grid point; 256 MiB alloc with 9.49 GiB allocated); native every C at 16K and 32K; offloaded 32K C=8192/16384/None.
  - error: offloaded 32K C=512-4096, `torch.AcceleratorError: CUDA error: out of memory` (async CUDA OOM inside model.generate).
- Traffic had 0 mismatches. Of 18 token groups, 5 matched native (all at 8K), 10 agreed across variants only (16K and 32K), and all runs in 3 groups failed.
- Spill: on every point with host_locked, SharedUsage - host_locked - 78 MiB <= 30 MiB (threshold 256). Failed rows have no host_locked, so the spill test does not apply; offloaded's large SharedUsage there is its own pinned pool. #87 (6 s) has no sample.
- Fit check (114 B3 runs): mean |error| TTFT 3.9%, TPOT 5.4%, e2e 3.2%, peak 3.0% (worst TTFT +12.7%, TPOT +18.8%, e2e +12.2%, peak +10.0%). Peak is predicted high on every run (+2.3% to +10.0%). TPOT is over-predicted most for many resident layers at small/mid T (8K r=18-27, 16K r=18-24: +12% to +19%).

## Key numbers (mean of 2 repeats)

| T | point | TTFT s | TPOT ms | e2e s |
|---|---|---|---|---|
| 8K | adaptive: whole prefill, 36 resident | 2.90 | 82.2 | 5.44 |
| 8K | B3 whole prefill, 0 resident | 2.96 | 117.8 | 6.61 |
| 8K | native whole prefill | 2.93 | 75.9 | 5.28 |
| 8K | offloaded whole prefill | 2.98 | 183.2 | 8.66 |
| 16K | adaptive: C=2048, 23 resident (spaced) | 9.97 | 140.7 | 14.33 |
| 16K | best grid: C=4096, 20 resident | 9.98 | 139.9 | 14.32 |
| 16K | placement-first / -last (C=2048, 23) | 9.78 / 9.87 | 160.0 / 163.8 | 14.74 / 14.94 |
| 16K | B3 whole prefill, 0 resident | 7.93 | 217.6 | 14.67 |
| 16K | offloaded whole prefill (best) | 7.92 | 346.2 | 18.66 |
| 16K | native | oom | | |
| 32K | adaptive: C=2048, 7 resident (spaced) | 32.78 | 374.2 | 44.38 |
| 32K | bytes: C=4096, 4 resident | 32.17 | 393.4 | 44.36 |
| 32K | placement-last (29-35) / -first (0-6) | 32.25 / 33.33 | 383.9 / 399.9 | 44.15 / 45.72 |
| 32K | best B3 with 0 resident (C=2048) | 32.40 | 425.9 | 45.61 |
| 32K | native, offloaded | all fail | | |

## Device cleanup
- %TEMP%\ch-b3-gpu-r4e deleted (Test-Path False); pip freeze hash 8d7e080e... and E:\Projects\CacheHorizon listing hash d1eb06e5... (31 files) unchanged; nothing installed or pushed.
