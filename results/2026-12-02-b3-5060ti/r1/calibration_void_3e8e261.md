# Calibration attempt at 3e8e261 (void, stopped)

Superseded by the new grid at d39570d (10 GiB cap, SDPA pinned to memory-efficient). Kept as diagnostics only;
the compact rows were not transcribed. B3 spread:36 (all resident), D=8, 4B model, no budget cap, SDPA auto.

| # | T | C | TTFT s | TPOT ms | peak GiB | wall s | child max Dedicated MiB | max Shared MiB | note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 512 | 1.587 | 96.9 | 8.49 | 12 | 8958 | 142 | |
| 2 | 4096 | 1024 | 1.736 | 93.8 | 8.64 | 8 | - | - | |
| 3 | 4096 | 2048 | 2.367 | 90.0 | 9.59 | 8 | - | - | |
| 4 | 4096 | 4096 | 6.435 | 98.9 | 13.21 | 13 | 13810 | 142 | single chunk: big workspace |
| 5 | 4096 | 8192 | 4.890 | 93.8 | 13.21 | 11 | 13810 | 142 | single chunk |
| 6 | 8192 | 512 | 4.027 | 151.6 | 9.29 | 10 | 10142 | 142 | |
| 7 | 8192 | 1024 | 3.971 | 149.5 | 9.29 | 11 | 9632 | 142 | |
| 8 | 8192 | 2048 | 4.619 | 152.0 | 10.15 | 11 | 10630 | 142 | |
| 9 | 8192 | 4096 | 8.715 | 191.0 | 13.77 | 15 | 14322 | 206 | borderline |
| 10 | 8192 | 8192 | 250.4 | 1752 | 27.84 | 270 | 14292 | 15374 | SPILL (sysmem fallback) |
| 11 | 16384 | 512 | 26.29 | 5723 | 10.88 | 74 | 14119 | 1998 | SPILL |
| 12 | 16384 | 1024 | 11.05 | 270.8 | 10.88 | 19 | 12520 | 142 | |
| 13 | 16384 | 2048 | 12.21 | 304.0 | 11.28 | 20 | 12298 | 142 | |
| 14 | 16384 | 4096 | 33.23 | 958.9 | 14.90 | 46 | 15392 | 288 | SPILL (mild) |
| 15 | 16384 | 8192 | - | - | - | 523+ | 14295 | 16188 | SPILL, killed |

- Idle cws CUDA process: Dedicated 141.5 MiB, Shared 76 MiB; a loaded bench child without spill sits at 142 MiB shared.
- nvidia-smi memory.used ranged 1530-16012 MiB: under pressure WDDM evicts the desktop apps' VRAM, so the
  usable dedicated memory is not a fixed 11 GiB.
- Traffic: all MATCH (0/0, everything resident). Tokens: same T gives different hashes for different C
  (e.g. T=4096: C<=2048 vs C>=4096), plausibly bf16 numerics changing with the chunk / kernel.

## Root cause of the blow-ups (SDPA probe, 2026-12-01)
Pinned to memory-efficient, SDPA runs L = 4095/4096/8191/8192 with a bool mask or is_causal using at most 256 MiB
extra, with no warnings. Transformers 4.57.1 (`integrations/sdpa_attention.py:45`, `use_gqa_in_sdpa`) passes
`enable_gqa=True` whenever the attention mask is None: a first chunk, a one-chunk prefill, and decode. torch 2.8 on
Windows has no flash kernel, and mem-efficient does not take enable_gqa, so those calls fell back to the math kernel,
which materializes 32 x L x L scores. That is why every C >= T point blew up.
