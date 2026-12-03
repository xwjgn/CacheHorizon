# Qwen3-0.6B correctness on RTX 3090

Completed 2026-12-02T15:33:52Z.

The official Qwen checkpoint and its tokenizer used revision `c1899de289a04d12100db370d81485cdf75e47ca`. The input was the first 2,053 of the 7,503 tokens of the archived project specification `prompt-source.md`; its SHA-256 and the exact input IDs are saved in `input.json`. The sustained method comparison pinned efficient SDPA and BF16, used a single request with prefill calls 512, 512, 512, 512 and 5, and completed 32 generated tokens. All regular generation runs used a 20 GiB CUDA allocator limit.

## Same computation path

Two independently initialized native caches yielded identical results. B1, B2 and B3 (7 of 28 resident layers) matched native for all 32 greedy tokens, every full-vocabulary raw logit on the same forced sequence, and all 239,009,792 final logical KV bytes. At all 28 tiered layers, the original tensors passed to cache update and the final readback matched at byte level. B2 retained these results after releasing a prior sequence and reusing the cache.

| Method | Allocated peak (MiB) | Reserved peak (MiB) | Sampled card peak (MiB) |
|---|---:|---:|---:|
| native_1 | 1402.61 | 1544.00 | 1866.19 |
| B1 | 1189.61 | 1210.00 | 1532.19 |
| B2 | 1197.61 | 1228.00 | 1570.19 |
| B3 | 1261.61 | 1292.00 | 1634.19 |

Peak allocated/reserved are allocator counters from ordinary greedy generation, before numerical instrumentation. The device-wide total-minus-free peak was sampled every 20 ms and can understate very short spikes. These short runs do not estimate steady serving throughput.

## Different computation paths

Native whole-prompt prefill and native chunks of 512 produced the same 32 greedy tokens, with max absolute raw-logit difference 0.3203125 and mean 0.03980659. The preset max/mean bounds were 0.5/0.02. The mean failed. Repeating whole-prompt native matched its own first run in all logits, greedy tokens and final KV. Each branch is reproducible on this input. The observed difference is between native computation schedules; kernel-level attribution requires separate evidence.

Both pinned backends completed the 257-token short probe. Efficient vs math on a common four-token teacher-forced continuation had max 0.2500000 and mean 0.03718910. Backend-specific peak samples and all exact method reports are in verification.json.

The boolean overall status reflects the preset cross-path failure in addition to the separately successful same-path checks. The evidence covers this 0.6B checkpoint, single prompt and GPU-CPU tiered runs. No SSD contribution or 4B long-sequence guarantee is inferred.

## Evidence

`protocol.json`, `prompt-source.md`, `input.json`, `verification.json`, `verification.log` and `checkpoint-manifest.json` preserve the predeclared bounds, source, run conditions, generated IDs, per-step numerical comparisons and per-layer KV digests. `pilot-numbered-records/` contains the earlier synthetic prompt run.


## 离线复审与复跑

正式输入来自服务器 Git 工作树的 `DEVELOPMENT.md`，对应归档 `prompt-source.md` 的 SHA-256 为 `d821e0dbecd04b28d77f05b53bcd5632d61f425ed6158c16c1069ad7970789f5`。固定 revision 的 Qwen tokenizer 对全文编码得到 7503 个 token，未加 chat template 或其它特殊 token。取前 2053 个的 little-endian int64 字节摘要为 `55db70fbd4be92ce3a4d03f01d556c4cb204cfe5a3c914fb89f90dfa1ca04996`。运行结束于北京时间 2026-12-02 23:33:52。

短后端探测同用这份输入的前 257 个 token、128 分块及相同的四个 teacher-forced 输出 token（100160、48443、16、13）。两种后端的自由贪心也都选择这四个 token。四步 logits 的最大绝对差依次为 0.25、0.1875、0.16796875、0.1953125，总体平均绝对差 0.03718910。整段原生重复调用单独构建了新的 DynamicCache，两个整段运行的 32 步 logits 最大/平均绝对差均为 0，生成序列和各层 KV 哈希完全相同。不同计算路径的结果保留预先登记的失败判定。

离线审核要求 `verification.json` 中完整列出 native_1、native_2、B1、B2、B3、B2_reuse、native_whole、native_whole_repeat 八项；只读取顶部的通过标志无法发现不完整记录。另核对每项有 32 个 token、32 组逐步 logits、28 层共 56 个最终 K/V 哈希，以及各方法 239,009,792 字节校验范围。本次原始结果均满足。报告保存每步 logits 差异统计、各层摘要、输入与输出 token；完整词表 logits 和 KV 张量在运行时逐项比较，随后释放。

复跑需要同一实例的系统盘 HF 环境、下列已核验的本地模型快照与数据盘项目源码。在现有核验报告之外建立新的结果目录。GPU 已被其他任务使用时请等其完成。命令在服务器 Bash 中运行。

```bash
cd /root/rivermind-data/CacheHorizon/repo
root=/root/rivermind-data/CacheHorizon
evidence=$root/runtime/3090-baseline/model
snapshot=$root/models/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca
rerun=$(mktemp -d "$evidence/rerun.XXXXXXXX")
sha256sum scripts/check_hf_checkpoint.py "$evidence/check_hf_checkpoint.used.py"
cmp scripts/check_hf_checkpoint.py "$evidence/check_hf_checkpoint.used.py"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 \
  /opt/cachehorizon/envs/hf/bin/python scripts/check_hf_checkpoint.py \
  --checkpoint "$snapshot" --prompt-file "$evidence/prompt-source.md" --out "$rerun" \
  > "$rerun/verification.log" 2>&1
```

执行脚本的 SHA-256 为 `0a20db7364d6e75425f44e62e27ce46a656b11105500871c93dff3f3d46a3cc8`。脚本包含两类预先登记的判据，任一未满足都会导致非零退出；用 `passes_same_path` 和 `passes_whole_vs_chunk` 分别解释。当前报告只代表指定 checkpoint、输入、输出步数与固定核函数组合；模型目录身份以同目录 `checkpoint-manifest.json` 中全部文件的摘要为准。
