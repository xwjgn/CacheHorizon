# B3 capacity r5：5060 Ti 上各方法最长能跑多长

- 代码：ab67398b42008b6fc07c26c10219700211060a3e（PR #22 head），worktree 干净；config configs/b3_bench.toml（sha256 99a6b184…316），phase capacity，每个 probe 超时 1800 s。
- 环境：Windows 11，Python 3.12.16，torch 2.8.0+cu128，transformers 4.57.1，RTX 5060 Ti；模型 qwen3-4b-2507，bf16，SDPA efficient，new=32，block_tokens=1024，显存上限 10 GiB。
- 时间（UTC，2026-12-02）：准备开始 08:36:20，驱动 08:38:47–09:06:00（27 min），清理结束 09:11:42。开始时主机可用内存 16.27 GiB（桌面程序常驻，31.7 GiB 总量）。
- 文件：
  - `b3_capacity.jsonl`：42 行（35 个 probe + 7 条阶梯汇总），sha256 a86bb486eb440ad4d4c99bc52f55aa92f693a8c8b88a0618540d46bd65678292。每行补回 env 和 manifest；汇总行不带 runs。
  - `b3_capacity.compact.txt`：设备回传原文（2 段），逐行 CRC 全对，END rows=42 sha256=c58bad5a65c265fdcfe9fa2f6cc39e9042d5345537bd83583c57177f1a88c92a 已核对。回传前去掉了 traceback 字段（error 保留）。

## 驱动规则（设备上的 cap_driver.py，复用 b3_bench 的函数，只替换 probe）

- 阶梯与 b3_bench capacity 相同：native C=512/2048/8192（起点 8K，步长 8K，细化 2K）；offloaded、B2 各 C=512/2048（起点 32K，步长 32K，上限 128K，细化 8K）。最后复测 verified 长度。
- probe 前读主机可用内存；T ≥ 96K 且可用 < 22 GiB 时跳过（skipped_host_memory）。**本轮没有触发**：没有任何阶梯走到 96K。
- 运行中每 5 s 采样 GPUProcessMemory Dedicated/Shared、nvidia-smi、主机可用内存。可用内存低于 3 GiB 时杀掉子进程，记 host_memory_guard（失败）。
- 溢出判定：ok 但 SharedUsage − 锁页 − 78 MiB > 256 MiB 记 spill（失败）。**本轮所有 ok 的 probe 超额都在 −2…0 MiB，没有溢出。**
- 没有超时，traffic 0 处不一致。35 个 probe 涵盖 22 个输入长度与 chunk 组合，其中 2 组与成功的原生运行匹配，3 组仅有原生结果，17 组缺少成功的原生参考（含全组运行失败的 7 组）。

## 结果

| 阶梯 | verified | failed（首个失败） | 失败原因 |
|---|---|---|---|
| native C=512 | 10240 | 12288 | GPU OOM（申请 92 MiB，已分配 9.28 GiB） |
| native C=2048 | 8192 | 10240 | GPU OOM（申请 82 MiB，已分配 9.04 GiB） |
| native C=8192 | 10240 | 12288 | GPU OOM（申请 96 MiB，已分配 9.36 GiB） |
| offloaded C=512 | 8192 | 16384 | host_memory_guard（主机可用跌到 2.45 GiB） |
| offloaded C=2048 | 24576 | 32768 | host_memory_guard（主机可用跌到 2.91 GiB） |
| B2 C=512 | 57344 | 65536 | GPU OOM（申请 464 MiB，已分配 8.78 GiB） |
| B2 C=2048 | 57344 | 65536 | GPU OOM（申请 256 MiB，已分配 9.72 GiB） |

最长通过点的性能（单次，warmup 后）：

| 方法 | T | e2e s | TTFT s | TPOT ms | 锁页 GiB | peak_reserved GiB |
|---|---|---|---|---|---|---|
| native C=512 | 10240 | 8.38 | 5.55 | 91 | 0 | 10.00 |
| native C=8192 | 10240 | 7.67 | 4.75 | 94 | 0 | 9.82 |
| offloaded C=2048 | 24576 | 36.38 | 20.40 | 516 | 12.38 | 9.86 |
| B2 C=512 | 57344 | 139.85 | 114.69 | 812 | 8.13 | 10.00 |
| B2 C=2048 | 57344 | 114.82 | 89.68 | 811 | 8.13 | 9.97 |

## 解读与注意

- **native** 在 10 GiB 上限下最多约 10K；C=2048 在 10K 就 OOM，比 C=512/8192 还短，是分配碎片造成的偶然差别（三者都卡在约 9.0–9.4 GiB 已分配）。
- **offloaded 受主机内存限制，不是 GPU**：HF offloaded 的锁页副本 16K C=2048 时已 12.4 GiB，32K 和 C=512 的 16K 在约 20 s 内把主机可用从 16–17 GiB 压到 3 GiB 以下被保护性杀掉。C=512 在 16K 失败而 C=2048 在 16K/24K 通过，说明 C=512 的峰值主机占用更高。用户关掉桌面程序（多出约 10 GiB 可用）后 offloaded 的上限可能更高，本轮未测。
- **B2 受 10 GiB 显存上限限制**：56K 时 peak_reserved 已到 10.00 GiB（C=512）/9.97 GiB（C=2048），64K 时注意力/gather 临时缓冲申请失败；锁页主机副本 56K 时只有 8.1 GiB，主机内存还有余量（最低 8.0 GiB 可用）。所以 B2 的上限由 GPU 侧随 T 增长的临时缓冲决定，不是 KV 主副本。
- 56K 时 B2 C=2048 比 C=512 快 18%（e2e 114.8 s vs 139.9 s），因为 prefill 的 H2D 从 478 GB 降到 123 GB；TPOT 相同（811 ms）。
- 本轮没测 B3（常驻层）；B3 每层常驻会占显存，最长长度不会超过 B2。
- compact 文件 CHECKS 里有 7 行 "NOT OK: None T=None …"，对应 7 条汇总行（没有 point/outcome），不是失败。

## 清理

设备上 %TEMP%\ch-b3-gpu-r5 已删除；pip freeze sha256（8d7e080e…046e）和 E:\Projects\CacheHorizon 列表 hash（31 个文件，d1eb06e5…2fc6）前后一致。没有安装、修改或推送任何东西；只杀了自己的 3 个 offloaded 子进程（主机内存保护）。
