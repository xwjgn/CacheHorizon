# RTX 3090 上真实 Qwen3-4B 的输入容量与延迟

## 模型、输入与预算

模型与 tokenizer 均为 `Qwen/Qwen3-4B-Instruct-2507` 的固定 revision `cdbee75f17c01a7cc42f958dc650907174af0554`。11 个文件使用 Hugging Face 官方 Git blob 或 LFS SHA 校验，三片权重合计 8,044,982,000 字节。所有点均在一张 RTX 3090 上独占运行，BF16、SDPA efficient（固定单一后端）、batch 1、20 GiB PyTorch allocator 上限、greedy 固定生成 32 个 token。每个性能点使用新的进程，进程内先做 64-token 短热身，再在相同长输入上运行三次；容量点运行一次并另用新进程确认各方法的最高成功点。

语料由项目固定 Git 提交的 107 份文档或源文件组成，共 307,992 个 token。各长度取完整 tokenizer 序列相应的前缀，seed 为 0。整份语料 SHA-256 为 `1ee1ea84aaad36e843dfd4ea683265ed1c8d348bcbe5fefdc813ae7d3901c5e2`。工作点 JSON 还记录实际 token ID 的 SHA-256。长工作点分块 2048、KV 块 1024，B3 在 36 层中固定常驻 9 层（spread:9）。该点的布局固定，未根据此表调整。

## 短序列正确性

原生两次、B1、B2、B3 和 B2 释放后复用，在同一个 2,053-token 输入、512 分块、256-token KV 块和 32-token 输出上通过。逐步完整词表 logits 在同一 teacher-forced 序列上逐位相同，各组的自由生成也逐 token 相同。全部 36 层最终 K/V 的 307,298,304 字节均与原生对齐，分层组还与各层进入缓存时的独立副本逐字节对齐。短测的 B3 使用 7 个常驻层。

原生整段与 512 分块的最大绝对 logit 差为 0.7343750，平均为 0.03930954，预定上限分别为 0.5 和 0.02，因此跨分块验收未通过。两条路径生成的 32 个 token 一致，两次原生整段自身的 logits、输出、KV 均逐位一致。比较采用相同的 teacher-forced token 序列。

## 同长度性能

表中时间为三次正式运行的中位数 [最小值, 最大值]。TTFT 和 E2E 用秒，TPOT 为首个输出后的 31 个 token 的平均时间，单位毫秒。显存为每组 PyTorch 峰值中的最大值。失败点没有延迟数值。

|输入|方法|结果|TTFT (s)|TPOT (ms)|E2E (s)|allocated / reserved (GiB)|
|---:|---|---|---:|---:|---:|---:|
|32K|native|ok|14.72 [14.58, 14.76]|92.4 [92.4, 92.5]|17.59 [17.45, 17.63]|12.80 / 16.60|
|32K|offloaded|ok|18.18 [18.12, 23.09]|527.2 [525.0, 808.1]|34.46 [34.45, 48.15]|8.55 / 14.22|
|32K|B2|ok|14.78 [14.70, 14.82]|340.8 [339.9, 341.5]|25.32 [25.27, 25.41]|8.69 / 12.21|
|32K|B3|ok|14.78 [14.69, 14.84]|276.3 [275.3, 276.6]|23.34 [23.27, 23.37]|9.85 / 13.36|
|64K|native|oom|—|—|—|—|
|64K|offloaded|ok|62.81 [62.73, 69.34]|1031.6 [1031.5, 1691.7]|94.79 [94.72, 121.78]|9.49 / 19.89|
|64K|B2|ok|49.61 [49.42, 49.62]|659.4 [658.6, 660.2]|70.03 [69.86, 70.09]|9.75 / 19.60|
|64K|B3|ok|49.63 [49.34, 49.67]|507.6 [505.3, 509.7]|65.41 [65.00, 65.43]|12.03 / 19.86|

32K 的完整输出 SHA-256 判定为 `reference_match`，成功方法为 B2, B3, native, offloaded。

64K 的完整输出 SHA-256 判定为 `variants_agree`，成功方法为 B2, B3, offloaded。

32K 时，固定 B3 配置的 E2E 中位数相对官方卸载降低 32.3%，相对 B2 降低 7.8%。与原生对比，B3 在这个工作点耗时增加 32.7%。

64K 时，固定 B3 配置的 E2E 中位数相对官方卸载降低 31.0%，相对 B2 降低 6.6%。同长度固定分块的原生失败，该点没有相对原生的延迟倍数。

## 容量与复验

K 表示 1024 个 token。本表固定 C=2048，B3 常驻 9 层，空白表示未测试；每个成功点均完成预填充及 32 个输出 token。60K 采用 C=512 的成功点与 192K 常驻 3 层的成功点分别见后文。

|输入|原生|官方 CPU 卸载|B2|B3|输出哈希状态|
|---:|---|---|---|---|---|
|32K|ok|ok|ok|ok|reference_match|
|48K|ok|—|—|—|reference_only|
|56K|ok|—|—|—|reference_only|
|60K|oom|—|—|—|—|
|64K|oom|ok|ok|ok|variants_agree|
|72K|oom|—|—|—|—|
|80K|oom|—|—|—|—|
|96K|oom|ok|—|ok|variants_agree|
|128K|—|host_budget_guard|—|ok|reference_missing|
|192K|—|—|—|oom|—|

原生在本次搜索中最高成功 56K，独立复验结果为 `ok`。相邻的实测失败点是 60K。区间精度为 4K，未遍历其中每个整数长度；不同的内存分配器设置和分块策略可改变边界。

B3 在原 5 GiB 保护网格内最高已完成 128K，独立新进程复验为 `ok`；输入与完整输出 SHA-256 两次相同为 `True`。

offloaded 在原 5 GiB 保护网格内最高已完成 96K，独立新进程复验为 `ok`；输入与完整输出 SHA-256 两次相同为 `True`。

模型配置原生最大上下文 262,144。最高已验证长度仅覆盖本次实际输入与固定输出。上述性能及容量实验使用数据盘上的模型与语料，模式 B 卸载路径在 GPU 与 CPU 之间搬运 KV；这些数据不能量化 SSD 的贡献。容量点只有单试次或独立确认，跨容量点的吞吐数字不能用作同条件加速比。

## 原生预填充分块敏感性

在固定 C=2048 的首个失败点继续改变 chunk，最高成功为 60K（C=512），独立复验输入与输出完整哈希一致。首个标准候选全部失败的网格点为 64K。扫描间隔为 4K；在成功点首次发现可行分块后推进到更长输入，未采样的其它分块仍标为未测。

|输入|实际分块与结果|
|---:|---|
|60K|512 ok|
|64K|512 oom；1024 oom；whole oom；2048 oom；4096 oom；8192 oom；16384 oom；32768 oom|

## 主存保护与 192K 扩容

官方卸载首次 128K 触发预定 5 GiB cgroup 物理余量保护，状态为 `host_budget_guard`。实测总用量峰 95.11 GiB，同时约 13.71 GiB inactive_file。内核在原试验与恢复试验均未新增 oom 或 oom_kill。这里的保护停止与 CUDA 或 Linux OOM 分别记录。

在同一 100 GiB 实例另存一次工作集诊断。以 inactive_file 的 75%、至多 8 GiB 作有限可回收额度，维持最低 7 GiB、快速增长时 10 GiB 的保护。结果为 `host_working_set_guard`。进程 RSS 最高 77.27 GiB，shmem 最高 75.95 GiB；保守估算的最低余量 6.97 GiB。VmPin、VmLck 不是 CUDA 全部锁页的精确计量。逐样本证据位于 [工作集诊断](../../runtime/3090-4b/working-set-retry/)。
两次官方 128K 尝试均未产出完整 32-token 结果，此轮没有官方 128K 或 192K 成功对照。

192K B3（spread:9、C2048）的实测结果为 `oom`。

192K B3（spread:3、C2048）的实测结果为 `ok`。完整运行预填充与 32-token 输出，TTFT 387.77 s、TPOT 1.8192 s、E2E 444.16 s，CUDA allocated/reserved 峰值 16.26/19.96 GiB。

192K 独立复验为 `ok`，输入和输出完整哈希匹配为 `True`。

综合实测与独立确认，本次原生最高 60K，官方卸载最高 96K，B3 最高 192K。B3 与原生的网格已验证长度比为 192/60=3.20 倍。该数值受 BF16、20 GiB allocator、固定 32 输出和这次候选布局约束，不代表精确的长度极限。在没有同条件原生参照的单一成功方法上，只能确认该路径可完整运行，与自身复验输出一致。

## 测量源码

后续点和独立确认使用的冻结源码为 `run-source/`，文件 SHA 清单聚合摘要为 `70c1163c2d1d4665fd312cfda9a68159091092be6325d50acfb7a0f75cfab4b3`。冻结前由活跃工作树启动的点为 32k-B2, 32k-B3, 32k-native, 32k-offloaded, 48k-native, 56k-native, 64k-B2, 64k-native, 64k-offloaded；短序列验证也由当时的工作树启动。本次均未启用可选文件存储层或需求计量。

## 复跑与证据

服务器工作目录为 `/root/rivermind-data/CacheHorizon`，Python 解释器为 `/opt/cachehorizon/envs/hf/bin/python`。按以下顺序调用；每个 GPU 工作点单独获取项目共用文件锁。首次执行会写入结果，续跑会跳过已原子保存且含 outcome 的点（包括 OOM）。中断的 .partial 不当作正式结果。若要有意重新测量一个已有失败点，应先手动归档对应输出；复验点另写 capacity-confirmation/。

```bash
cd /root/rivermind-data/CacheHorizon/runtime/3090-4b
py=/opt/cachehorizon/envs/hf/bin/python
"$py" fetch_checkpoint.py
"$py" run_study.py
"$py" bracket_native.py
"$py" extended_capacity.py
"$py" recover_capacity.py
"$py" chunk_sensitivity.py
"$py" make_context_report.py
```

依赖和程序在系统盘环境及数据盘 repo 中，核验模型、输入和所有原始测量保存在 [实验目录](../../runtime/3090-4b/)。按需从 [短序列验证](../../runtime/3090-4b/short/verification.json)、[逐点数据](../../runtime/3090-4b/points/)、[原生边界](../../runtime/3090-4b/native-bracket.json)、[高端容量门槛及复验](../../runtime/3090-4b/extended-capacity.json) 或 [模型 SHA 清单](../../runtime/3090-4b/checkpoint-manifest.json) 审计。
