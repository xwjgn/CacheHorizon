# 模式 A 在 RTX 3090 上的验证

2026-12-02 至 2026-12-03，单张 RTX 3090 24 GiB，vLLM 0.32.0+cu129，PyTorch 2.13.0+cu129。原始日志、逐请求输入与输出及校验结果位于服务器 `/root/rivermind-data/CacheHorizon/runtime/3090-mode-a/`。0.6B 使用官方 Qwen3-0.6B 快照 `c1899de289a04d12100db370d81485cdf75e47ca`，BF16。

## 可运行的接入

- `proj21_vllm.connector.HorizonOffloadingConnector` 通过 vLLM 的 `kv_connector_module_path` 工厂加载。GPU 与 CPU 之间的拷贝、流间同步和 scheduler 的准入仍由上游 OffloadingConnector 执行。只读跟踪记录本地命中、外部匹配和 GPU 接收完成。
- `proj21_vllm.policy.ReuseFirstLRU` 通过 `eviction_policy` 和 `cache_policy_module_path` 加载。某请求结束时，在本请求涉及的键中先刷新只插入的键，再刷新真实复用的键。两组内部沿用上游前缀顺序。容量来自 CPU 字节预算，LRU 的引用保护、受保护集合和原子淘汰仍然生效。恢复队列继续由上游调度。
- `proj21_vllm.ssd.ExtentDiskTier` 通过 `TieringOffloadingSpec.secondary_tiers` 的自定义类名和 `module_path` 加载。按物理 CPU slot 的实际 stride 在数据盘上分配等长 extent。独立 I/O 线程执行定位写入和读回，整个写作业完成后才发布键。排队读者受保护，失败的目标不能成为有效副本，读坏的源立即撤回。缓存重置会在排空后失效旧 extent。服务重启创建新缓存文件。
- 上游代码保持原样。GPU 热块主动改序保持关闭，显式配置 `gpu_retention=true` 会被拒绝。历史仿真未过门槛的恢复队列策略未作为线上策略启用。

以下命令在服务器正式仓库根目录执行，`OUT` 须指向新的结果子目录。脚本把传给 vLLM 的完整配置写入每次运行的 `config.json`。

```bash
export PATH=/opt/cachehorizon/envs/vllm/bin:$PATH
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
MODEL=/root/rivermind-data/CacheHorizon/models/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca
flock /tmp/cachehorizon-project-gpu.lock python scripts/mode_a_smoke.py --model "$MODEL" --tiered --output "$OUT"
```

原生运行省略 `--tiered`。同一 CPU 策略、相同 CPU 容量、关闭磁盘的运行指定 `--cpu-only`。冷读验证指定 `--tiered --cold-readback`。诊断文件误删保护要求新目录，已存在目录直接报错。

## 三层回读和输出

每个引擎依次处理同一批 11 个 81-token 请求，每个请求生成 4 个 token。先计算一次公共前缀并立即复用，再插入 8 个无共同前缀的请求，最后重新访问早期的 80-token 前缀。GPU 池为 18 个 16-token 块，CPU 卸载预算 24 MiB，磁盘预算 160 MiB。

| 引擎 | 初次命中 | 立即共享命中 | 8 个干扰请求 | 受压后命中 |
|---|---:|---:|---:|---:|
| 原生 vLLM | 0 | 80 | 全部 0 | 0 |
| 同一自定义 CPU 策略，GPU + CPU | 0 | 80 | 全部 0 | 0 |
| GPU + CPU + 磁盘，普通回读 | 0 | 80 | 全部 0 | 80 |
| GPU + CPU + 磁盘，强制冷读 | 0 | 80 | 全部 0 | 80 |

四组的输入数组及输出 token 逐请求一致。在三级方案中，最后请求先观测到 GPU 本地 0 和外部待定，随后匹配外部 80 个 token。其 5 个磁盘键全部出现在更早成功的写作业中，读回 9,175,040 字节，普通回读耗时约 1.96 ms。强制冷读额外执行 fsync 与 Linux POSIX_FADV_DONTNEED，同样数据耗时约 61.87 ms，I/O 线程的内核 `read_bytes` 增加 9,306,112 字节。此测量证明读取到达容器块层，挂载为 ext4/LVM，背后的物理介质型号未知。另一次独立的冷读记录文件作业约 79.74 ms，首次 scheduler 需求到 GPU 接收完成约 85.35 ms。

`smoke-summary.json` 包含 4 组对照和关联的真实 job。用 `scripts/check_mode_a_smoke.py` 复核。受控冷读的文件及调度耗时均为单个诊断事件。

## 已训练 4B 的独立自然输入对照

官方 Qwen3-4B-Instruct-2507 快照 cdbee75f17c01a7cc42f958dc650907174af0554，使用同一快照 tokenizer 对仓库 DEVELOPMENT.md 原文直接编码，文件 SHA-256 为 d821e0dbecd04b28d77f05b53bcd5632d61f425ed6158c16c1069ad7970789f5。输入分别是从第 0 个 token 开始的 81 个和 97 个 token，以及从第 512 个开始的 81 个 token。没有添加聊天模板或更换标准答案。原生与三级均用 BF16 在 RTX 3090 上实际运行，每段 8 个生成 token，合计 24/24 对齐。三段的缓存命中数两组同为 0、80、0。此次验证覆盖短序列；磁盘强制回读和容量边界另列。

用 scripts/check_mode_a_smoke.py 的 --natural-source DEVELOPMENT.md 重新从源码分词、逐请求核对后，结果位于 qwen4b-natural-summary.json。

## 服务负载

`scripts/mode_a_trace.py` 启动仅监听远端 127.0.0.1 的 OpenAI 兼容 HTTP 服务。采用仓库 `data/samples/qwen_traceA_head1000.jsonl`，按原顺序选取首 10 条输入在 64–384 token、输出在 4–32 token 的请求。为每个匿名块分配稳定、无冲突的 16-token 序列，按真实输入长度截断。共享与无共享两组仅替换首个块，尾部 token 完全相同。生成长度严格等于原记录。到达间隔压缩到原来的 1/200，三次重复以独立 cache salt 隔离。逐请求核对 HTTP 回传 prompt token ID、输出数量和服务端命中数。TTFT 以提交请求至收到首个输出 token 计，TPOT 以首末输出间隔除以后续 token 数计，吞吐以本轮实发输出 token 除以首个计划到达至最后响应完成的墙钟时间计。

```bash
flock /tmp/cachehorizon-project-gpu.lock python scripts/mode_a_trace.py --model "$MODEL" --mode native --output "$OUT"
```

分别以 `--mode native`、`--mode builtin`、`--mode tiered` 启动。内置对照使用 CPUOffloadingSpec 和上游 LRU。三级对照使用相同的 48 MiB CPU 预算和 256 MiB 磁盘，三者均限制为 48 个 GPU 块和最多 4 个调度序列。每组 10 个请求 × 3 轮，共享、无共享分别计量。以下吞吐为三轮中位数，TTFT 和 TPOT 为逐请求中位数。

| 流量 | 配置 | 生成 tok/s | 命中输入 token | TTFT ms | TPOT ms |
|---|---|---:|---:|---:|---:|
| 共享 | 原生 | 128.11 | 1008 / 4197 | 52.13 | 18.72 |
| 共享 | 内置 CPU | 125.53 | 1008 / 4197 | 56.65 | 19.13 |
| 共享 | 自研三级 | 123.91 | 1008 / 4197 | 57.38 | 19.49 |
| 无共享 | 原生 | 128.15 | 0 / 4197 | 50.89 | 18.69 |
| 无共享 | 内置 CPU | 125.64 | 0 / 4197 | 48.00 | 19.14 |
| 无共享 | 自研三级 | 123.93 | 0 / 4197 | 51.38 | 19.43 |

该样本有最多 6 个并发在途 HTTP 请求，最大到达误差 2.01 ms。三级在共享样本相对原生吞吐约 −3.28%，无共享约 −3.29%。样本三层产生写入，磁盘读回为 0。适用范围是该小型到达负载，不能据此推定广泛加速。

默认内核下，无共享 30/30 个请求与原生逐 token 一致。共享流量中，内置 CPU 为 28/30，自研三级为 27/30。全部差异的输出都出现在同一输入的其他原生重复中，原生自身在 3 条共享输入上有跨轮分叉。严格的逐请求正确性统计仍记实不一致，重复波动只能提供诊断线索。`http-summary.json` 保留分叉请求、首个不同 token、每轮速率及 p95。`scripts/check_mode_a_trace.py --require-match` 在有分叉时返回失败。

### 批次不变内核的严格数值复核

独立启用 vLLM 官方 VLLM_BATCH_INVARIANT=1，再运行相同的 180 个 HTTP 请求。内置 CPU 和自研三级各 60/60 个完整输出与对应原生结果一致，所有 3×2 个配置/流量组的每个输入在三次重复中均稳定。严格复核器 --require-match 成功退出。共享负载的三组吞吐中位数分别为 94.51、93.68、93.10 tok/s，私有负载为 94.29、93.95、93.02 tok/s。命中率与默认内核相同，磁盘读回仍为 0。三组共享 P99 TTFT 分别为 646.59、653.15、678.22 ms（各 30 请求）。供复现的命令在上面的 mode_a_trace.py 命令后追加 --batch-invariant；结果在 invariant-summary.json。该数据单独出表，不与默认内核的吞吐作同条件对照。

### P99 和事后 SLO 敏感性

每格 30 个已完成请求，P99 TTFT 用最近秩，等于该格的样本最大值。共享流量的原生、内置 CPU、自研三级分别为 **347.55、369.28、376.05 ms**；无共享分别为 **346.41、353.96、371.35 ms**。P99 在这个样本量下不适合外推尾延迟分布。

没有预先约定的 SLO。事后以 TTFT 和 TPOT 两个上限同时判断请求是否达标。在每轮固定的总墙钟时间内，累加达标请求的输出 token，分别给出三轮 goodput 再取中位数。共享流量的示例如下，方法顺序同上。

| 假设 TTFT / TPOT 上限 | 达标请求数，各方法 / 30 | 达标输出 token/s，中位 |
|---|---|---|
| 50 / 20 ms | 10 / 10 / 10 | 50.43 / 52.33 / 36.56 |
| 75 / 25 ms | 21 / 21 / 21 | 87.50 / 85.75 / 84.64 |
| 100 / 30 ms | 21 / 21 / 21 | 87.50 / 85.75 / 84.64 |

上述阈值用于描述样本对门槛的敏感性。两类流量、所有配置和三档阈值的逐轮墙钟分母、达标数量、请求/秒和 token/秒位于 `http-summary.json` 的 `posthoc_slo_sensitivity` 中。

## GPU 热度门槛和指标边界

真实引擎通过 `bind_gpu_block_pool()` 观察到了 18 个物理块、初始可用 17 个块。公开的 `BlockPool.unpin_blocks(blocks, on_reuse)` 允许一个仍可能由旧读者使用的块回到空闲队列。复用观察者映射只存于上游私有 `_reuse_watchers`。`KVCacheBlock` 没有 generation 字段，`OffloadingConnectorScheduler.request_finished()` 记录的延迟保存 fence 存于私有 `_block_id_to_pending_jobs`。仅靠哈希、ref_cnt、队列与映射检查，无法区分有观察者的块和普通空闲块。

`probes_vllm/probe_retention_gate.py` 在已安装 0.32.0 上构造两个公开快照相同的实例，均具备 ref_cnt=0、有效哈希/组映射和队列成员资格。下次分配时只有其中一个触发既有读取观察者。随后同一物理 ID 重新缓存相同前缀时，公开快照仍相同。结果在 `retention-gate.json`。该反例界定可见状态的局限，不能代替 scheduler 安全验收。独立诊断 `probes_vllm/retention_fence_probe.py` 只读检查固定版本的内部 fence，生产策略不读取这些私有状态来改队列。


两轮独立 scheduler 只读 fence 诊断各完成 11 个真实请求。4 个输出 token 的一轮记录到 0 个“零引用 + 有效缓存映射 + 在空闲队列 + 上游保存尚有 fence”的样本。1 个输出 token 的一轮记录到 35 个“零引用 + 有效缓存映射 + 在空闲队列 + 上游保存尚有 fence”的样本。原始计数和实例见 live-retention-gate.json。短工作负载的零次观测不能排除反例。

目前可交付逐请求前缀命中、GPU/外部来源、已恢复字节、匹配负载吞吐、TTFT/TPOT 和单次恢复的需求等待。项目验收定义的所有 token/层需求就绪字节命中率、全量需求平均等待以及单序列上下文扩展仍需各自实验。本次未引入 GPU 队列主动排序、通用生命周期预测或服务恢复的优先级优化。

八项 vLLM 适配器回归覆盖短 I/O、磁盘满、读错后重算、排队读者保护、取消与关闭等待、模型代次重置、拒绝 GPU 主动改序和 CPU 受保护淘汰。另有一项纯标准库测试验证匿名 trace 的映射及无共享对照。安装 wheel 中 2,879 个 vLLM Python 源文件的 SHA-256 均与 RECORD 匹配，清单与项目源码哈希位于 source-integrity.json。

```bash
CUDA_VISIBLE_DEVICES= python -m unittest -v tests.integration.vllm.test_extent_disk tests.unit.test_mode_a_trace
```
