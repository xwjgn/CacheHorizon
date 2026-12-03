# RTX 3090 上的模式 B 分层 KV 验证

本轮在一张 RTX 3090 上使用真实 Qwen3-0.6B 权重，验证同一逻辑块的热数据从 CPU 写入文件、CPU 副本回收、再次读回并参与 attention。输入 128 token，生成 6 token，BF16，prefill 分块 32，KV 块长 16。模型与 tokenizer 一起固定在 `c1899de289a04d12100db370d81485cdf75e47ca`。小输入配小缓存用于稳定触发换层；长上下文吞吐和速度对比使用独立实验。[本轮结果索引](../../runtime/3090-tiering/summary.json)

## 同预算的两级和三级对照

每一对用例使用相同的模型、输入、选定的 efficient attention、4 GiB PyTorch CUDA 分配器上限和 **10 MiB 实际锁页 CPU KV 池**。三级增加 48 MiB 的文件空间。B1 使用一个 2 MiB 槽，执行增量回写；B2 使用两个 2 MiB 槽与预取；B3 在 B2 基础上另设一个 2 MiB 常驻区，让第 14 层的 KV 常驻 GPU。三者均可启用独立的 `HotnessTiering` 选择流式块的 CPU 或文件归属。

| 模式 | 两级，128+6 | 三级，128+6 | 三级 CPU 实际分配峰值 |
|---|---|---|---:|
| B1 | CPU 池满，10 MiB | 完成 | 9.75 MiB |
| B2 | CPU 池满，10 MiB | 完成 | 8.25 MiB |
| B3 | CPU 池满，10 MiB | 完成 | 8.3125 MiB |

三个成功点各自和相同分块的原生 HF 对照。生成 token 及六步共 911,616 个 logits 全部逐位相等。另在 32 输入、6 输出的短对照上，两级 B2 正常完成并与原生逐位相等。以上结果用于证明相同 CPU 池容量下的 KV 扩容。CPU 峰值按每次真实 reservation 的取得和归还计量，含分配取整及暂存；进程总主存还包括权重、文件页缓存和框架开销。释放后，所有测试用例的 CPU KV 分配计数回到零。[B2 两级失败点](../../runtime/3090-tiering/two-B2-128.json) · [B2 三级](../../runtime/3090-tiering/three-B2-128.json) · [短两级对照](../../runtime/3090-tiering/two-B2-32.json)

每个三级用例都跟踪一个 64 KiB 已填满的块，通过 namespace、块索引和 generation 定位。证据包含写出前的 CPU 字节、对应 extent 的文件写入、同一偏移的文件读回、重新暂存在 CPU 的字节，以及 Qwen attention 实际使用的 K/V。五处 SHA-256 相同。日志分别记录 spill 发布和再次 stage 的时刻：B2 预取有时让 GPU 副本在 spill 发布后继续短暂存在；在观察块真正发起回读前，CPU 和 GPU 的物理副本数均为零。[完整时序及哈希](../../runtime/3090-tiering/three-bg-B2-128.json)

## 选择后台文件 I/O

`build_allocator` 的 `ssd_workers` 默认为 0，保持原有的轮询执行模式。正整数启用后台线程，`ssd_max_inflight_bytes` 限制所有 worker 同时发出的 payload 总字节。下面是本轮 B2 真实后台实验的设置，`ssd_path` 指向实验专用文件。

```python
from proj21_hf.cache import TieredCache, build_allocator
from proj21_hf.demand import DemandMeter
from proj21_hf.tiering import HotnessTiering, TieringConfig

MiB = 1 << 20
alloc = build_allocator(
    cpu_bytes=10 * MiB, slab_bytes=65536, slot_bytes=4 * MiB, slots=2,
    device="cuda", asynchronous=True,
    ssd_path=ssd_path, ssd_bytes=48 * MiB,
    ssd_workers=2, ssd_max_inflight_bytes=128 * 1024,
)
meter = DemandMeter(prompt_tokens=128)
cache = TieredCache(
    28, alloc, level="B2", block_tokens=16,
    tiering=HotnessTiering(TieringConfig(cpu_limit=10 * MiB, slack_rows=1, interval=None)),
    demand_meter=meter,
)
```

`asynchronous` 控制 GPU 槽的传输，`ssd_workers` 控制文件读写。后台使用普通缓冲文件的定位读写，提交取得操作号，轮询只取已完成记录。直接调用文件后端 `submit_read` / `submit_write` 可通过 `priority=` 指定优先级，值小者先发出；同一 extent 的提交顺序始终保留。模式 B 的默认调用以相同优先级发出。单次请求超过在途预算会在提交时被拒绝。提交者需保持输入/输出缓冲有效，直至完成；缓存退出先 `cache.release()`，再 `alloc.backend(Tier.SSD).close()`（`Tier` 位于 `proj21_core.tiers`）。关闭时可取消排队项，已执行项须完成后才能关闭文件。后台 B2 完成相同的数值和单块证据链。[后端实现](../src/proj21_storage/aio.py) · [后台文件回归](../tests/unit/test_ssd_aio.py) · [真实后台 B2](../../runtime/3090-tiering/three-bg-B2-128.json)

## 可证明的 I/O 层次

普通生成中，B2 从文件接口读取 49.375 MiB，进程的内核 `read_bytes` 增量是 0，说明这些读取由内核页缓存满足。为验证冷块，独立的后台 B2 副本在真实 attention 所需的一次 64 KiB 读前，对该文件同步并仅对该 extent 调用 `POSIX_FADV_DONTNEED`。用 `mincore` 观测的驻留页为 **16 → 0 → 16**。执行该读的线程实际设备读计数增加 65,536 字节，挂载的 ext4 块设备增加 1 笔读、128 个 512 字节 sector；读回哈希、模型输出和所有 logits 均与原生一致。此处缓存干预仅用于归因，该轮时间不可用作性能对照。

另一个独立的 16 MiB 冷文件回读中，页数为 4096 → 0 → 4096，进程、cgroup 和映射块设备的读字节均增加 16 MiB。云服务暴露的是逻辑设备，这些数据未识别后端物理介质。门闩故意阻塞一个 worker 时，500 次轮询全部先于该 I/O 完成返回，中位 0.59 微秒；该时间仅描述一次观察。[推理中的单块冷读](../../runtime/3090-tiering/three-bg-cold-B2-128.json) · [独立冷文件与轮询原始记录](../../runtime/3090-tiering/cold-io.json)

## 有效命中与等待

可选 `DemandMeter` 在每次层缓存 update 入口快照需求。分母取该层此前已经存在的历史 token 对应的有效 KV 字节。B3 常驻层包括在内，新增 token、容量取整和未消费的预取不计入。GPU 命中要求该版本副本在需求时已发布；实际用于本次请求的 GPU load 才可贡献就绪时间。记录同时给出每个历史 token 加权的等待、每次层更新最后一块的等待，以及缓存函数返回的主机墙钟耗时。最后一项包含聚合、回写和诊断开销，不等同于 DMA 时间。

| B3 指标 | Prefill | Decode |
|---|---:|---:|
| 层更新次数（含无历史的首段） | 112 | 140 |
| GPU 已就绪 / 历史需求字节 | 10,289,152 / 22,020,096 | 35,291,136 / 74,547,200 |
| GPU 就绪命中率 | 46.73% | 47.34% |
| 其中常驻层命中字节 | 786,432 | 2,662,400 |
| 平均等待，按层 × 历史 token 加权 | 0.339 ms | 0.445 ms |
| 末块就绪等待，按每次层更新平均 | 0.437 ms | 0.858 ms |
| 层缓存实际返回，按每次层更新平均 | 2.267 ms | 3.726 ms |

首个输出来自 prefill，因此 6 个输出对应 5 次 decode 前向。每层的历史长度在 prefill 为 0、32、64、96，在 decode 为 128 至 132。28 层、单个历史 token 每层 4096 字节由此独立复核分母。小工作点的一次诊断不产生吞吐提升声明。[逐请求原始记录](../../runtime/3090-tiering/three-meter-B3-128.json) · [手算测试](../tests/unit/test_demand_meter.py)

## 复现

在此服务器上以当前检出的仓库及环境 B 执行。每个 GPU 用例独占共享文件锁，结束即释放。复制到其他机器时须配置真实模型 snapshot 与实验目录。实验用的 KV 文件位于临时子目录，按用例关闭后清理。

```bash
r=/root/rivermind-data/CacheHorizon/runtime/3090-tiering
bash "$r/run.sh" native,B2,32 native,B2,128 two,B2,32
bash "$r/run.sh" two,B1,128 three,B1,128 two,B2,128 three,B2,128 two,B3,128 three,B3,128
bash "$r/run.sh" three-bg,B2,128 three-bg-cold,B2,128 three-meter,B3,128 three-bg-span,B2,128
PYTHONPATH=src /opt/cachehorizon/envs/hf/bin/python "$r/verify_cold_io.py"
/opt/conda/bin/python "$r/summarize_tiering.py"
```

已有故障回归覆盖 spill 失败留在温层、stage 读故障、释放，以及后台队列的在途预算、过期任务、运行中拒绝取消、关闭等待和恢复。115 项相关存储/生命周期/HF 检查在禁用 CUDA 的独立进程中通过，GPU 数值与设备读证据由以上真实用例单独验证。[回归日志](../../runtime/3090-tiering/storage-and-tiering-regression.log)

同卡 4B 两档逻辑块、独立可选物理 H2D 合并及故障边界见 [3090 搬运粒度实测](3090_TRANSFER_GRANULARITY.md)。

另用 0.6B、128 个输入、6 个输出及相同 10 MiB 主存预算，验证后台文件 I/O 与可选物理合并同时启用。1573 个逻辑 H2D 通过 1388 次物理拷贝完成。三级回读见证通过，6 步共 911616 个 logits 与原生模型逐位相同。[原始对照](../../runtime/3090-tiering/three-bg-span-B2-128.json)
