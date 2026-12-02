# KV 热度监控与冷热分层迁移（T1 / T2）

> 对应赛题第 1 项“监控 KV 访问模式（频率、最近访问时间等），为每个块定义热度”和第 2 项“热数据留 GPU、温数据迁 CPU、冷数据迁 SSD”。代码：`proj21_core/telemetry.py`、`hotness.py`、`placement.py`、`migration.py`，`proj21_hf/tiering.py`、`transfer.py`、`cache.py`。本文的数字都是 CPU 上的正确性与开销数据，不是 GPU 性能数据。

## 1. 结论

- **T1 已有可解释的访问记录和热度**：只计真实读写（attention 读了 KV、写入了新 token、前缀被复用），不用注意力权重代替访存频率（DEVELOPMENT.md T1 明确不接受）。热度按块 × 层 × KV 头统计，每个值都能说明来源（几次读写、首次与最近访问在第几步、衰减后的每步访问次数）。
- **T2 有了策略和驱动**：放置策略按热度密度依次填 GPU、CPU、SSD 的字节预算，迁移经统一分配器的迁移事务执行，每个决定带理由写进事件日志。
- **模式 B 第一次用上了 SSD**：`TieredCache(tiering=HotnessTiering(...))` 不改模型代码，在 CPU 预算小于 KV 时把冷块放到 SSD 文件，加载前暂存回 CPU。B1、B2、B3 下 `generate` 的 token、每步 logits 和最终 KV 与原生 `DynamicCache` 逐位一致。
- **一个必须说清的事实**：精确的 dense 注意力在每个解码步都把每层、每个 KV 头的全部已缓存块读一遍，所以各层、各头的访问频率实测是一样的（见第 6 节的数据）。赛题说的“不同层、不同头频率不同”只在模型或适配器让它成为事实时出现：滑窗或混合层、各层 KV 头数不同、模式 A 的前缀跨请求复用。监控器如实记录给它的访问，不编造差异；层之间真正不同的是每次 update 的实测等待，它进入 `rank_layers` 的排序。

## 2. 热度定义（`hotness.py`）

时间用逻辑步：模式 B 一步是一次前向，回放里一步是一个请求，所以同一份日志在任何机器上复算出同样的热度。

对一个单元（一个块的一层、一组 KV 头），在第 `now` 步，半衰期 `H` 步，`d = 2^(-1/H)`：

| 字段 | 含义 |
|---|---|
| `reads`、`writes` | 真实读、写次数 |
| `first`、`last`、`recency` | 首次和最近一次访问的步，`now − last` |
| `crf = Σ d^(now − t)` | LRFU 的“近期 + 频率”合成值：每次访问加 1，每 `H` 步减半 |
| `rate = crf / Σ_{s=0..now−first} d^s` | 自首次访问以来、按衰减加权的每步访问次数。每步都被读的块不论多老都是 1；很久以前用过一次的块趋于 0 |

放置用 `rate` 排序。`Heat.explain()` 给出一句话解释，例如 `block 3 layer 5: 120 reads + 16 writes since step 40, last at step 159 (1 steps ago); crf 15.2, rate 1.02 accesses/step`。

`touch`（vLLM GPU 保留时为调整顺序做的刷新）单独计数，不产生热度，避免策略给自己制造热度（DEVELOPMENT.md §4.2）。

**两种记录方式，结果相同。** 键控 `access(block, layer=, head=)`：任意块 id（模式 A 的前缀链键），每次 O(1)。区间 `access_range(layer, lo, hi, head=)`：一层（一组头）里块号 `[lo, hi)` 一次记完。模式 B 每次 update 都读整层，逐块记录会让每次 update 的开销随上下文线性增长；区间记录用差分数组记计数和 `crf` 权重、用分段常数表记首次/最近访问，只在查询时展开，所以每次 update 的开销与上下文长度无关（实测见第 7 节）。单测用逐块暴力计算对拍了 200 组随机区间。

## 3. 事件与三档记录（`telemetry.py`）

一种事件结构：`READ`/`WRITE`（真实访问）、`TOUCH`、`TRANSFER`（带 `demand/submit/done/ready` 四个时刻，访问延迟 = `ready − demand`）、`DECISION`（放置决定和理由）、`STEP`。

| 档位 | 做什么 |
|---|---|
| `off` | 什么都不记，测开销的基线 |
| `benchmark` | 只在内存里按（类型, 原因）计事件数、字节、token，和 `ready − demand` 的 4 倍分桶直方图，关键路径上没有文件 I/O |
| `debug` | 同样的计数，另外把每个事件经有界缓冲写进 JSONL |

交叉核对：`summarize(read_events(log))` 与 debug 运行自己在内存里的计数逐项相等，与另一次 benchmark 运行的事件数、字节数、token 数也相等（等待时间是墙钟，不比）；`HotnessMonitor.replay(log)` 复算出的热度与在线结果完全相同。两点都有测试，包括模式 B 的完整运行。

## 4. 放置策略（`placement.py`）

把一次访问从第 `k` 层存储取来，代价约为 `nbytes × seconds_per_byte[k]`，所以一种放置每步的期望代价是 `Σ rate × weight × nbytes × seconds_per_byte[层]`。每个单元搬到更快一层的收益都和它的字节数成正比，排序键就是密度 `rate × weight`：最密的先填 GPU，再填 CPU，剩下的放 SSD。单元等大时这是最优解（单测对 150 组随机实例做了穷举对拍），不等大时是 first-fit 近似。

- **自适应**：策略本身不绑定任何模型。单元字节来自 KV 几何（层数、KV 头数、head_dim、dtype、块大小），单元个数来自序列长度，预算来自设备容量，所以“还能放进 CPU 的最低密度”（`Plan.thresholds`）随模型和输入移动，而不是固定的冷热阈值。单测验证了块越大、序列越长，CPU 门槛越高。
- **防抖**：已在某层的单元竞争该层时密度上浮 `hysteresis`（默认 10%），密度相同时先保持原位，再按 `order` 决定。
- **迁移预算**：`max_move_bytes` 限制一次计划搬多少字节；先降级（最冷的先走，腾空间），再升级（最热的先进），超出的进 `deferred`。
- **约束**：只有一个可选层的单元先放（模式 B 未写满的尾块只能在 CPU）；哪儿都放不下的单元原地不动，列入 `overflow`。
- **解释**：`Plan.explain(key)` 例如 `(0, 0): rate 0.964 x weight 1.000 = density 0.964, 4096 B; rank 193 of 248 candidates for SSD; CPU admits density >= 0.971; stays`。

循环访问的特殊性：解码按层号顺序、每步把每层读一遍，是典型的循环访问。按最近访问排序（LRU）在循环访问大于缓存时最差，因为它恰好赶走下一步要用的块；按频率密度排序时这些块优先级相同，滞回让一个固定子集留在快层，这正是循环访问下的最优做法（B3 的常驻层也是这个道理）。

`rank_layers` 给 B3 常驻层候选排序：每层每步的代价 = 每步访问次数 ×（该层 KV 字节 / 链路带宽 + 实测每次 update 等待），代价越大越值得常驻。带宽默认 25 GB/s 是假设，P0 实测后替换。

## 5. 接入

### 5.1 模式 B（`proj21_hf/tiering.py`）

```python
tiering = HotnessTiering(TieringConfig(), telemetry=Telemetry("benchmark"))
alloc = build_allocator(..., ssd_path="/nvme/kv.bin", ssd_bytes=64 << 30)
cache = TieredCache(num_layers, alloc, level="B2", tiering=tiering)
model.generate(..., cache=cache, prefill_chunk_size=C)   # 模型代码不变
```

- **观测**：每次 `update` 记一次读（本层全部块）和一次写（新 token 所在的块），层号不大于上一次时算新的前向。没有 SSD 层时只做监控。`tiering=None` 时每次 update 只多一次属性检查。
- **GPU（热）**：B3 的常驻层，集合在建 cache 时由 `residency.choose` 定；`rank_layers` 提供按热度和实测等待的排序，供 B3 线程做“热度排序 vs 均匀分布”的对照。
- **CPU（温）/ SSD（冷）**：以（层, 块）为单元。每个前向开始时，如果 CPU 放不下本前向新增的块加两层冷块的暂存，或者距上次规划已有 `interval` 个前向，就重新规划。CPU 预算 = 页池（或 `cpu_limit`）− 本前向新增块（由第一层的新 token 数算出：prefill chunk 或一个 decode token）− `slack_rows` 行空余（让 spill 成批发生）− 两层冷块的暂存空间（按计划自身最大的冷层迭代到够用）。
- **数据通路**：冷块只在 SSD 上。加载前 `TransferEngine.stage` 先 SSD→CPU 暂存再 CPU→GPU，本层 update 结束后丢掉暂存副本。B2/B3 预取下一层时只提交暂存、先预取温块，不等 SSD；下一层 `acquire` 再等暂存完成（计入 `LayerStats.stage_wait_seconds`，`rank_layers` 把它算进实测等待）并加载冷块，这样 SSD 读和当前层计算可以重叠。没有冷块的层不 poll，只查副本表；`migrate` 做 spill（CPU→SSD）和 promote（SSD→CPU），都经统一分配器的迁移事务，被搬的源在读者和在途操作结束后才回收。写回或暂存缺 CPU 空间时先等在途 spill。B1 写回判断“未变化”时现在也认 SSD 上的当前副本，避免把刚 spill 的块又写回 CPU。
- **失败**：spill 失败时块留在 CPU，下个前向修正冷块表；暂存读失败抛 `TieredCacheError`，之后只能 `release()`。都有故障注入测试。
- **范围**：B1–B3。B0 每次 update 把整层重写回 CPU，是正确性参照，不接 tiering。

dense 注意力下冷块每一步都要从 SSD 读一次，所以 SSD 在模式 B 里是**容量扩展**（CPU 放不下时让更长的上下文还能跑完），不是加速；策略的作用是让 SSD 上的字节尽量少、并均匀分布到各层，使每层的 SSD 读尽量能和前一层的计算重叠。

### 5.2 模式 A 的接口（`migration.py`）

vLLM 适配器（P3）的用法：前缀命中记 `READ`、存块记 `WRITE`（键控，键为前缀链键，`layer=None` 表示块跨全部层），GPU 保留的 touch 记 `touch`；对它管理的块（CPU primary 或 SSD）各建一个 `Unit`，用 CPU、SSD 预算调用 `TieringPolicy.plan`，再用 `MigrationDriver.apply(plan, handles)` 执行。框架拥有的副本 core 不搬（分配器会拒绝），适配器通过自己的 `submit` 以 `source_buffer` 交出数据。`tests/unit/test_migration.py` 用真实 CPU 页池和 SSD 文件跑通了这条路径：每步访问的块进 GPU，隔步访问的留 CPU，只用过一次的去 SSD，之后重新变热的块被升回 CPU，数据逐字节保持。

## 6. 验证

| 测试 | 内容 |
|---|---|
| `tests/unit/test_telemetry.py` | 事件 JSON 往返；off 不记；benchmark 计数；debug 日志复算出相同计数 |
| `tests/unit/test_hotness.py` | 公式；每步访问 `rate = 1`；touch 不计；区间记录与逐块暴力计算对拍（200 组随机）；解码模式；长时间运行不溢出；日志复算 |
| `tests/unit/test_placement.py` | 填充顺序与门槛；等大单元穷举最优（150 组）；滞回；平局顺序；单层单元优先；溢出；迁移预算；门槛随块大小与序列长度变化；`rank_layers` |
| `tests/unit/test_migration.py` | 热度 → 计划 → 迁移，真实 CPU 页池 + SSD 文件；被拒迁移记原因；touch 不保热 |
| `tests/integration/hf/test_tiering.py` | B1–B3 + SSD 冷块随机 KV 逐位一致、主副本一致、冷块确实只在 SSD；冷块按“最老、各层轮流”选；CPU 够用时无 SSD 流量；spill 失败与暂存失败；拒绝 B0 与复用；模式 B 监控计数与日志复算；tiny Qwen3 `generate` 在 B1–B3 + SSD 冷块下与 `DynamicCache` 逐位一致 |

端到端演示（`scripts/tiering_demo.py`，默认参数：8 层、4 头 / 2 KV 头、head_dim 16、fp32，prompt 512、生成 64、chunk 128、块 16 token，B2，CPU 预算为 KV 的一半；环境 B 的 CPU，层槽在 CPU 上模拟。**只说明正确性和开销，不代表 GPU 性能**）：

| 变体 | 与 DynamicCache 逐位一致 | ms / 生成 token | SSD 暂存字节 | spill 字节 |
|---|---|---|---|---|
| off（无 hook） | 是 | 39.2 | 0 | 0 |
| monitor（只监控） | 是 | 40.5 | 0 | 0 |
| ssd（冷块在 SSD） | 是 | 62.8 | 64.7 MB | 1.0 MB |

ssd 变体的 8 层每层 36 块，冷块 30–32 块；各层 `mean_rate` 都是 1.046（读 2252 次、写 95 次，完全相同），这就是第 1 节说的“dense 注意力下各层频率一样”。实测等待最大的是第 0 层（它的预取跨过前向边界），`rank_layers` 因此把它排在第一。

## 7. 开销

- 监控每层每次 update：约 2.9 µs（telemetry off），8.8 µs（benchmark）；每层 64、2048、8192 块时都一样，与上下文长度无关（本机 Python 3.13，`proj21_core` 纯 Python）。演示里 monitor 与 off 的每 token 时间差在噪声内。
- 重新规划：36 层 × 2048 块 = 73,728 个单元时，展开热度并建单元约 0.2 s，规划约 0.3 s（纯 Python）。只在 CPU 压力下（每 `slack_rows` 行块一次）或每 `interval` 个前向发生；在 Qwen3-4B、32K 上下文的规模下大约每 128 个解码步一次。若 GPU 实测显示它影响 TPOT，可把规划挪到单独线程，或按层分批。

## 8. 局限与后续

1. P1 的 `SsdBackend` 在 poll 里同步执行 I/O，暂存会阻塞主机线程（GPU 仍在执行已排队的计算）。真正异步需要 `aio.py`（P2）。
2. 带宽参数（CPU 25 GB/s、SSD 3 GB/s）是假设，只决定排序；P0 实测后替换，代价估计才有绝对意义。
3. 模式 B 的块按 token 主序存放，一个 token 的全部 KV 头连在一起，所以放置粒度是（层, 块），不能按头放置。监控支持按头统计，但只有适配器报告按头的访问时才有意义，精确 dense 注意力没有这种访问。
4. GPU 上的实测（暂存与计算的重叠、规划开销对 TPOT 的影响）待环境 B 的 GPU 服务器。
5. B3 的常驻层集合在建 cache 时固定；运行中按热度调整常驻集合需要常驻区与流式层之间的迁移，留待 B3 线程的评估结果决定是否值得做。
