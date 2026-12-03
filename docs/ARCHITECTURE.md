# CacheHorizon 代码结构

> 依据：`DEVELOPMENT.md` v1.0.1 §2–§3，`docs/EXECUTION_PLAN.md`，`docs/RESEARCH_PLAN.md`。本文只规定代码怎么组织、包之间怎么依赖、物理资源归谁管；功能与验收要求以 `DEVELOPMENT.md` 为准。
>
> 标记：**[已有]** 是验证包 v4 中已跑通、原样迁入的代码；**P1–P5** 是计划模块所属阶段。按规范 §3，计划模块写到时才建，不提前建空目录。修订记录见文末。

## 1. 顶层目录

```text
CacheHorizon/
├── src/
│   ├── proj21_core/      共享核心，只用标准库：身份、元数据、状态机、替换策略、恢复调度、事件、计量、回放与仿真
│   ├── proj21_storage/   内存后端、CPU 页池、SSD extent、异步 I/O（P1–P2）
│   ├── proj21_vllm/      模式 A 适配：connector、CachePolicy、SSD tier、GPU 前缀链保护（P3）
│   └── proj21_hf/        模式 B 适配：B0–B3 分级执行、自定义 Cache、GPU 层槽、数值校验（P4）
├── probes_hf/            [已有] HF 接口探针与 CPU 依赖锁，作为证据原样保留
├── probes_vllm/          [已有] vLLM 工厂、块池探针与 CPU 依赖锁，原样保留；新增探针也放这里
├── tests/
│   ├── unit/             [已有] 只用标准库，任何机器都能跑，每次合入必跑
│   ├── stress/           分配器与迁移的随机压力和不变量检查（P1–P2）
│   ├── integration/      vllm/ 与 hf/；对应框架未安装时自动跳过（P3、P4）
│   └── gpu/              无 CUDA 时自动跳过，结果记为“待 GPU 验收”（P3、P4）
├── scripts/              [已有] replay_trace.py；之后加 trace 下载、仿真、链路微基准、A/B 运行入口
├── configs/              A/B 运行、负载、替换策略、恢复调度、容量配置，TOML 格式（P1 起）
├── environments/         A/B 的 GPU 依赖锁（租到服务器后建；CPU 锁暂在 probes_* 中）
├── data/
│   ├── samples/          [已有] traceA 前 1000 条样本、上游许可证、来源说明
│   └── traces/           完整 trace A/B，由脚本下载并校验 SHA-256，不进 Git
├── results/
│   └── validation_v4/    [已有] v4 逻辑回放结果与源码审计记录
├── docs/                 本文件、执行计划、研究计划、30 页 v4 报告、基准文件哈希
├── validation/           [已有] proj21_validation_v4.zip 原始归档，不再修改
├── archive/              旧 v1.0 规范与旧 20/28 页报告，只作历史记录
├── DEVELOPMENT.md        开发与验收规范 v1.0.1
├── pyproject.toml        单一发行包 proj21，没有第三方依赖
└── README.md
```

与规范 §3 的结构相比，只多了 `data/`（样本与完整 trace 的位置）和 `archive/`（执行计划 §6 的要求）。

## 2. 包的依赖方向

```text
proj21_vllm ──┐
              ├──► proj21_storage ──► proj21_core ──► 标准库
proj21_hf ────┘
```

| 包 | 允许导入 | 禁止导入 | 运行环境 |
|---|---|---|---|
| `proj21_core` | 标准库 | 任何第三方包，以及本项目其他包 | 任意 Python ≥ 3.11，含 Windows |
| `proj21_storage` | 标准库、`proj21_core`；torch 只能在函数内部按需导入 | vllm、transformers、两个适配器 | 同上；pinned 内存需要 torch |
| `proj21_vllm` | core、storage、vllm 及其依赖 | `proj21_hf` | 环境 A（Linux 或 WSL） |
| `proj21_hf` | core、storage、torch、transformers | vllm、`proj21_vllm` | 环境 B |

`tests/unit/test_import_boundaries.py` 用语法树检查这张表，违反即失败。这样纯 CPU 测试不会因为没装推理框架而失败（规范 §2.2），A/B 两套依赖也不会互相渗透。

全仓库只有一个 `pyproject.toml`（发行包名 `proj21`，`dependencies = []`）。A/B 隔离靠两套独立环境和各自的锁文件，而不是拆成多个发行包：每个环境里执行 `pip install -e .`，框架版本由该环境的锁文件决定。

## 3. 资源所有权

每块物理空间只有一个所有者有权分配和释放。core 的迁移事务决定“什么时候可以回收”，但释放调用只发给该资源的所有者；框架拥有的资源，core 只观察和记账，不分配、不释放、不增减引用（§3.1）。

| 物理资源 | 唯一所有者（分配与释放） | core 记录的内容 | 约束 |
|---|---|---|---|
| vLLM GPU 物理块 | vLLM `BlockPool` | 逻辑身份、副本状态、观察到的引用 | `gpu_retention` 只在 scheduler 串行回调中对已缓存空闲块成对 touch/free，只释放本轮自己取得的引用（§4.2） |
| 模式 A 的 CPU primary 内存 | vLLM offloading 的 CPU 管理器（`vllm/v1/kv_offload/cpu/manager.py`） | 同上 | `cache_policy` 只经官方 CachePolicy 接口影响保留与淘汰；`ssd_tier` 只读写框架交来的 primary 内存视图 |
| SSD extent | `proj21_storage.extent`（模式 A 经 `ssd_tier` 使用，模式 B 经 `ssd_backend.SsdBackend` 存冷块） | 副本、代次、有效长度 | 只在迁移事务的回收步骤释放 |
| 自研 CPU 页池与 pinned staging | `proj21_storage.cpu_pool` | 同上 | 模式 B 的 CPU 完整主副本从这里分配 |
| HF GPU 层槽 | `proj21_hf.layer_slots` | 副本状态 | 覆盖前必须等事件依赖（§5.1） |
| 逻辑身份、副本表、引用记录 | `proj21_core` | — | 只有 core 能修改 |

**模式 A 的 CPU 层（暂定，待探针确认）。** v4 源码审计显示：CachePolicy 只管 CPU primary 的保留与淘汰；SecondaryTierManager 运行在 scheduler 侧，数据路径是 GPU → CPU primary → SSD，进行中的 store 所用 primary slots 由框架引用保护。因此暂定 CPU primary 内存归 vLLM 所有，自研 CPU 页池在模式 A 不为它重复分配，core 只镜像其元数据，避免重复分配和重复记账。vLLM 能否让外部接管 CPU primary 的物理分配，在 P0 用探针（计划 `probes_vllm/probe_cpu_primary_ownership.py`）确认；确认可行后再评估是否改由 `cpu_pool` 提供。这不影响 T3：自研 CPU 页池承担模式 B 的主副本与 staging，自研 SSD extent 承担模式 A 的 SSD 层，也承担模式 B 的冷块。

## 4. 模块划分

### 4.1 `proj21_core`

缓存相关的决策分成四类，各自独立：

| 决策 | 回答的问题 | 位置 |
|---|---|---|
| 替换策略 | 保留哪些块、淘汰哪些块 | `policy/` |
| 恢复调度 | 哪些块先搬、什么时候搬、在途预算多少 | `scheduling/` |
| 存储分配 | 在哪里分配物理空间 | `allocator.py` 与 `proj21_storage` |
| 迁移执行 | 怎样安全完成实际传输 | `lifecycle.py` 与各后端 |

研究计划 §2 的第一轮实验固定放置、只比较恢复调度；分开之后，只需固定 `policy` 配置、切换 `scheduling` 配置。

| 模块 | 职责 | 依据 | 阶段 |
|---|---|---|---|
| `trace.py` [已有] | trace 解析、前缀链身份、三级逻辑 LRU 回放；扩展为流式读取完整 trace A/B，现有接口不变 | §6.1 | P1 |
| `identity.py` | namespace（模型与权重版本、tokenizer、KV 精度与布局、缓存组/层）、前缀链键、逻辑句柄与 generation；`prefix_keys` 迁到这里，`trace.py` 保留同名导出 | §3.1 | P1 |
| `metadata.py` | 逻辑块元数据：有效 token 范围、有效字节与分配字节、副本表（一个逻辑块可有多个物理副本）、引用与 pin 计数 | §3.1、§3.2 | P1 |
| `lifecycle.py` | 副本状态（就绪、在途、失败/取消、可回收）与迁移六步：预留 → 提交 → 完成并校验代次 → 发布 → 等待读者与在途操作结束 → 回收 | §3.2 | P1 |
| `tiers.py` | `TierBackend` 协议（预留、提交读写、轮询完成、释放），由 storage 和两个适配器分别实现 | §3.1 | P1 |
| `allocator.py` | 统一逻辑接口 `allocate / append / lookup / retain / release / pin / unpin / submit_migration / poll_completions`；docstring 写明调用者、所有权、失败语义与释放责任。它是后端 `reserve/release` 的唯一调用者：空间不足返回 `None` 且不改状态，逻辑上被拒抛 `LifecycleError` 且不改状态，后端与记账不一致抛 `AllocatorError`。每层最多一份副本（同层只能显式 `move` 搬迁）；拷贝至少一侧可主机寻址，不可寻址的一侧（SSD）执行 I/O，GPU↔SSD 经 CPU；框架拥有的源由适配器以 `source_buffer` 交出 | §3.1 | P1 |
| `telemetry.py` | 统一事件结构与 off / benchmark / debug 三档记录（见第 5 节）；人工 touch 刷新是单独的事件类型，不计入访问和命中。已实现：事件分 READ/WRITE（真实访问）、TOUCH、TRANSFER（带 demand/submit/done/ready）、DECISION（带理由）、STEP；benchmark 只做内存计数和 `ready − demand` 直方图，debug 另写 JSONL，`summarize(read_events(log))` 与内存计数逐项一致 | T1、§4.2 | P1 |
| `hotness.py` | 可解释热度（最近真实访问、复用次数）；在线更新，也能从完整日志复算。已实现 `HotnessMonitor`：按块 × 层 × KV 头记录真实读写（逻辑时间按前向或请求计步），给出读写次数、首次/最近访问、LRFU 式 `crf` 与按年龄归一的 `rate`（每步衰减访问次数，每步都被读的块为 1）；任意块 id 的键控记录（模式 A）与按层的块区间记录（模式 B，一次调用记一层全部块，开销与上下文长度无关）；`replay` 从 debug 日志复算出相同热度。详见 `docs/T1_T2_HOTNESS_TIERING.md` | T1 | P1 |
| `placement.py` | 热度驱动的分层放置（T2 策略）：按密度 `rate × weight` 依次填 GPU、CPU、SSD 预算，字节来自 KV 几何、单元数来自序列长度，所以门槛随模型和输入变化；滞回防抖、单次迁移字节上限、只有一个可选层的单元先放；每个决定可解释（`Plan.explain`）。`rank_layers` 按“每步访问 ×（字节/带宽 + 实测等待）”给 B3 常驻层排序 | T2 | P1 |
| `migration.py` | 把放置计划经统一分配器执行（`submit_migration(move=True)`），被拒的迁移（钉住、在途、无空间、块已不存在）跳过并记原因，每个决定发 DECISION 事件；模式 A 的接口在这里（键控热度 + CPU/SSD 预算 + 本驱动） | T2 | P1 |
| `metrics.py` | 四项核心指标与补充指标；回放、仿真、真机共用同一份计算代码，输出注明结果类别 | §7.1、§6.2 | P1 |
| `policy/` | 替换策略：`base`、`lru`、`lfu`、`arc` | §6.4 | P1 |
| `scheduling/` | 恢复调度：`base`（含 SSD 读/写回/空闲的选择接口与基线静态写策略）、`demand_first`、`fixed_window`（PCR 固定窗口机制移植）、`edf`、`deadline`（主攻第一轮：截止时间感知的读顺序）、`budget`（`deadline_bw`，主攻完整版：再加 SSD 带宽预算） | 研究计划 §2 | P1 起 |
| `sim/` | 离散事件仿真：请求到达、链路带宽与排队、staging 上限、I/O 完成、需求就绪、活跃 decode 预算；每个带宽与时延参数标注来源或标为“假设” | §6.2、研究计划 §2.2 | P1 |

主攻的 `deadline` 分三步推进，不等到 P5 才开始：

| 阶段 | 要求 |
|---|---|
| P1 | 最小可运行版本，与 `demand_first`、`fixed_window`、`edf` 一起在离散事件仿真中比较，供 P1 评审决定是否继续投入 |
| P3 | 接入真实 vLLM 调度与 SSD 恢复路径 |
| P5 | 按实测结果优化参数、做消融 |

### 4.2 `proj21_storage`

| 模块 | 职责 | 阶段 |
|---|---|---|
| `memory.py` | 纯内存 `TierBackend`，可注入延迟、失败、取消；先用它验证统一分配接口与迁移事务，再换真实 CPU/SSD 后端 | P1 |
| `extent.py` | SSD extent 空闲表：分配、相邻合并、回收。不变量：空闲区间不重叠、容量守恒、同一 extent 不重复释放 | P1–P2 |
| `size_class.py` | CPU 大小类别页池记账；持续增长或释放造成类别失衡时调整或回收；碎片整理时 `drain` 让稀疏 slab 停止接收新页，页迁走后整块还给共享池 | P1–P2 |
| `cpu_pool.py` | CPU 物理页池与有界 pinned staging 池；装了 torch 用 pinned tensor，没装时用 bytearray，分配器测试在任何机器上都能跑 | P1–P2 |
| `ssd_file.py` | SSD 文件后端：预分配文件、按 extent 读写；Linux 用 `os.pread`/`os.pwrite`，Windows 开发机用 seek 后备实现；可注入短读写、I/O 错误、磁盘写满 | P1–P2 |
| `cpu_backend.py` | `CpuPoolBackend`：基于 `cpu_pool` 的 CPU 层 `AddressableTier`，所有者 `STORAGE_CPU_POOL`（模式 B 的 CPU 主副本）；主机拷贝在 `submit_*` 内同步完成，下次轮询报告，`cancel` 恒为 `False`；预留与 I/O 覆盖整个槽位；`drain_slab` 返回稀疏 slab 中的预留，调用方用同层 move 迁走即可释放该 slab | P1 |
| `ssd_backend.py` | `SsdBackend`：基于 `ssd_file` 的 SSD 层 `TierBackend`，所有者 `STORAGE_EXTENT`，不可寻址；P1 中 `submit_*` 只排队，I/O 在 `poll_completions` 里按提交顺序同步执行，排队中的操作可取消；`OSError` 变成一条 `FAILED` 完成记录；真正异步的版本是 `aio.py` | P1 |
| `errors.py` | 存储层共用异常与失败语义：容量不足返回 `None` 不抛异常；重复、过期或外来句柄的释放抛 `InvalidFreeError` 且不改状态；经失效句柄访问数据抛 `StaleAllocationError` | P1 |
| `aio.py` | 线程式 SSD I/O：`AsyncSsdBackend` 的工作线程执行文件读写，轮询只取完成记录。不同 extent 按提交优先级及工作线程数、在途字节预算调度，同一 extent 保序。排队可取消，关闭时等待正在运行的 I/O。模式 B 通过 `build_allocator(ssd_workers=..., ssd_max_inflight_bytes=...)` 启用，默认走既有轮询执行路径 | P2 |

分配粒度与 I/O 粒度分开：映射保留层、token 范围和有效长度，聚合传输不把 padding 当作有效 KV（§3.1）。

### 4.3 `proj21_vllm`（P3，只在环境 A）

| 模块 | 职责 |
|---|---|
| `connector.py` | 自定义 connector，经 `kv_connector_module_path` 加载；覆写 `bind_gpu_block_pool()` 取得 scheduler 的块池；把框架事件转换成 core 事件 |
| `gpu_retention.py` | GPU 前缀链保护：§4.2 的四项候选条件，按依赖逆序成对 touch/free，只在 scheduler 串行回调中执行；合入门槛未通过就关闭，回退原生策略 |
| `cache_policy.py` | 自定义 `CachePolicy`：只做 CPU primary 的替换决策，委托 `proj21_core.policy` |
| `ssd_tier.py` | 自研 `SecondaryTierManager`，经 `secondary_tiers` 的自定义 `type`（类名）和 `module_path` 加载，类名不用 `fs`；底层是 `proj21_storage`，I/O 顺序与在途预算来自 `proj21_core.scheduling` |

CachePolicy 只管 CPU 缓存替换，不默认拥有恢复 I/O 的调度权。恢复调度在模式 A 的候选接入点是 `connector.py`（何时发起加载）和 `ssd_tier.py`（I/O 队列顺序与在途预算），实际可控范围在 P3 用探针确认。

### 4.4 `proj21_hf`（P4，只在环境 B）

按级别递进实现。每一级都是独立的配置开关，B0 始终保留可运行：

| 级别 | 内容 | 启用条件 |
|---|---|---|
| B0 | 同步按层加载、整层回写，完整 prefill/decode | 正确性基准，§5.2 两档数值检查的参照 |
| B1 | 增量回写：只写新增 token 与真实修改块 | 与 B0 同输入逐位一致 |
| B2 | GPU 两槽双缓冲、异步预取、事件依赖 | 层槽生命周期测试通过，且与 B0 逐位一致 |
| B3 | 常驻层集合与 prefill chunk 大小联合选择（研究计划 §3 备选创新） | 改变 chunk 时按 §5.2 第二档容差验收 |

B1–B3 分别用于验证各自机制的贡献，消融时逐级开关。某一级在 12/12 前未通过验收，就回退到上一个已验证级别并标注性能缺口（执行计划 §3），已跑通的长序列能力不受影响。

| 模块 | 职责 |
|---|---|
| `cache.py` | `Cache` 与 `CacheLayerMixin` 子类：CPU 完整主副本加 GPU 层槽，满足 update、mask、位置、长度、kwargs 契约。已实现 B0–B3（`TieredCache`）：块按 token 主序存放（每个 token 先 K 后 V，各为 `[batch, kv_heads, head_dim]`），主副本与层槽都经统一分配器分配和迁移；交给 attention 的是与原生 `DynamicCache` 相同的 contiguous `[batch, kv_heads, seq, head_dim]`，由层槽在设备上重排一次得到，不与层槽共享内存，所以重排是层槽的最后一个读者 |
| `layer_slots.py` | B0 单槽同步；B2 当前层与下一层两个槽，H2D 完成事件之后才交给 attention，所有读者和 D2H 完成之后才覆盖。已实现 `LayerSlotBackend`：分配器的 GPU 层（所有者 `HF_LAYER_SLOTS`），不可主机寻址，由它执行 H2D/D2H；可分成多个槽（`using` 选槽）。同步模式（B0/B1）在当前流上拷贝并等待；异步模式（B2）H2D、D2H 各走一条侧流并以 CUDA event 完成，D2H 先等计算流事件，释放的字节记一个计算流事件，之后写入这些字节的 H2D 先等它；无 CUDA 时用延迟执行模拟（等待时才拷贝），漏掉的依赖会读到旧数据 |
| `transfer.py` | `TransferEngine`：提交、等待并统计 `TieredCache` 的所有拷贝。B0 整层回写，B1 增量回写，B2 两槽归属、预取下一层（最后一层预取下一次前向的第 0 层）、回写不等待，只在要用数据或缺空间时等待；未用的预取计为浪费。每次传输记录 demand（层的 update 需要它的时刻）与核心 `Transfer` 的 submit/done/ready（`TransferRecord`、`LayerStats`）。CPU 主副本本身是 pinned 页池，H2D/D2H 直接读写它，不经 staging。分配器有 SSD 层时：只在 SSD 上的冷块加载前先 SSD→CPU 暂存（stage，等待完成），用完后丢掉暂存副本；`migrate` 在 CPU 与 SSD 之间搬块的主副本（spill/promote，不等待），写回或暂存缺 CPU 空间时先等在途 spill；没有 SSD 层时这些都不走 |
| `tiering.py` | `HotnessTiering`：经 `TieredCache(tiering=...)` 接入，不改模型代码。每次 `update` 记一次读（本层全部块）和一次写（新 token 所在块），按前向计步；有 SSD 层时以 (层, 块) 为单元，按热度把温块留在 CPU、冷块放 SSD，未写满的尾块固定在 CPU；每个前向开始时若 CPU 放不下本前向新增块加两层冷块暂存，或每隔 `interval` 个前向，重新规划。只支持 B1–B3（B0 是整层重写的参照级别）。`rank_layers` 给 B3 常驻层候选排序 |
| `demand.py` | 模式 B 可选的逐层诊断。以 cache update 入口为需求时刻，用已发布且版本有效的 GPU 副本计入有效历史 KV 字节；记录按需使用的 GPU 加载发布时间及 cache update 的主机实际返回，两类时间分别按 prefill/decode 汇总。B3 常驻层纳入，新增 token、块填充和未使用的预取不进命中分母（开发规范 §7.1；[RTX 3090 实测与复现](3090_TIERING.md)） |
| `residency.py` | B3：在实测显存约束下选择常驻层集合与 chunk 大小。已实现：`traffic` 精确给出一次请求（按 chunk 分块 prefill 加 decode）各流式层的 H2D/D2H 字节（`traffic_of` 接受任意前向长度序列，例如 Transformers 4.5x 把最后一个 prompt token 单独前向一次），与执行计划 §4 的表格和缓存实测统计逐字节一致；最后一次前向末尾对下一轮首个流式层的预取用不上，至多多搬一层 KV，计入 `wasted_prefetch_bytes`；`cache_bytes` 给出两个层槽与常驻区按块和对齐取整后的显存，`gather_bytes` 给出每次 `update` 把整层 KV 拼成连续副本交给 attention 的瞬时显存（拼接一份加 K/V 拷贝一份，峰值为该层 KV 的 2 倍，长上下文时与两个层槽同量级），计划的 `gpu_bytes` 是两者之和；`choose` 对每个候选 chunk 取调用方给的显存余量（已扣除实测权重、框架与该 chunk、请求全长下的激活和 attention workspace 峰值，不含任何 KV 存储与 KV 拷贝；分配器取整与碎片未建模，须用 `max_memory_reserved` 实测校准），在放得下的前提下尽量多放常驻层，再按总字节（或给定链路带宽时的传输时间、单步 decode 上限下的 prefill 时间）选最优组合；常驻层在深度上均匀分布。估计只算传输、不含计算与重叠，用于排序候选，须用实测校准。常驻层的 KV 只在 GPU 常驻区，没有 CPU 副本；预取跳过常驻层 |
| `bench.py` | 模式 B 实验测量（`docs/B3_JOINT_OPTIMIZATION.md` 第 4 节）：按官方结构构建随机权重的 Qwen3（不下载），用原生 `DynamicCache`、HF 自带 offloading 或 B0–B3 跑一次 `generate`，记录每个 token 的时刻（TTFT/TPOT/E2E/吞吐）、显存峰值、分层缓存的字节与等待（按首 token 分 prefill/decode，与实际前向序列的精确预测对照）、每个 decode 步的逐块拷贝开销（拷贝次数与平均大小、event 数、缓存内主机时间及其中阻塞与提交的部分，`profile` 时还有计算流空闲时间）、可选的每层 CUDA event 耗时（另按前向汇总），以及 ok/oom/error；`scripts/b3_bench.py` 每个点起一个新进程，并做容量阶梯搜索与链路带宽测量，配置在 `configs/b3_bench.toml` |
| `planner.py` | B3 的自适应选择（`docs/B3_JOINT_OPTIMIZATION.md` §3.4），只用标准库：每个候选 chunk 用显存模型（权重、拟合的 workspace、两槽、拼接副本、分配器余量）求出能放下的最多常驻层，按 B3 实际调度做事件模拟（H2D/D2H 各一条流，链路不是全双工时共用一条通道；两槽、预取与回写依赖）得到 TTFT/TPOT/E2E 与等待，选最快的组合；`calibrate` 从 `b3_bench.py` 的标定结果（逐层或按前向汇总的层时间，剔除溢出到共享内存的运行）拟合 workspace、每层计算时间、层外开销与每次传输的固定开销；`evaluation_points` 生成对比实验的网格与各方法测量点 |
| `runner.py` | 封装 `generate(cache=..., prefill_chunk_size=C, disable_compile=True)`，按配置选择级别，统一计时与 GPU 峰值统计 |
| `numerics.py` | 两档数值检查：同路径逐位比较；整段与分块之间的容差、teacher forcing、首个分叉点 |

## 5. 事件与计量

所有组件使用同一套事件结构，但不强制走同一条高频 JSONL 写入路径：

| 档位 | 记录方式 | 用途 |
|---|---|---|
| `off` | 不记录 | 测量监控开销的基线 |
| `benchmark` | 内存计数器与直方图，有界缓冲批量写出，关键路径上不做文件 I/O | 正式性能实验 |
| `debug` | 每个事件完整写 JSONL | 正确性验证、故障定位 |

- 两档算出的指标必须一致：在小负载上同时跑 `benchmark` 与 `debug`，交叉核对。
- 报告 `off`、`benchmark`、`debug` 三档的 CPU 与内存开销，对应 20% 的系统开销评分。
- 每次 KV 需求与传输记录四个时刻：`demand`（系统提出需求）、`submit`（CPU 侧提交）、`done`（设备或 I/O 实际完成）、`ready`（已发布且依赖满足，可被 attention 消费）。平均访问延迟按 `ready − demand` 计算（§7.1）。CUDA 的 `done` 用 CUDA event 事后读取，不能拿 CPU 提交时间代替，也不在热路径上同步等待；仿真中四个时刻都是仿真时间。

## 6. 三条全局约定

1. **一份决策代码。** 回放、仿真和 vLLM 适配层都调用 `proj21_core.policy` 与 `proj21_core.scheduling`，适配层只做接口转换。仿真中筛选出的策略就是真机上运行的策略。
2. **一套事件结构。** T1 热度和四项指标都从同一种事件计算；逻辑回放、仿真、真机测量的结果分别标注，不混写（§6.2、§7.3）。
3. **逻辑与物理分开。** 统一逻辑接口和状态机在 core；物理空间按第 3 节的所有权表归 storage、适配器或框架。不假定 vLLM 物理页与 HF 层槽的布局相同（§2.1）。

## 7. 测试

- 标准步骤：在所用环境中先执行 `pip install -e .` 安装项目本身（没有第三方依赖），再运行 `python -m unittest discover -s tests -t . -v`；装了 pytest 也可以直接运行 `pytest`。
- `tests/__init__.py` 显式把 `src` 加入模块搜索路径，未安装时单元测试也能运行；这是兜底，不替代安装。
- 每个测试子目录都必须有 `__init__.py`：Python 3.11 起，unittest 只会递归进入普通包。
- `unit/` 每次合入必跑。`stress/` 用随机操作序列检查引用非负、容量守恒、区间不重叠、不重复释放（§3.2）。`integration/` 与 `gpu/` 在条件不满足时跳过，提交说明里注明“待 GPU 验收”，不得标为通过（§8）。

## 8. 配置、数据与结果

- 配置用 TOML，由标准库 `tomllib` 读取，因此要求 Python ≥ 3.11（A/B 环境都是 3.12）。替换策略与恢复调度分别配置。
- 进 Git：代码、配置、锁文件、1000 条样本（818 KB）及其许可证、小型结果。不进 Git：模型权重、完整 trace、大的原始日志、虚拟环境、参考文献 PDF、报名材料（本仓库公开）。
- 每次正式实验在 `results/<日期>-<名称>/` 下保存 `manifest.json`（commit、环境、配置、模型与数据哈希、seed、命令、硬件、指标定义、事件记录档位）和汇总结果；大的原始日志放该目录的 `raw/` 子目录，不进 Git，另行归档（§8）。本地试跑写到 `results/local/`，同样不进 Git。

## 9. P1 开发顺序

```text
P0  工程初始化与基准复现
 │
 ├── 主线一：公共核心   identity、metadata、lifecycle、tiers
 └── 主线二：物理存储   memory、extent、size_class、cpu_pool、ssd_file
 │
统一分配接口与迁移事务：先用 memory 后端验证正确性，再接真实 CPU/SSD；同时完成 telemetry 与 metrics
 │
 ├── 完整 trace A/B 回放：lru、lfu、arc
 └── 离散事件仿真：demand_first、fixed_window、edf、deadline 最小版
 │
P1 研究评估节点（研究计划 §2.2）：决定主攻是否继续投入
```

两条主线并行，由不同成员负责。租到 GPU 后按执行计划先做 P0 微基准，再做 `proj21_vllm`（P3，接入真实 deadline 调度）与 `proj21_hf`（P4，从 B0 开始），同时在 `environments/` 补 GPU 锁文件。

## 10. 角色与目录

| 角色（研究计划 §5） | 主要负责的目录 |
|---|---|
| 成员 A：vLLM、热度与调度 | `src/proj21_vllm/`、`src/proj21_core/policy/`、`src/proj21_core/scheduling/`、`src/proj21_core/hotness.py`、`src/proj21_core/placement.py`、`src/proj21_core/migration.py`、`tests/integration/vllm/` |
| 成员 B：HF 长序列、GPU 正确性 | `src/proj21_hf/`、`tests/integration/hf/`、`tests/gpu/` |
| 成员 C：公共核心、分配器、trace 与评测 | `src/proj21_core/` 其余模块、`src/proj21_storage/`、`scripts/`、`tests/unit/`、`tests/stress/` |

## 修订记录

- v1（2026-11-30）：初稿。
- v2（2026-11-30）：采纳审阅意见。主攻 `deadline` 提前到 P1 仿真；替换策略（`policy/`）与恢复调度（`scheduling/`）分包；新增资源所有权表，暂定模式 A 的 CPU 层归 vLLM 并以探针确认；HF 路径分 B0–B3 四级；事件分 off/benchmark/debug 三档并区分四个时刻；测试先安装项目本身、子目录必须有 `__init__.py`；P1 改为核心与存储两条主线并行，先用内存后端验证。
- v2.1（2026-12-01）：`telemetry.py`、`hotness.py` 已实现；新增 `placement.py`、`migration.py`（热度驱动的放置与迁移）和模式 B 的 `tiering.py`（SSD 冷块），`transfer.py` 增加 SSD 暂存与主副本搬迁。设计与数据见 `docs/T1_T2_HOTNESS_TIERING.md`。
