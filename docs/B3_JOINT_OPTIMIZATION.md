# B3：常驻层集合与 prefill chunk 的自适应联合优化（方法与实验设计）

> v0.1 · 2026-12-01 · 北京时间。P1 两轮仿真判定截止时间恢复调度为 NO-GO（`docs/P1_RECOVERY_SCHEDULING_EVAL.md`，PR #8、#13），按 `docs/RESEARCH_PLAN.md` §2.2 的切换条件，研究重心转到本方向（研究计划 §3 的“备选”）。本文先固定方法与评估口径，再做实验；第 4 节的指标、对照与判定门槛在任何评估数据之前写定，以后若修改须注明日期与原因。
>
> 当前状态：B3 机制、精确字节公式与按显存预算的联合选择已实现（`src/proj21_hf/residency.py`，PR #11）；测量脚本 `scripts/b3_bench.py` 与配置 `configs/b3_bench.toml`（PR #15）；自适应规划、模型拟合与评估点生成已实现（`src/proj21_hf/planner.py`，§3.4），只在合成数据上做过单元测试。全部 GPU 数据尚未完成，本文没有任何实验结果。

## 1. 问题

单条长序列请求，HF 模式 B：CPU 保存全部 KV 主副本，GPU 上两个层槽轮流装入非常驻层，常驻层的 KV 只在 GPU 常驻区。决策变量：

- `R`：常驻层集合（`r = |R|`，以及放在哪些层）；
- `C`：prefill chunk 大小（`generate(prefill_chunk_size=C)`）。

记模型层数 `L`、每层每 token 的 KV 字节 `q = 2 × KV 头数 × 头维 × dtype 字节`、输入长度 `T`、输出长度 `D`、请求最长时的长度 `S = T + D − 1`、GPU 总预算 `M`（CUDA 缓存分配器上限）、权重与框架常驻 `W`。约束（DEVELOPMENT.md §5.1：所有 GPU 占用计入同一峰值）：

```
W + A(C, S) + 2·slot(S) + r·layer(S) + gather(S) ≤ M
```

`layer(S)`、`slot(S)` 是按块与对齐取整后的单层 KV（`residency.cache_bytes`），`gather(S) = 2·S·q` 是每次 `update` 交给 attention 的整层连续副本（`residency.gather_bytes`），`A(C, S)` 是该 chunk、该长度下的激活与 attention workspace（含 sdpa 的掩码、GQA `repeat_kv` 展开等），不含任何 KV 存储。

为什么必须联合决定：

- `C` 增大：prefill 历史重读字节约按 `(L − r)·q·T²/(2C)` 下降，前向次数 `⌈T/C⌉` 减少（每次前向都要重读一遍权重、重新启动全部 kernel），每层计算变长、能掩盖的传输变多；但 `A(C, S)` 随 `C·S` 增长，留给常驻层的空间变少。
- `r` 增大：每个常驻层省掉它在每次前向中的加载与回写，decode 每步 H2D 约为 `(L − r)·S·q`，TPOT 近似随 `L − r` 线性下降；常驻层均匀分布时，每个流式层的预取可与前面更多层的计算重叠。但每个常驻层占一整层 KV。
- 最优点取决于 `M − W`、`L`、`q`（KV 头数与头维）、`T` 与 `D`、链路带宽与计算速度，不存在对所有设备、模型与长度都好的固定 `(R, C)`。因此要按显存余量、模型结构和序列长度自适应地选，这是本方向的创新点。

第一版边界：两个层槽、拼接副本与 `A(C, S)` 都放不下（`r = 0` 也不行）时，请求超出第一版范围，规划报错，不裁剪历史 KV（研究计划 §3）。

## 2. 与直接相关做法的区别

| 做法 | 放置 | 回写 | chunk | 本文对照方式 |
|---|---|---|---|---|
| Transformers `DynamicCache(offloading=True)`（HF offloaded） | 每层都卸载，预取下一层整层 | 每次 `update` 后整层搬回 CPU | 由调用方给定，与放置无关 | 同预算、同 `C` 网格直接实测（方法 `offloaded`） |
| B2（本项目，`R = ∅`） | 两槽轮换，全部流式 | 只写新增 token | 固定 | 机制消融基线 |
| 固定常驻层数（B3-R） | 固定 `r`，均匀分布 | 增量 | 固定 | 单维基线 |
| 只调 chunk（B3-C） | `R = ∅` | 增量 | 在候选中选最优 | 单维基线 |
| 联合（B3-J / B3-A） | 由规划给出 | 增量 | 由规划给出 | 本文主张 |

FlexGen 等工作用代价模型搜索权重、KV 与激活的放置比例，面向批量吞吐；本方向针对单条长请求，只卸载 KV，把 chunked prefill 的 workspace 与常驻层显存放在同一约束中，并利用增量回写与层间预取重叠。与相关工作的逐项差异以 `docs/proj21_23papers_review_v4_30pages.pdf` 的核查为准，正式报告中不把“有卸载”或“有代价模型”本身当作创新证据。

## 3. 模型与决策

### 3.1 字节（已实现，精确）

`residency.traffic`：每个流式层每次 `update` 加载全部已缓存历史、回写新增 token；常驻层不搬运。与 `TieredCache.stats()` 的 `load_bytes`、`writeback_bytes` 逐字节一致（CPU 测试与 CUDA 测试均验证）。另有至多一层 KV 的末尾无用预取，计入 `wasted_prefetch_bytes`。

### 3.2 显存

缓冲（两槽加常驻区）与拼接副本按公式精确计算，CUDA 实测一次 decode `update` 的峰值增量与 `gather_bytes` 逐字节相同（PR #12）。`A(C, S)` 用标定数据拟合双线性模型

```
A(C, S) = a0 + a1·C + a2·S + a3·C·S
```

标定点（§4.6 的 calibration 阶段）：全部层常驻的 B3 不搬运任何数据，其峰值减去权重、缓冲与拼接副本即为 `A`。拟合只用 `S ≤ 16K` 的标定点，在更长的评估点上检验预测误差，并加安全余量（取标定残差最大值与 256 MiB 的较大者，实测后确定并写入本文）。分配器取整与碎片按 `max_memory_reserved / max_memory_allocated` 的实测比值计入。

### 3.3 时间

每层计算时间 `t(C, S) = b0 + b1·C + b2·C·S + b3·S` 由标定运行的层事件（CUDA event，不同步）拟合：`b2` 是注意力的算术量（每个查询对每个位置），`b3` 是每次前向把该层整段 KV 读一遍、拼接一遍的访存量，decode（`C = 1`）时它占主导，只用 `b2` 会把长上下文的 decode 低估一个数量级；链路 H2D/D2H 有效带宽由 `b3_bench.py link` 测得；每次块拷贝有两种固定开销，由 B2 标定运行拟合：占用拷贝通道的 `seconds_per_transfer`，与主机提交一次拷贝的 `submit_seconds`（分配器记账、event；提交期间同一线程不能发起该层的计算，所以它推迟计算时钟，见 §4.10）。按 B3 的实际调度做事件模拟：H2D、D2H 各一条流（链路不是全双工时两者共用一条通道，见 §4.9）；流式层 `s_j` 的 `update` 发起下一流式层 `s_{j+1}` 的预取；预取进入的槽须等该槽上一个使用者（`s_{j−1}`）的计算结束；层的计算须等它的数据就绪。模拟给出每次前向的时间、每次 `update` 的等待，从而得到 TTFT、TPOT 与等待总和。这比只算字节多考虑了重叠：同样的字节，常驻层分布与 chunk 大小不同，被计算掩盖的比例也不同。模型只用于排序候选，预测误差在评估中单独报告。

### 3.4 自适应规划（`planner.py`）

输入：`M`、`W`、模型配置（`L`、KV 头数、头维、dtype）、`T`、`D`、拟合的 `A`、`t`、链路参数，以及 generate 的前向序列（Transformers 4.5x 把最后一个 prompt token 单独前向一次，`schedule(last_token_apart=True)`）。对候选 `C ∈ {512, 1024, …, 2^k < T}`（512 是标定过的最小 chunk，不外推）与整段 prefill：

1. 由 §1 的约束求 `r_max(C)`。`C` 一旦确定，多一个常驻层只会少搬数据、不增加任何计算，所以该 `C` 下最好的常驻层数就是 `r_max(C)`（`simulate` 的性质测试覆盖：常驻层增多，模拟时间不增加），常驻层均匀分布（`residency.spread`）。
2. 用 §3.3 的模拟得到该候选的 TTFT、TPOT、E2E 与等待。
3. 目标二选一：最小化 `E2E`；或在 TPOT 上限下最小化 TTFT（研究计划 §3）。平手取较大的 `C`。

于是联合优化化为“每个 `C` 用剩余显存放满常驻层，再在 `C` 上比较模拟时间”，候选数为 `|C|`，单次规划在 CPU 上为毫秒到秒级。取舍来自两边：`C` 越大，重读越少、前向越少，但 workspace 越大、常驻层越少，decode 每步要搬的层越多。已有的 `residency.choose` 是只看字节的版本（B3-J），作为对照保留（`planner.bytes_choice` 用同一显存模型给它预算）。

标定（`planner.calibrate`，命令 `b3_bench.py fit`）：`A` 由全常驻运行的峰值减权重、缓冲与拼接副本拟合，余量取标定点上最大的低估量与 256 MiB 的较大者；`t` 由其层事件按相对误差最小二乘拟合，每次前向在层外的时间由 TTFT、decode 时间减去层时间得到；每次块拷贝的通道开销与主机提交开销在两组候选值的组合中取使 B2 标定运行 TTFT 与 TPOT 的模拟相对误差平方和最小者（只按 E2E 选会让 decode 的逐块开销被 prefill 掩盖，§4.10），残差写入 `sources.streaming_errors`。`b3_bench.py plan` 输出每个候选的预测并生成评估点（§4.4 的网格与各方法），`b3_bench.py check` 对比任意 B2/B3 结果的预测与实测。

## 4. 实验设计（预先固定）

### 4.1 设备与软件

- 开发与第一轮测量：用户电脑上的 RTX 5060 Ti 16 GB（Windows，现有环境 torch 2.8 + Transformers 4.57.1，只读运行，不安装任何东西），由存储线程执行。记录 GPU 型号、显存、PCIe 实际链路、主机内存、版本与 commit。
- 正式对照：租到 24 GB 卡后在环境 B（torch 2.9.1、Transformers 5.24.1）上重跑全部对照。两台设备的数据分开报告，不混合计算倍率。

### 4.2 模型

- `qwen3-0.6b`（开发、正确性冒烟）与 `qwen3-4b-2507`（主实验）：按官方 config 的结构（层数、隐藏维、头数、KV 头数、头维、词表）构建，bf16 随机权重，sdpa attention。速度、显存与容量只取决于张量形状，与权重数值无关，因此不下载权重。
- 正确性另由三方面保证：CPU 上 B0 与原生 HF 逐位一致、B1–B3 与 B0 逐位一致（环境 B 的集成测试）；CUDA 测试；以及每个测量点都记录生成 token 的哈希，同一随机模型、同一 `C` 下所有方法必须与原生生成相同的 token，字节须等于 §3.1 的预测。真实 checkpoint 的数值验收按 DEVELOPMENT.md §5.3 另做，不由本实验代替。

### 4.3 工作点

- 单条请求，greedy，固定输出 `D = 32`，`T + D ≤ 262144`（4B 的原生上下文）；0.6B 只用于冒烟。
- 输入长度：8K、16K、32K（原生可运行，比较速度）；64K、96K、128K、192K、256K − D（容量区，按主机内存实际可达截断：4B 每 token 144 KiB，128K 的主副本约 18 GiB；但页池目前用一次 `torch.empty(pin_memory=True)` 分配，PyTorch 的锁页分配器把它取整到 2 的幂，实际锁页约 32 GiB，存储层改为精确锁页之前按此上限安排）。
- GPU 预算 `M`：4B 取 10 GiB（权重约 7.5 GiB；原定 12 与 14 GiB，因桌面占用改动，见 §4.9），桌面程序关闭且 `nvidia-smi` 确认时再加 12 GiB 一档；所有方法同一上限（`torch.cuda.set_per_process_memory_fraction`）。
- 块大小固定 1024 token（Qwen3 bf16 下每块 4 MiB）；`granularity` 阶段在 16K、32K 上对比 16 到 4096 token 的块（§4.9）。

### 4.4 方法与消融

| 代号 | 配置 | 作用 |
|---|---|---|
| N | 原生 `DynamicCache`，`C` 取候选中最优 | 扩展倍数分母、速度基线 |
| O | HF offloaded，同 `C` 网格 | 强基线 |
| B0 / B1 / B2 | 同步整层回写 / 增量回写 / 双槽异步，`R = ∅` | 机制消融链 |
| B3-R | 固定 `C`（2048），`r` 取放得下的最大值，均匀分布 | 只调常驻层 |
| B3-C | `R = ∅`，`C` 取候选中最优 | 只调 chunk |
| B3-J | `residency.choose`（只看字节） | 联合但无时间模型 |
| B3-A | §3.4 自适应规划 | 本文方法 |
| Oracle | 在网格 `C ×{0, L/4, L/2, 3L/4, r_max}` 上实测最好的组合 | 规划质量上界 |
| 放置消融 | 同 `r`、同 `C`：均匀分布 / 前 `r` 层 / 后 `r` 层 | 检验“分布影响重叠” |

### 4.5 指标与口径

| 指标 | 定义 |
|---|---|
| 有效上下文扩展倍数 | 同模型、dtype、`M`、`D` 下，方法最大已验证输入长度 / 原生最大已验证输入长度（原生取各 `C` 中最好的）；两者都须完成 prefill 与 decode。阶梯搜索：粗步长到首次失败，再在区间内细化，最后复测最大成功点（EXECUTION_PLAN §5.2），报告步长与全部探测点。 |
| TTFT / TPOT / E2E | 从调用 `generate` 到第一个 token 的 logits 在设备上算完（同步后计时）；TPOT 为其后 `D − 1` 步的平均；E2E 到最后一个 token。缓存的建立时间单独记为 `setup_seconds`，生成结束后剩余回写记为 `flush_seconds`，均不计入 E2E。 |
| 吞吐与提升 | 生成吞吐 `D / E2E`，另报 prefill `T / TTFT` 与 decode `(D − 1) / decode` 时间。提升幅度只在双方都能运行的点计算 `(方案 / 基线 − 1) × 100%`；基线 OOM 的点只报方案的绝对值。 |
| GPU 等待迁移时间 | 本方法：`TieredCache.stats()` 的 `wait_seconds`（每次 `update` 的 ready − demand 之和，按首 token 分为 prefill 与 decode），除以 `demands` 即平均访问延迟；`device_wait_seconds` 为 done − demand。计算流真正空等的时间为 `stall_seconds`（`profile` 时在 `update` 内两段只能等主机的区间前后各记一个 CUDA event：进入到本层数据就绪、拼接完成到返回；两 event 的间隔即计算流因缓存而空闲的时间）。跨方法统一口径：同一点上 `E2E(方法) − E2E(N)`，即迁移造成的额外时间（N 放不下的点记 N/A）。 |
| 逐块拷贝开销 | 每个 decode 步的拷贝次数（H2D/D2H）、平均拷贝大小、CUDA event 数、缓存内主机时间（`host_seconds`）及其中阻塞等设备的部分（`blocked_seconds`）与其余的提交和元数据时间（`submit_seconds`），由 `bench.transfer_cost` 记为 `decode_step`，`b3_bench.py cost` 汇总。 |
| 字节 | 实测 H2D/D2H 与 §3.1 预测，须相等；HF offloaded 不计量，报 N/A。 |
| 显存 | 峰值 allocated / reserved，与 §3.2 预测比较。 |
| 规划质量 | `regret = E2E(B3-A) / E2E(Oracle) − 1`；TTFT、TPOT、峰值的预测误差。 |

### 4.6 运行步骤

`configs/b3_bench.toml` 的阶段：`smoke`（0.6B，全部方法 token 一致、字节等于预测）→ `link`（带宽，含双向同时）→ `calibration`（只供拟合，39 个点，§4.9、§4.10）→ `baseline`（48 个点，各 3 次重复，带 `profile`）→ `granularity`（10 个点，§4.9）→ `capacity`（阶梯搜索）→ `fit` 拟合 → `plan --emit` 生成评估点（自适应、只看字节、网格、原生与 HF offloaded 各 `C`）→ 用 `sweep` 测评估点 → `check` 报预测误差。每个点一个新进程（OOM 不影响下一点），先在小输入上预热；每个点开始时记录 `torch.cuda.mem_get_info()` 的空闲与总量（Windows WDDM 下桌面也占显存，用来区分撞到预算与 `cudaMalloc` 本身失败）；速度点报中位数与最小/最大值；容量点单次，临界成功点复测一次。结果写 `results/local/`，选定的原始结果与清单再入库。

数据划分：标定点（`T ≤ 12K`）只用于拟合 `A`、`t` 与链路参数；评估点（`T ≥ 32K`）不参与任何参数选择。规划的候选集合与目标在评估前固定。

### 4.7 判定门槛（内部，不是官方分值）

1. 正确性（必须）：所有可比点 token 哈希与原生相同，字节等于预测，规划选出的配置不出现 OOM。
2. 规划质量：评估点中至少 80% 的 `regret ≤ 10%`，且没有点 `regret > 25%`。
3. 创新成立：在预先指定的两个长输入点（4B，`M = 10 GiB`（§4.9，原为 12 GiB），`T = 64K` 与 `128K`）上，B3-A 的 E2E 比 B3-R 与 B3-C 中较好者至少低 10%，且不差于 O。
4. 扩展倍数与吞吐提升只报实测值，不设目标；达不到第 2、3 条就如实报告为部分或负结果，并给出原因（例如链路已饱和、workspace 主导）。

### 4.8 GPU 时间预算（估计，不是承诺）

冒烟约 15 分钟，带宽 2 分钟，标定约 45 分钟，速度基线约 1 小时，容量约 1–2 小时，规划评估约 1–2 小时；合计约 4–6 小时，另留 30%–50% 余量（EXECUTION_PLAN §5.1）。长输入点的 prefill 本身可达分钟级，按实际 wall time 调整。

### 4.9 第一轮测量前的修订（2026-12-01，在任何评估结果之前）

以下改动来自 5060 Ti 上的设备检查、smoke 与外部审阅，都在 baseline 与评估之前做出，不依据任何速度结果。

1. 显存预算。桌面程序（动态壁纸、浏览器、聊天软件等）常驻约 4.5 GiB，`nvidia-smi` 显示 16 GiB 中已用约 4.8 GiB，实际可用约 11 GiB。WDDM 下超出后驱动可能悄悄改用共享系统内存而不报 OOM，计时失真却没有错误。因此 baseline、capacity 与评估的 `M` 改为 10 GiB，不要求用户关闭程序，日常负载下也能复现；§4.7 第 3 条随之改为 `M = 10 GiB`。`T = 128K` 的点要等存储层改为精确锁页后再跑（目前锁页取整到 2 的幂，主副本约 18 GiB 实际锁页 32 GiB，超过主机的 31.7 GiB）；在此之前第 3 条只能在 64K 上判定，如实报告。
2. 显存溢出的判定。WDDM 下 `torch.cuda.mem_get_info()` 仍报约 15.9 GB 空闲，不可靠。设备上按进程采样 `SharedUsage`（每 30 秒一次 WMI 查询，另每 5 秒一次 `nvidia-smi`），写入结果行的 `shared_usage_bytes_peak`。WDDM 把本进程的锁页主机内存也计入 `SharedUsage`（分层缓存的 CPU 主副本、HF offloading 的副本），所以先扣除它：bench 记录 `host_locked_bytes`（注册的页池加 PyTorch 锁页分配器的峰值；旧结果按页池大小取整到 2 的幂估计），扣除后仍超过 256 MiB 的点视为溢出，从拟合、`check` 与评估中剔除（`planner.spilled`），单独列出。
3. 链路不是全双工。实测为 PCIe 4.0 x8，16–64 MiB 锁页拷贝 H2D 与 D2H 各约 14.3 GB/s，两个方向同时进行时总和也只有约 14.3 GB/s。B2/B3 的预取与回写因此共用一条通道。规划器的链路模型加 `Link.duplex`：不是全双工时 H2D 与 D2H 按提交顺序串行占用同一通道；`b3_bench.py fit` 由 link 文件中双向同时的测量自动判定（同时进行的总带宽不到单向的 1.5 倍即为半双工）。
4. 逐块拷贝开销（外部审阅）。迁移按逻辑块逐个提交，每次异步拷贝再记一个 CUDA event；按 `TieredCache` 默认的 16 token/块，128K、36 层一个 decode 步约 29.5 万次 H2D。本实验用 1024 token/块（每块 4 MiB，同样条件下约 4600 次），但每块还有 Python 侧的元数据处理，需要实测。baseline 与 `granularity` 阶段记录 §4.5 的逐块拷贝开销与 `stall_seconds`；`profile` 每层每次前向多记 4 个 event，这部分开销计入分层方法的时间，不另扣除。
5. `granularity` 阶段与预先定下的处理规则。B2，`T ∈ {16K, 32K}`，`C = 2048`，块大小 16、64、256、1024、4096 token（每次拷贝 64 KiB 到 16 MiB）。若 1024 token/块时 decode 步的 `submit_seconds + stall_seconds` 超过 TPOT 的 10%，或 TPOT 比“字节 / 带宽”的下界高出 20% 以上，就在评估前实现“分配粒度与迁移粒度分开”：逻辑块不变，物理搬运把同一层内连续的块合并成一次区段拷贝；否则保持逐块拷贝，只报告这条曲线。
6. 原始数据的回传。设备不能推送，结果以文本回传：浮点保留 6 位有效数字；层事件按前向汇总为 `layer_forwards`（每次前向的层数、总和、最小、最大与第 0 层），`planner.calibrate` 直接读取，不需要逐层原始 span。
7. 所有阶段的上限与注意力内核。第一次 calibration 没有设预算：B3 全常驻、`T = C = 8192` 的点（4.57 的调度下第一次前向是 8191 个 token）峰值 27.8 GiB，没有 OOM，而是溢出到共享内存，TTFT 250 秒；`T = 16K` 的点也溢出了。设备上的探针查明了根因：memory-efficient 内核对 4095/4096/8191/8192 等长度、bool 掩码与 `is_causal` 都能运行（额外显存不超过 256 MiB）；问题在 Transformers 4.57.1 的 `use_gqa_in_sdpa`，它在注意力掩码为 `None` 时（第一个 chunk、整段 prefill、decode）让 SDPA 用 `enable_gqa=True`，而只有 flash 内核支持它，Windows 版 torch 没有 flash，于是落到 math 内核，把 `头数 × chunk × 位置` 的分数矩阵整块物化。因此：所有阶段（含 smoke 与 calibration）都在 10 GiB 上限下运行，超出就报 OOM 而不是溢出；SDPA 固定为 memory-efficient 内核（`Point.sdpa_backend`），它处理不了的形状会直接报错，而不是悄悄换内核；固定内核时 bench 让 `use_gqa_in_sdpa` 返回假，KV 头先用 `repeat_kv` 展开（与有掩码的调用相同，临时多出展开后的 K/V，由 workspace 模型计入），所有方法一致；calibration 改为 `T ∈ {4K, 8K, 12K}`、`C ≤ T/2`（12K 时到 8192），共 36 个点，因为全常驻时 16K 的 KV 2.25 GiB 加 7.5 GiB 权重超过 10 GiB。这一轮之前的 calibration 结果作废，不用于拟合。
8. 计算时间模型加 `b3·S` 项（§3.3），拟合残差（`compute_errors`、`workspace_errors`）写进 `fit` 输出的 `sources`；workspace 的拟合点取实际前向序列中查询 × 位置最大的那次前向（4.57 的调度下最后一个 prefill 块通常不满），候选 chunk 从 512 起。
9. 测试中的时间不作性能证据。`tests/gpu` 的重叠测试在每层更新后拼接参考张量并用 `torch.equal` 比较，这会插入同步、打乱执行，因此其中的“预取提前完成数”与平均等待只用于正确性检查；性能结论只取 `b3_bench.py`，它的计时区内没有任何校验。

### 4.10 r3 之后、评估之前的修订（2026-12-02）

r3（8d3eb64）的 calibration、baseline 与 granularity 已跑完，下面的改动是在看到这些速度结果之后做的，所以单列，不归入 §4.9。评估点尚未生成，也没有任何评估结果。

1. 合并搬运与预设规则。§4.9 第 5 条的规则被触发：B2、16K、1024 token/块时 decode 步 stall 64 ms，占 TPOT（219 ms）的 29%，TPOT 比“字节 / 带宽”下界（约 175 ms）高 25%。但同一阶段的数据给出了合并的上限：4096 token/块的拷贝次数是 1024 的四分之一，相当于把同层连续四块合并成一次拷贝，TPOT 只降到 208 ms（快 5%），仍比下界高 19%。所以剩下的差距主要不在拷贝次数，合并搬运最多再换回约 5%。我们没有实现区段合并，这偏离了预设规则，在此如实记录。作为替代，降低了每块的主机元数据开销：分配器热路径不再给整块拍快照（读活记录），Transfer 状态更新不再用 `dataclasses.replace`，后端可寻址性在构造时缓存，层级与属主枚举按 C 实现的方式取哈希，模式 B 的查询改用按层级的轻量接口。CPU 上的微基准（B2，16 token/块，4 层，4096 token）里，每块的元数据时间从约 160–185 µs 降到约 105 µs（减少 35–40%），语义不变，全部测试通过。评估仍用 1024 token/块；r3 的 granularity 曲线按原样报告（旧代码），新代码的逐块开销由 r4 的标定重新测得。
2. 主机提交开销进入时间模型（§3.3）。`Link.submit_seconds` 是主机提交一次块拷贝的时间：流式层的写回与下一层预取在该层计算发起前提交，常驻层发起的预取也一样，这段时间推迟计算时钟，拷贝也不会早于提交完成。拟合改为在通道开销与主机开销两组候选值的组合中，按 B2 标定运行的 TTFT 与 TPOT 一起选。用 r3 数据重拟合：通道每块 100 µs、主机 0（1024 token/块时主机提交被拷贝时间掩盖），标定集上 B2 的 TTFT 平均误差 8.1%、TPOT 4.8%；baseline 中 B2 的 TPOT 误差从原来的低估 20–28% 变为 +10% 左右。模型对块大小没有外推能力：granularity 的 16、64 token/块低估约 30%，4096 token/块高估约 22%，所以拟合只适用于它所在的块大小。
3. `check` 的显存峰值与 `peak_reserved_bytes` 比较，因为预测的 `gpu_bytes` 含分配器余量；原来与 `peak_allocated_bytes` 比，系统性地显示 +13–15%。
4. 设备的紧凑回传格式：layout 里前向序列是游程编码 `forwards_rle`（[[长度, 次数], ...]），重复运行不带 layout。`planner.expand_rows` 展开它们（`b3_bench.py` 读结果时调用），拟合与校验直接读设备回传的文件。
5. 标定加 `T = 8192`、`C = 8192`（全常驻 B3、原生、B2 各一点，共 39 点）：r3 的标定 chunk 最大只到 4096，8K 单块 prefill 的 TTFT 被高估 56%。16K 与 32K 的 TTFT 仍系统性高估 8–12%，因为全常驻的标定在 10 GiB 内只到 12K，`S` 更长时是外推；这一偏差在评估中照实报告，不再修正。
6. 主机代码变了，r3 的标定不能用于评估。下一轮（r4）先用新代码重跑 calibration，再 `fit`、`plan --emit` 生成评估点并测量。
7. r4 标定（main 6fa867c，2026-12-02）：39 点中 32 点 ok，7 点 OOM（与 r3 相同），无溢出，token 全部一致，字节与预测一致。与 r3 相同的点上，B2 的时间大多降 2–9%，B3 全常驻降 4–12%，这是第 1 条降低主机开销的效果。拟合结果：通道开销每块 50 µs，主机提交开销每块 100 µs。
8. 注意力的计算量（拟合 r4 时修正，评估之前）。没有历史的前向（第一个 prefill 块）在 Transformers 里不带掩码、按 causal SDPA 运行，内核跳过被遮住的一半，计算的查询 × 位置对数是 `C²/2`；之后的块带显式掩码，计算全部 `C·S` 对。原模型一律用 `C·S`，8K 单块 prefill 的 TTFT 被高估 41%。改为 `planner.attention_pairs` 后，在 r4 标定和 r3 baseline（75 次运行）上，TTFT 平均误差 2.0%、最差 +12.1%，TPOT 平均 3.5%、最差 +18.6%，E2E 平均 2.4%、最差 +9.9%。r3 baseline 用的是旧主机代码，TPOT 误差里有一部分来自代码差异。
9. 显存余量（评估之前）。原来的 `slack` 取标定点上最大的 reserved − allocated，r4 为 953 MiB（来自 `T = 8192`、`C = 512`），预测显存平均偏高 8%：60 个实测点里有 14 个实际跑通却被判为放不下，32K 时自适应几乎不能留常驻层，而 r3 实测 32K、`C = 2048`、6 个常驻层能跑。设了上限之后，缓存分配器在报 OOM 之前会先释放缓存的空闲块再重试，所以 reserved − allocated 不是必须预留的显存，真正要约束的是 allocated 峰值；释放不掉的碎片由 workspace 的 256 MiB 余量覆盖。因此 `slack` 改为 0，观测到的最大差值记在 `sources.cached_bytes_max`。在同样 60 个点上，没有一个实际 OOM 的点被判为放得下；判错的只有 1 个，是跑通的点被判为放不下（12K 全常驻、`C = 2048`，预测 10.03 GiB）。峰值预测（与 `peak_allocated_bytes` 比）平均偏高 2.9%，最差偏高 3.5%，没有低估。`check` 的峰值也因此改回与 allocated 比较（第 3 条随之作废）。
10. 评估点（`configs/b3_evaluation_r4.toml`，由 `results/r4/b3_fit.json` 生成，94 点，每点 2 次重复，`M = 10 GiB`，`T ∈ {8K, 16K, 32K}`，`D = 32`）。B3 的网格按 §4.4：每个放得下的 `C`，常驻层数取 `{0, 9, 18, 27}` 中放得下的，再加上最多能放的 `r_max(C)`。另有字节规则的选择（不在网格上时单列）、自适应选择的放置消融（前 `r` 层、后 `r` 层），以及原生与 HF offloaded 在每个 `C` 下的点。自适应的选择：8K 为整段 prefill、36 层全部常驻；16K 为 `C = 2048`、23 层；32K 为 `C = 2048`、7 层。发出的点继承 `configs/b3_bench.toml` 的 `[defaults]`（efficient 内核等），与标定条件相同。

