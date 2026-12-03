# CacheHorizon 下一轮实验的文献与证据

2026-12-03。对象为一张 RTX 3090、真实 Qwen3-4B-Instruct-2507、BF16 和单请求固定生成 32 个 token。首选改进是降低模式 B 在预填充时的显存峰值，使大分块有机会落入 10 GiB 预算。模式 A 有独立的研究问题，集中在前缀如何进入 SSD、何时从 SSD 恢复，以及这些决定能否改善真实排队请求的首 token 延迟。

## 检索口径

会议按中国计算机学会第七版目录核对。ASPLOS、FAST、OSDI、NeurIPS 属于 A 类，SoCC 属于 B 类。机器学习系统专业会议 MLSys 和工业团队的工程资料另外注明出处。中国科学院文献情报中心自 2026 年起停止更新期刊分区表，期刊沿用其 2025 升级版的计算机科学大类。我核对了高校公开留存原表的刊名、ISSN 和大类列。IEEE TPDS 和 IEEE TC 均为二区，IEEE TPAMI 为一区。[CCF 第七版目录原文](https://cce.ncepu.edu.cn/docs/2026-08/75b5af5644e64b519884bf7383f1bde9.pdf) · [中科院文献情报中心声明](https://las.cas.cn/news/tzgg/202603/t20260327_8178738.html) · [华北电力大学留存的 2025 年分区表及附件](https://cce.ncepu.edu.cn/xzzx/yjsjx1/7632005045644e61a0d12c7bbeff6204.htm)

## 1. 模式 B 应先改 KV 内存布局

64K、10 GiB、C1024、零常驻层的原始三次中位数为 TTFT 54.562 秒、TPOT 0.657 秒、E2E 74.936 秒。预填充占 E2E 约 73%。要比这一候选降低 10% 的 E2E，至少要省 7.494 秒；如果只优化 31 个后续 token，平均每步须省 0.242 秒，约为当前 TPOT 的 37%。最好的单旋钮对照若更快，门槛还要相应提高。[原创新门槛结果](../3090-planner/innovation/outcome.json) · [留出点和局部网格评测](../../repo/docs/3090_PLANNER.md)

**新增实机对照。** 使用冻结源树，只将 C 从 1024 改为 2048，其他参数及输入 token 相同。10 GiB 分配器上限下，原实现触发经校验的 CUDA OOM，失败时申请 480 MiB。原始异常报告的 PyTorch 已分配显存为 8.93 GiB，已保留但未分配约 867 MiB。这条异常本身不能定位具体算子，也无法确定碎片占比。C2048 没有可用于比较的完成耗时。[本次协议](control-protocol.json) · [原始 GPU 结果](64k-10gib-original-r0-c2048.json)

当前 HF 路径先将多块 token 行拼成一个张量，再把 K 和 V 克隆为供 attention 独立持有的连续张量。按项目自己的峰值模型，64K 的两份临时数据共 512.24 MiB，128K 共 1024.24 MiB。下表只变更规划器显存公式中的拼接副本项，保持原设备拟合、256 MiB workspace 安全余量、权重、双槽大小和候选集合不变。C 是每次预填充的 token 数，表中是每个 C 预测可保留的最多完整层数。改进方案各行均为**显存反算**。[数据与公式输出](evidence.json) · [冻结的设备拟合](../3090-planner/fit.json)

| 假设 | 64K、10 GiB 的候选 | 128K、10 GiB |
|---|---|---|
| 当前两份临时数据 | C512 可留 1 层，C1024 留 0 层 | 无候选 |
| 直接生成独立 K/V，峰值只留一份 | C512 留 2 层，C1024 留 1 层，C2048 留 0 层 | 无候选 |
| attention 可直接消费 KV，拼接临时项为零 | C512 留 3 层，C1024 留 2 层，C2048 留 1 层，C4096 留 0 层 | 无候选。C512、零常驻层仍缺约 533 MiB |

**64K 的第一步。** 先记录 OOM 前峰值对应的算子、活跃张量和分配器块，再以一个直接把逻辑块填入独立 K/V 输出的 gather 为对照。保留原有槽位的消费完成事件、取消和代次保护。若 C2048 能运行，零常驻、完整逐层搬运的调度公式给出预填充历史 KV 有效 H2D 从 283.5 减至 139.5 GiB。新的时间取决于额外的设备拷贝、kernel 调用和重叠，需直接测 E2E。微软的 vAttention 论证了虚拟连续地址与物理分配可以解耦；FlashInfer 论证了 attention 可消费分页或可组合的 KV 布局。两者为布局选项提供依据。[vAttention，ASPLOS 2025](https://www.microsoft.com/en-us/research/publication/vattention-dynamic-memory-management-for-serving-llms-without-pagedattention/) · [FlashInfer，MLSys 2025](https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html) · [PyTorch 显存快照说明](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

**128K 的第二步。** 模型在最小候选 C512 时给出权重 7734.6 MiB、工作区含余量 2006.4 MiB，两只整层槽共 1032 MiB。删掉全部拼接项后，10 GiB 中约有 499 MiB 可给缓存槽和额外计算状态。应先测工作区，随后验证按 KV 序列块分段流入、用定长槽处理、再按 log-sum-exp 合并各段 attention 输出的路径。每段保留全部有效 KV、绝对位置、因果掩码和 GQA 映射。数学上的全注意力等价与 BF16 逐位一致分别验证。FlashAttention 的核心贡献在 GPU 内存层次，Flash-Decoding 给出了跨 KV 分段的归并；延伸到 3090 的 PCIe 搬运是本项目要测的假设。DirectKV 依赖 GH200/GB200 的 NVLink-C2C 硬件，它的吞吐数字适用对应设备。[FlashAttention，NeurIPS 2022](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html) · [Flash-Decoding，PyTorch 工程原文](https://pytorch.org/blog/flash-decoding/) · [DirectKV，OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/luo)

**验收。** 先在 0.6B 和 4B 短输入核对同后端 logits、最终逐层 KV、生成 token 和尾块，再做 64K、128K 的 10 GiB 对照。三次完整运行，固定 32 个输出，分别记录 TTFT、TPOT、E2E、有效和实际 H2D、allocated/reserved 及整卡采样。若使用 PyTorch 分配器外的 CUDA 工作区或虚拟内存映射，需把实际提交的物理显存计入同一可比预算。GPU 实现共享给固定分块、只调常驻层、只调分块和联合规划四种对照。布局带来的共同收益和规划器自身的增量分开计量。长点缺少原生输出时沿用 reference_missing 或 variants_agree 的原规则。

## 2. 模式 A 应先验证 SSD 准入和外部层的请求保护

匿名 HTTP 对照的自研三级缓存完成了 61 次写，共 768.25 MiB，SSD 读回为 0；共享负载下各方法均复用 1008/4197 个输入 token。另一次强制淘汰实验中，三级方案恢复了 80 个前缀 token，冷读有效载荷为 9,175,040 字节。真实 scheduler 的诊断还发现 35 条满足公开空闲条件却有异步保存保护的观测。三个结果对应不同负载和问题。[服务报告及原始记录入口](../../repo/docs/3090_MODE_A.md) · [vLLM 0.32.0 块所有权接口](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/core/block_pool/)

- **外部请求租约。** TENURE 在已排队的请求上登记对前缀块的需求，并设置到期和超额处理。可先在自研 CPU/SSD 目录维护“近期有请求需要该前缀”的软状态，优先保留到 CPU。先验证 0.32.0 connector 能观测的最早请求事件；若只看到 lookup，就从 lookup 开始计时。取消、TTL 和超额只影响策略资格，在途 DMA 的缓冲、引用及完成事件仍由原所有者管理。论文的 vLLM 集成使用 0.29，本项目的接口须单独验收。[TENURE，SoCC 2026，CCF B](https://noohi.org/publications/tenure)
- **按恢复收益写盘。** Bidaw 让请求调度感知数据所在层及加载耗时；TPDS 的 FlexKV 依据资源状态选择远端复用方式并协调各层传输。对单机可测两个简单对照：完整前缀每次都写与达到复用门槛再写；总是恢复与按实测代价选择恢复或重算。延迟写仅用于可从原文重算的已封闭前缀。以重用距离跨越 CPU 容量的请求验证收益，同时保留低复用负载和强制恢复 80 token 的对照。记录每 GiB 写入换来的有效读取、业务节省的预填充量及 P95/P99 TTFT。现有 HTTP 每格只有 30 个请求，P99 等于样本最大值，下一轮应扩大样本并保留逐轮结果。[Bidaw，FAST 2026，清华与中国电信等](https://www.usenix.org/conference/fast26/presentation/hu-shipeng) · [FlexKV，IEEE TPDS，计算机科学大类二区](https://doi.org/10.1109/TPDS.2026.3746050)

## 3. 模式 B 的数值验收应定位首个漂移算子

真实 4B 同分块时，B1/B2/B3 与同路径原生的 logits 和最终 KV 已通过逐位检查。仅比较原生整段与分块，BF16 efficient 的平均/最大绝对差为 0.03931/0.734375，切到 BF16 math 后约为 0.04147/1.40625；FP32 math 降至约 0.00000348/0.00007534。现有证据只支持差异与数值路径有关。下一步使用同一串教师强制 token，采样 QKV 投影、RoPE、attention 输出和 MLP，定位第一个显著偏差，再对有嫌疑的算子固定归约方式或提高累加精度。新布局先过原有同分块条件，跨分块继续保留原阈值并单列开销。NeurIPS 的 LayerCast 工作和 Thinking Machines Lab 的内核分析分别提供了精度与归约顺序两条判别路径。[服务器数值记录](../3090-numerics/4b/native-paths.json) · [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f80094a824ba5912d4a2de169c404a40-Abstract-Conference.html) · [Thinking Machines Lab 工程研究](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

## 适合另设质量指标的期刊路线

HyperInfer 将重要性用于前缀 KV 缓存和预取，作者给出了与 FAST 2025 的 IMPRESS 的延续关系。Task-KV 按任务和注意力头分配差异化 KV 预算，部分头仅保留近期 token 与 attention sinks。前者的预取顺序可作为完整 KV 路径的候选；主动丢弃 token 则会改变注意力输入。若开展该类试验，单列质量—延迟—显存曲线并保留完整 KV 强基线，和现有 3.20 倍容量的无损搬运结果分别报告。[HyperInfer，IEEE TC，计算机科学大类二区](https://doi.org/10.1109/TC.2026.3714652) · [作者代码与论文关系](https://github.com/ISCS-ZJU/HyperInfer) · [Task-KV，IEEE TPAMI，计算机科学大类一区](https://doi.org/10.1109/TPAMI.2026.3708708)

本目录保留调研、冻结输入和单个补充显存边界工作点。原服务器验证版使用其归档的源树与实测记录。[已有方案总清单](../../repo/docs/IMPLEMENTATION_STATUS.md)
