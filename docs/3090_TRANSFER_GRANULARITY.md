# RTX 3090 上的逻辑块粒度与物理 H2D 合并

## 历史门槛

[B3 设计 §4.9–4.11](B3_JOINT_OPTIMIZATION.md) 预先规定 B2、C=2048 时，若 1024 token 逻辑块的每步提交加 stall 超过 TPOT 的 10%，或 TPOT 高于有效字节 / 带宽估计 20%，就评估连续物理区间的合并。5060 Ti 的 r3 在 16K 触发门槛。1024→4096 逻辑块使 TPOT 从 218.750 降至 208.411 ms；32K 从 423.975 降至 406.710 ms。团队在 §4.10 记录了偏离原定实施计划的决定，改做主机元数据热路径优化，正式评估继续使用 1024 token。§4.11 只改了注意力掩码的显存余量。那次实验改变了逻辑块大小，未实现或实测物理合并。独立的 P1 恢复调度 NO-GO 来自另一组负载和指标。[5060 Ti 原始粒度曲线](../results/2026-12-02-b3-5060ti/r3/b3_granularity.jsonl) · [历史决策与逐点复核](../../runtime/3090-granularity/historical-decision.json)

## 3090 逻辑块对照

使用真实 Qwen3-4B-Instruct-2507，权重与 tokenizer 固定为 `cdbee75f17c01a7cc42f958dc650907174af0554`。B2、BF16、efficient SDPA、20 GiB 分配器预算、prefill chunk 2048、32 个输出、预热后 3 次，两个块长点都开启 profiling。每个输入长度独立比较，32 个输出含 31 个 decode 时间间隔。

| 输入 | 1024 token/块 TPOT 中位 | 4096 token/块 TPOT 中位 | 延迟下降 | 所有物理拷贝/步（1024→4096） |
|---|---:|---:|---:|---:|
| 16K | 194.812 ms | 146.933 ms | 24.58% | 646.87 → 214.87 |
| 32K | 344.085 ms | 264.732 ms | 23.06% | 1222.87 → 358.87 |

两处的三次 TPOT 区间均分离，输入与生成哈希相同，H2D/D2H 每步有效字节相同。4096 的 allocated 峰值比 1024 分别多 24 MiB。16K 的 1024 点，提交 155.55 ms、GPU stall 104.22 ms，二者可重叠。按历史规则相加除以 TPOT 约 133%，只用于触发门槛。完成有效字节的乐观传输时间约 93.60 ms（以匹配的 4 MiB H2D/D2H 五轮 pinned 带宽中位计算）。频率、模型与平台均为本机条件，不能用早期 5060 Ti 的 5% 粗粒度差异作为本机收益上界。[配对原始数据与计算](../../runtime/3090-granularity/logical-and-physical.json) · [匹配拷贝大小的链路测量](../../runtime/3090-granularity/full-block-bandwidth.json)

## 保留逻辑块的可选 H2D 合并

使用 `scripts/b3_bench.py point --coalesce-h2d` 或配置 `Point.coalesce_h2d=True`。适用于 B2、B3；默认关闭。该开关每次最多合并 4 个完整逻辑块。遇到新地址区间、跨槽或第 5 个连续块时提交上一段，在 scope 结束、读取、轮询或等待前提交剩余段。实际合并条件为当前 slot 范围、完整逻辑块、同一个可写连续 host buffer、源区间连续且 GPU 目标区间也连续。不同 host backing、两端任一间隙、尾块和偏移写进入独立拷贝。H2D 批次仍等待覆盖区间的 compute release fence，D2H 路径保持原提交语义。每个逻辑块保留自己的版本、操作号、迁移 ID、成功/取消/失败结果与回收规则。

当 CUDA event 记录、查询或同步失败时，后端先尝试排空相关 stream。能确认排空时逐个报告失败。排空也失败时，后端进入不可继续使用的状态，保留 host exporter、GPU buffer 和 in-flight reservation，拒绝继续分配、等待、发布或释放；出现这种不可恢复的 CUDA 状态应终止进程，以设备上下文退出回收资源。普通提交也区分不确定 DMA 和提交被拒，避免提前归还源页。真实 3090 上的合并字节测试以一次 H2D 填充 3 个不同的 64 KiB 区段，检查全部有效字节、3 个逻辑完成及独立释放。CPU 异步模拟覆盖源/目标间隙、尾块、相邻单块取消、共享失败及双故障隔离。[数值与生命周期测试](../tests/integration/hf/test_h2d_spans.py) · [真实 GPU 测试日志](../../runtime/3090-granularity/span-actual-gpu.log) · [故障回归日志](../../runtime/3090-granularity/span-quarantine-regression.log)

### 固定 1024 逻辑块时的 16K 配对

三组均使用上面的真实 4B、B2、C2048、20 GiB、32 输出配置，独立预热后各测三次。关闭组在新实现上重测。三组输入和生成哈希完全相同，每步有效 H2D、D2H 字节及峰值 allocated 显存（8.1545 GiB）也相同。

| H2D 调度 | TPOT 中位 [最小, 最大] ms | 相对关闭组 | 物理 H2D/步 | 提交 / GPU stall ms | 首 token 秒 |
|---|---:|---:|---:|---:|---:|
| 关闭 | 191.891 [191.837, 191.932] | 基准 | 610.87 | 153.17 / 101.85 | 4.924 |
| 初版，整层收齐后发 | 212.793 [212.507, 213.098] | 慢 10.89% | 322.87 | 136.22 / 121.73 | 4.918 |
| 最终，分段提前提交、最多 4 块 | 183.741 [183.062, 184.072] | 快 4.25% | 322.87 | 139.29 / 92.82 | 4.912 |

两种合并都将每步 610.87 次逻辑 H2D 减为 322.87 次实际拷贝（少 47.15%），D2H 仍为 36 次/步。整层等待使主机每步阻塞从约 0.001 ms 升至 36.90 ms，分段发射降至 5.01 ms。同样的物理提交次数出现相反的延迟变化，发射时机影响了传输与计算的重叠。最终版 E2E 中位耗时 10.608 秒，对应关闭组 10.873 秒。这个结果支持在该 16K 工作点启用。其他模型、输入长度与 B3 仍需各自测量，4096 逻辑粗化的收益单独报告。[汇总与三次采样](../../runtime/3090-granularity/logical-and-physical.json) · [关闭组](../../runtime/3090-granularity/paired-control-B2-T16384-C2048-bt1024.json) · [整层末提交原始结果](../../runtime/3090-granularity/variants/layer-end-measured.json) · [整层末提交实现存档](../../runtime/3090-granularity/variants/layer_slots_layer_end.py) · [有界提前提交组](../../runtime/3090-granularity/streaming-span-B2-T16384-C2048-bt1024.json)

下列是现场运行入口。脚本在每个 GPU 取样点获取共享文件锁。有界调度脚本发现完整原始记录时会复用；新的独立重测可使用正常 bench point 和同一份协议参数另存输出。

```bash
g=/root/rivermind-data/CacheHorizon/runtime/3090-granularity
/opt/conda/bin/python "$g/run.py"
/opt/conda/bin/python "$g/confirm32.py"
/opt/conda/bin/python "$g/run_streaming_span.py"
/opt/conda/bin/python "$g/summarize_all.py"
```
