# CacheHorizon

2026 全国大学生计算机系统能力大赛 OS 功能挑战赛道 proj21「面向 AI 推理负载的异构存储管理系统优化」参赛项目：在不改变注意力语义的前提下，实现 GPU / CPU / SSD 三级 KV Cache 的访问监控、动态迁移、存储分配与长序列推理优化。

- 模式 A：vLLM v0.32.0，历史会话与前缀的三级复用。
- 模式 B：Transformers v5.24.1，单条活跃长序列的按层 CPU/GPU 流式执行。
- 两种模式共用只依赖 Python 标准库的 `proj21_core`。

## 当前状态

[服务器实现及验收清单](docs/IMPLEMENTATION_STATUS.md) 记录当前 RTX 3090 源码和实测覆盖。设备、软件版本和复跑命令见 [3090 复现说明](docs/3090_REPRODUCTION.md)。

完整服务器实验数据、失败点、冻结源码、测试日志、演示、方法表与分发 ZIP 保存在 [RTX 3090 实验归档](results/2026-12-03-3090/README.md)。运行 `python scripts/verify_3090_archive.py` 可逐文件检查全部 813 个归档文件。公开模型的固定版本下载与校验入口为 `scripts/prepare_3090_models.py`。

### 早期开发记录

首次 CPU 接口验证时，HF 自定义 Cache 的 tiny 模型 CPU 探针 4/4 通过；vLLM 正式工厂与块池元数据探针通过；traceA 前 1000 条逻辑回放及 5 项语义测试通过。`proj21_storage` 的物理存储层已实现并有单元与随机压力测试：SSD extent 分配器、CPU 大小类别页池、有界 staging 池、SSD 文件后端（含故障注入），以及接到公共核心 `TierBackend` 协议上的 CPU 与 SSD 后端。`proj21_core.allocator` 的统一逻辑分配接口与迁移事务已实现，并在内存后端和真实 CPU/SSD 后端上通过单元测试与带数据逐字节校验的随机压力测试。模式 B 的 `proj21_hf` 已实现 B0（同步按层加载、整层回写）、B1（增量回写）、B2（两个 GPU 层槽、预取下一层、异步回写，记录每次传输的 demand/submit/done/ready）与 B3（常驻层加 prefill chunk 大小按显存预算联合选择，字节预测与实测一致），在环境 B 版本（Transformers 5.24.1、torch 2.9.1）下用 tiny Llama/Qwen3 在 CPU fp32 上与原生 HF 逐位一致（B2/B3 在异步层槽的 CPU 模拟上验证，B3 换 chunk 时按第二档容差验收）；B0–B3 的 CUDA 路径已在用户的 RTX 5060 Ti（torch 2.8、Transformers 4.57.1）上验证：`tests/gpu/test_hf_tiered_cuda.py` 全部通过，B3 拼接副本的显存峰值与规划器预测逐字节一致（PR #12）；真实模型结构的 `generate` 在同一设备上用 Qwen3-0.6B 结构、4096 token 跑通全部方法，生成 token 与原生一致、传输字节与预测一致（`b3_bench.py` smoke，2026-12-01），对应的测试为 `tests/gpu/test_hf_generate_cuda.py`（含 16K 上下文与逐块拷贝开销计量）。环境 B（Transformers 5.24.1、torch 2.9.1）下的 GPU 验收要等租到服务器后再做。P1 之后研究重心转到“常驻层 × prefill chunk”的自适应联合优化：`proj21_hf.planner` 用显存与时间模型和调度的事件模拟为每个 chunk 放满常驻层再比较时间，模型参数从实测标定；方法与预先固定的实验设计见 `docs/B3_JOINT_OPTIMIZATION.md`（§4.9 记录了第一轮测量前因设备条件做的修订：10 GiB 显存预算、半双工链路、共享内存溢出剔除、逐块拷贝开销计量），测量脚本为 `scripts/b3_bench.py`；速度与评估结果尚未产出。完整 trace A/B 的逻辑回放（LRU/LFU/ARC）和恢复调度的离散事件仿真已完成，P1 评估结论见 `docs/P1_RECOVERY_SCHEDULING_EVAL.md`（第一轮，只换读取顺序）和 `docs/P1_ROUND2_BANDWIDTH_BUDGET_EVAL.md`（第二轮，补上 SSD 带宽预算），两轮按预设门槛都是 NO-GO（仿真参数均为假设值，不是实测）。模式 A 适配器尚未开始；模式 B 的 GPU 速度测量正在 5060 Ti 上进行（`docs/B3_JOINT_OPTIMIZATION.md` §4.6、§4.9），还没有可报告的速度结果；SSD 性能实验尚未开始。

## 先读

1. `docs/EXECUTION_PLAN.md`：首版执行优先级与里程碑
2. `DEVELOPMENT.md`（v1.0.1）：开发与验收规范，权威依据
3. `docs/ARCHITECTURE.md`：代码结构与包依赖规则
4. `docs/RESEARCH_PLAN.md`：研究决策与时间表
5. `docs/P1_RECOVERY_SCHEDULING_EVAL.md`：P1 恢复调度评估与 go/no-go 结论

## 快速开始（不需要第三方包，Python ≥ 3.11）

```bash
pip install -e .        # 先安装项目本身；本项目没有第三方依赖
python -m unittest discover -s tests -t . -v
python scripts/replay_trace.py data/samples/qwen_traceA_head1000.jsonl \
    --capacities 256 1024 4096 --warmup 100 \
    --output results/local/trace_replay.json --events results/local/trace_events.jsonl
```

没有执行安装时，`tests/__init__.py` 会显式把 `src` 加入模块搜索路径，单元测试同样能跑，但这只是兜底。

回放结果应与 `results/validation_v4/trace_replay.json` 一致（`prefix_reuse_ratio` 为 0.2131425443）。这是串行逻辑缓存模型的输出，不是 GPU 命中率，也不能据此给出吞吐、时延或上下文扩展倍数。

## 两套运行环境

A、B 必须使用独立的 Python 环境：vLLM 0.32.0 要求 `transformers>=5.16.1,<5.20.0`，B 固定 5.24.1。已验证的 CPU 环境与锁文件见 `probes_vllm/README.md` 和 `probes_hf/README.md`；RTX 3090 的两套 GPU 依赖清单、解释器和运行方式见 [GPU 环境记录](environments/README.md)。两个环境里都用 `pip install -e .` 安装本项目（本项目没有第三方依赖）。

## 校验设计基准

在仓库根目录运行 `sha256sum -c docs/BASELINE_SHA256.txt`，确认规范、两份计划、30 页 v4 报告和验证包与设计基准逐字节一致。

## 许可证与第三方材料

本项目采用 Apache-2.0。`data/samples/` 中的 trace 样本来自 [alibaba-edu/qwen-bailian-usagetraces-anon](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon)（commit `5f7439c51ec248a0c585f7d90a41a6f57773b912`，Apache-2.0），取样方式见 `data/samples/sample_provenance.json`。`probes_vllm/upstream/` 中是 vLLM v0.32.0 的源码片段（Apache-2.0）。
