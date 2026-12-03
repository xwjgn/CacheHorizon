# RTX 3090 复现和原始记录

GitHub 归档入口为 [`results/2026-12-03-3090/`](../results/2026-12-03-3090/README.md)，其中包含逐文件 SHA-256 清单和恢复服务器 `repo/`、`runtime/` 布局的命令。下文沿用服务器目录约定。

## 从 GitHub 检出后运行

基础回归需要 Python 3.11 及以上。GPU 复现使用 Linux x86_64、Python 3.12、NVIDIA GPU，以及下列独立环境；本次实机验证为 RTX 3090 和驱动 580.119.02。创建环境和模型下载需要网络。

```bash
# 在检出的仓库根目录运行。
python3.12 -m venv .venv-hf
.venv-hf/bin/python -m pip install -r environments/hf-cu128-linux-x86_64-py312.txt
.venv-hf/bin/python -m pip install --no-deps -e .
.venv-hf/bin/python -m pip check
.venv-hf/bin/python -m unittest discover -s tests -t . -v

python3.12 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -r environments/vllm-cu129-linux-x86_64-py312.txt
.venv-vllm/bin/python -m pip install --no-deps -e .
.venv-vllm/bin/python -m pip check
.venv-vllm/bin/python -m unittest discover -s tests/integration/vllm -t . -v

python3.12 scripts/verify_3090_archive.py
```

`--no-deps` 仅用于安装本项目；本项目的第三方依赖列表为空，框架依赖由前一条完整锁文件安装。A、B 各自解析和检查依赖，不混装。两套锁文件是本次服务器安装状态，CUDA 构建和硬件支持仍以实际环境检查为准。

首次真实模型 smoke 可使用 0.6B checkpoint。以下命令直接使用 GitHub 归档中的原始语料，在相同分块下运行原生和 B3，新的结果写到独立目录。`MODEL_ROOT` 可以改为已有的模型存放位置：

```bash
MODEL_ROOT="$(pwd)/models"
.venv-hf/bin/python scripts/prepare_3090_models.py --destination "$MODEL_ROOT" --model qwen3-0.6b
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
mkdir -p results/local/checkpoint-smoke
for method in native B3; do
  .venv-hf/bin/python scripts/b3_bench.py point \
    --method "$method" --model qwen3-0.6b \
    --checkpoint "$MODEL_ROOT/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca" \
    --revision c1899de289a04d12100db370d81485cdf75e47ca \
    --prompt-file results/2026-12-03-3090/runtime/3090-4b/prompt-source.txt \
    --prompt 512 --new 8 --chunk 128 --block-tokens 256 \
    --dtype bfloat16 --sdpa-backend efficient --budget-gib 10 \
    --output "results/local/checkpoint-smoke/$method.json"
done
.venv-hf/bin/python - <<'PY'
from pathlib import Path
import json
root = Path('results/local/checkpoint-smoke')
rows = [json.loads((root / f'{name}.json').read_text()) for name in ('native', 'B3')]
assert all(row['outcome'] == 'ok' for row in rows)
assert rows[0]['runs'][0]['tokens_sha256'] == rows[1]['runs'][0]['tokens_sha256']
print('Native and B3 checkpoint smoke passed; generated token hashes match')
PY
```

更完整的 `scripts/check_hf_checkpoint.py` 运行原生和 B1/B2/B3，记录 logits、生成序列、KV 逐字节对照及不同分块之间的数值差异。它同时要求跨分块容差通过，因此在已有报告记录的 BF16 容差失败上会返回状态码 2；同分块逐位一致与跨分块容差应分别解读，不能将该状态当作部署或导入失败。

本轮在单卡服务器运行。项目根目录为 `/root/rivermind-data/CacheHorizon`，Git 工作树在 `repo/`，原始输出在同级的 `runtime/`，权重在 `models/`。两个运行栈装在系统盘。模型 revision、tokenizer revision 和输入 token 摘要以各自的 manifest 或工作点 JSON 为准。各组长序列测试共用一个 GPU 文件锁。

## 从数据盘复核

下面的命令在服务器项目根目录运行。第一组只读取工作点并重算审核结果，最后三条测试使用各自的已安装环境。

```bash
cd /root/rivermind-data/CacheHorizon
HF=/opt/cachehorizon/envs/hf/bin/python
VLLM=/opt/cachehorizon/envs/vllm/bin/python
"$HF" runtime/implementation-review/verify_points.py
cd repo
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
flock /tmp/cachehorizon-project-gpu.lock "$HF" -m unittest discover -s tests -t . -v
"$VLLM" -m unittest discover -s tests/integration/vllm -t . -v
"$HF" -S -m unittest tests.unit.test_cpu_pool.Backends.test_auto_falls_back_without_torch
```

`point-integrity.json` 保留每个输入条件、可比较的 token 摘要、全部错误和运行文件名。对 B1/B2/B3，同一轮检查公式对应的有效 H2D、写回 D2H 和计入无效预取的实际复制字节。B0 的全量写回按自身计数查看。原生参考、一个方案独自完成、多个方案互相一致分别标记。计量用的模型/输入/后端一致性边界和显存预算见每个工作点的 `point` 与 `env`。

## 逐项追溯

| 要核实的结论 | 项目根目录下的证据 |
|---|---|
| 双环境、硬件、Attention 内核与设备采样基线 | `repo/environments/`、`runtime/3090-baseline/BASELINE.md` |
| PCIe 与计算重叠、卷混合 I/O | `runtime/3090-system-supplement/compute-link.json`、`mixed-volume.json` |
| 0.6B 和 4B 同路径数值、整段与分块数值 | `runtime/3090-baseline/model/verification.json`、`runtime/3090-4b/short/verification.json`、`runtime/3090-numerics/` |
| 4B 中长序列 TTFT、TPOT、E2E、显存及容量 | `runtime/3090-4b/points/`、`capacity-confirmation/` |
| 真滑窗模型的掩码、逐步 logits、最终缓存 | `runtime/3090-window/verification.json` |
| vLLM 服务原生与外部插件、并发分叉、冷读 | `runtime/3090-mode-a/` |
| 三级主副本、专用工作线程、物理读与需求等待 | `runtime/3090-tiering/summary.json` |
| 块大小对照 | `runtime/3090-granularity/` |
| 规划器标定、留出点和原设计收益门槛 | `runtime/3090-planner/` 及其 `innovation/` 子目录 |
| 8K 同负载 B0、B1、B2、B3 及 0.6B 长度覆盖 | `runtime/3090-ablation/` |
| 当前实际测试日志与视频 | `runtime/implementation-review/` |

开发人员可从 `runtime/3090-4b/run_study.py`、`bracket_native.py` 与 `extended_capacity.py` 续跑 4B 工作点。从 `runtime/3090-planner/run_study.py` 和 `innovation_gate.py` 复现标定和留出实验。两个研究中每个完成点分别存盘。正式复测请保留原始文件并为新一轮设置独立的输出目录。长跑期间新建的冻结源树为 `runtime/3090-4b/run-source/`。在其 `SOURCE.json` 逐文件校验，树摘要以 `70c1163c2d1d` 开头。工作点的 `runner_source` 指示采用该树的进程。本轮冻结目录没有 .git，早期 b3_bench.py 写出的 commit=unknown / worktree_dirty=false 仅为原记录；该目录由上述文件摘要标识。现版脚本把无法查询的 Git 状态记为 null。不同时间的旧 unknown 记录在打包检查中分别对待。在快照创建前启动的点来自当时的活动工作树。对这些点应以当时的配置、输入与输出签名及独立复测追溯。每套环境的依赖来自当前工作树的 `environments/`。权重和长语料的身份清单位于对应的实验目录。4B 的输入语料快照随证据包保留。

## 指标解释

- B 模式的历史 KV 按有效字节统计。层更新入口时已有有效 GPU 副本计为就绪，按字节加权的发布时间差与整个 host update 的返回耗时分别报告。
- A 模式的前缀命中使用服务端报告的连续缓存输入 token。使用缓存的数据量、Linux 线程物理读记账和客户端 TTFT 分列。
- 容量实验固定模型、精度、输入前缀、32 个输出和 20 GiB 分配器预算。每个成功点须完成 prefill 和 decode。原生失败处可以比较两个卸载方法的绝对成绩，扩展比要附原生边界的网格精度和最高成功点复核。
- 共同可运行点的吞吐按同样的生成 token 数除以实际区间。延迟缩短百分比与吞吐提升百分比分开计算。诊断用 profiling 会改变计时，单列对照组。
- 视频中的设备查询和 GPT-Neo 推理在录制时实际执行。其余章节调用服务器原始记录校验器。逐行时间戳来自真实标准输出，回放缩短等待空档。全部框架和模型版本可查各自的 JSON。
