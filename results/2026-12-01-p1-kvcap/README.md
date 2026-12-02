# P1 KV 容量复查（结果类别：离散事件仿真，参数为假设值）

结论与解读见 `docs/P1_KV_CAPACITY_RECHECK.md`。引擎改为 decode 增长受 KV 容量约束（每次迭代开始时分配本步 token，放不下时 vLLM 式重算抢占）之后，重跑第一、二轮的全部调参段、测试段、补跑上界和尾部分析。配置与原来相同。

| 目录 | 内容 | 生成命令 |
|---|---|---|
| `r1/` | 第一轮：`tune_A/B.json`、`test_A/B.json`、`select.txt`、`gate.json` | `run_sim.py tune\|test --config configs/sim_p1.toml --trace A\|B`；`p1_decision.py select\|gate --config configs/sim_p1.toml` |
| `r2/` | 第二轮：8 个工作点的 `tune_*.json`、`test_*.json`，`select.txt`、`gate.json`、`posthoc_A/B.json`、`tail_tune/test_edf.json` | 同 `results/2026-12-01-p1-r2/README.md` 中的命令（配置 `configs/sim_p1_r2.toml`、`configs/sim_p1_r2_posthoc.toml`） |

所有运行都在干净的 commit `9a7e0e9` 上完成（`manifest.worktree_dirty = false`）。之后对 `model.py`、`scheduling/base.py` 的改动只涉及注释。两轮的选参结果与原冻结配置相同，因此测试段直接用原冻结配置运行。原结果保留在 `results/2026-12-01-p1-sim/` 和 `results/2026-12-01-p1-r2/`，供对照。新指标：`summarize()["kv"]`、`output_throughput_tokens_per_s`；`output_tokens_per_s` 已改名为 `arrived_output_tokens_per_s`（原结果文件里仍是旧名）。
