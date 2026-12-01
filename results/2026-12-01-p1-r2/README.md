# P1 第二轮：SSD 带宽预算（结果类别：离散事件仿真，参数为假设值）

结论与解读见 `docs/P1_ROUND2_BANDWIDTH_BUDGET_EVAL.md`。配置 `configs/sim_p1_r2.toml`（调参网格与冻结的测试配置）、`configs/sim_p1_r2_posthoc.toml`（门槛判定后补跑的解释用上界）。

| 文件 | 内容 | 生成命令 | commit |
|---|---|---|---|
| `tune_<工作点>.json` | 调参段（30–60 min），54 种配置 | `run_sim.py tune --config configs/sim_p1_r2.toml --points <点>` | `77d0786` |
| `select.txt` | 按预设规则选参的输出 | `p1_decision.py select` | `77d0786` 的结果 |
| `test_<工作点>.json` | 测试段（60–120 min），冻结后的 12 种配置 | `run_sim.py test --config configs/sim_p1_r2.toml --points <点>` | `4c368cf`（冻结提交） |
| `gate.json` | 门槛判定（方法 `deadline_bw`）与各点对比、上界、消融 | `p1_decision.py gate --config configs/sim_p1_r2.toml` | 同上 |
| `tail_tune_edf.json` | 调参段 EDF 的 P99 尾部来源与“重算/放置”估算 | `p1_tail_analysis.py --segment tune --scheduler edf` | `b685a7e` |
| `posthoc_no_write_cap_A.json` / `_B.json` | 门槛判定后补跑：EDF 写回缓冲不设上限（不参与判定） | `run_sim.py test --config configs/sim_p1_r2_posthoc.toml` | `bf8610d` |

所有文件生成时 `manifest.worktree_dirty = false`。`77d0786` 到 `b685a7e` 之间 `src/` 没有改动（只改了配置、门槛脚本和分析脚本）。第一轮配置（`demand_first`、`fixed_window` W=4/256、`edf`、`deadline`、瞬时 I/O 上界）在这些提交上的调参段与测试段结果与 `results/2026-12-01-p1-sim/` 逐位相同（调度器计时与新增的强制写计数除外）。仿真无随机数；固定放置所用的回放缓存写在 `results/local/`（不进 Git），会自动重建。
