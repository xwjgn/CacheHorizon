# P1 第二轮：SSD 带宽预算（结果类别：离散事件仿真，参数为假设值）

结论与解读见 `docs/P1_ROUND2_BANDWIDTH_BUDGET_EVAL.md`。配置 `configs/sim_p1_r2.toml`（调参网格与冻结的测试配置）、`configs/sim_p1_r2_posthoc.toml`（门槛判定后补跑的解释用上界）。

| 文件 | 内容 | 生成命令 |
|---|---|---|
| `tune_<工作点>.json` | 调参段（30–60 min），54 种配置 | `run_sim.py tune --config configs/sim_p1_r2.toml --points <点>` |
| `select.txt` | 按预设规则选参的输出 | `p1_decision.py select --config configs/sim_p1_r2.toml` |
| `test_<工作点>.json` | 测试段（60–120 min），冻结的 12 种配置（冻结于 `4c368cf`，任何第二轮测试运行之前） | `run_sim.py test --config configs/sim_p1_r2.toml --points <点>` |
| `gate.json` | 门槛判定（方法 `deadline_bw`）与各点对比、上界、消融 | `p1_decision.py gate --config configs/sim_p1_r2.toml` |
| `tail_tune_edf.json` / `tail_test_edf.json` | EDF 下决定 P99 的请求（P98.5–P99.5）和 ≥P99 尾部在恢复期间 SSD 在做什么；“重算/放置”估算 | `p1_tail_analysis.py --segment tune\|test --scheduler edf` |
| `posthoc_A.json` / `posthoc_B.json` | 门槛判定后补跑，不参与判定：EDF 写回缓冲不设上限；写回免费 + staging 不设上限（EDF 与第一轮 `deadline` 读顺序，交叉审阅后加） | `run_sim.py test --config configs/sim_p1_r2_posthoc.toml --trace A\|B` |

所有文件都在 commit `a2d4497` 上生成，`manifest.worktree_dirty = false`。合并前自审修正了 `share` 写策略的记账和强制写计数（`20eecc4`），之后全部重跑；与修正前的运行（`77d0786` 调参、`4c368cf` 测试）相比，只有 share 基线行和强制写计数变化，选参与门槛判定不变。第一轮配置（`demand_first`、`fixed_window` W=4/256、`edf`、`deadline`、瞬时 I/O 上界）的调参段与测试段结果与 `results/2026-12-01-p1-sim/` 逐位相同（调度器计时与强制写计数除外）。仿真无随机数；固定放置所用的回放缓存写在 `results/local/`（不进 Git），会自动重建。
