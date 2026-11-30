# P1 恢复调度仿真（结果类别：离散事件仿真，参数为假设值）

结论与解读见 `docs/P1_RECOVERY_SCHEDULING_EVAL.md`。

| 文件 | 内容 | 生成命令 |
|---|---|---|
| `explore_A.json` / `explore_B.json` | 负载探索，只跑 `demand_first`，用于选负载倍率 | `run_sim.py explore` |
| `tune_A.json` / `tune_B.json` | 调参段（30–60 min），全部调度器与参数网格 | `run_sim.py tune` |
| `test_A.json` / `test_B.json` | 测试段（60–120 min），冻结后的配置（`54acb69` 选定的参数） | `run_sim.py test` |
| `gate.json` | 门槛判定与各点对比 | `p1_decision.py gate` |

tune、test 与 `gate.json` 在干净的 commit `86dc9b5`（代码审查修正后）上生成，`manifest.worktree_dirty = false`；参数仍是 `54acb69` 冻结的那一组，选择结果与修正前相同。explore 更早（工作区有未提交改动），当时还没有 `recovery_floor` 指标，TPOT 也还统计窗口外样本，只用于选负载倍率。仿真无随机数，同一 commit 与配置下除调度器计时（`scheduler_us_per_call`、`counters.scheduler_seconds`）外结果逐位相同。固定放置所用的回放缓存写在 `results/local/`（不进 Git），会按 trace 哈希、回放代码与放置配置自动重建。
