# P1 恢复调度仿真（结果类别：离散事件仿真，参数为假设值）

结论与解读见 `docs/P1_RECOVERY_SCHEDULING_EVAL.md`。

| 文件 | 内容 | 生成命令 |
|---|---|---|
| `explore_A.json` / `explore_B.json` | 负载探索，只跑 `demand_first`，用于选负载倍率 | `run_sim.py explore` |
| `tune_A.json` / `tune_B.json` | 调参段（30–60 min），全部调度器与参数网格 | `run_sim.py tune` |
| `test_A.json` / `test_B.json` | 测试段（60–120 min），冻结后的配置（commit `54acb69`） | `run_sim.py test` |
| `gate.json` | 门槛判定与各点对比 | `p1_decision.py gate` |

explore/tune 生成时工作区有未提交的改动（`manifest.worktree_dirty = true`）：tune 时的 `src/` 与 `54acb69` 一致，配置只差之后追加的 `[test]` 段；explore 更早，当时还没有 `recovery_floor` 指标和扩大后的窗口网格，其余逻辑相同。test 在干净的 `54acb69` 上生成。仿真无随机数，同一 commit 与配置下结果逐位相同。固定放置所用的回放缓存写在 `results/local/`（不进 Git），会按 trace 哈希与放置配置自动重建。
