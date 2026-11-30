# 完整 trace A/B 策略回放（结果类别：逻辑回放）

`replay_A.json`、`replay_B.json` 由 `scripts/replay_policies.py --trace A|B` 按 `configs/replay_policies.toml` 生成：LRU/LFU/ARC 在仿真放置容量、v4 容量、按后缀优先入队和单层容量曲线下的前缀块复用率，按预热 / 调参 / 测试三段分别统计。这是逻辑复用，不是 GPU 需求就绪命中率、字节量或延迟。生成时工作区有未提交改动（代码随后在 `54acb69` 提交，回放部分未再改动）。
