# B3 / 模式 B 在 RTX 5060 Ti 上的实测数据（2026-12-01 至 12-02）

所有数据都在用户的 Windows 机器上测得：RTX 5060 Ti 16 GB（WDDM，桌面常驻约 4.5 GiB），PCIe 4.0 x8 半双工，约 14.3 GB/s。测试用的是现成的 cws 环境（torch 2.8，transformers 4.57.1），没有安装任何东西。显存上限为 10 GiB，SDPA 固定为 memory-efficient。每个点一个新进程。实验设计与修订见 `docs/B3_JOINT_OPTIMIZATION.md` §4.6–4.11。

结论见 [REPORT_r4.md](REPORT_r4.md)：r4 评估报告，末尾补充了碎片修复与 capacity 结果。

| 目录 | 内容 | 代码 |
|---|---|---|
| `r1/` | link 带宽、probe（SDPA 后端、锁页取整、WDDM）、smoke（8/8 ok，留存的 token 哈希前 16 个十六进制字符一致，字节等于预测）、作废的第一次标定说明 | 3e8e261 |
| `r3/` | calibration（36 点）、baseline（48 点，各 3 次重复）、granularity（10 点），以及显存采样 | 8d3eb64 |
| `r4/` | calibration（39 点，拟合用，与 `results/r4/b3_calibration.jsonl` 相同）、evaluation（94 点，73 ok / 17 oom / 4 error）、`check` 预测误差输出、link、显存采样 | 6fa867c / 06aff73 |
| `r5/` | capacity 阶梯搜索：各方法在 10 GiB 下的最长上下文（35 次 probe + 7 条汇总） | ab67398 |
| `tools/` | 设备端把结果压缩成可回传文本、再在这边展开与校验所用的脚本 | |

最长上下文（`r5/`）：

| 方法 | 最长跑通 | 第一个失败 | 限制因素 |
|---|---|---|---|
| 原生 HF | 10240（C=512、8192）；8192（C=2048） | 12288 / 10240 | 显存 OOM |
| HF offloaded | 8192（C=512）；24576（C=2048） | 16384 / 32768 | 主机锁页内存（主机可用仅 16–19 GiB），由保护机制停止 |
| B2（B3 不留常驻层时与之相同；B3 未单独测） | 57344（C=512、2048） | 65536 | 显存 OOM |

整理说明：

- 各 jsonl 是逐行 CRC 校验后展开的结果。设备只能回传文本，所以浮点数保留 6 位有效数字，逐层时间按前向汇总（各轮 README 有说明）。回传原文 `*.compact.txt` 带每行 CRC，没有入库，仍在项目文件 `b3/gpu-r1/` 中。
- 为不公开本机用户目录，`manifest.config`、`manifest.command` 和错误栈里的 Windows 临时目录路径统一替换成了 `%TEMP%`。除此之外，与项目文件中的归档逐字节相同；因此各轮 README 里记的 sha256 对应的是项目文件里未替换的原件。
- 规划器的拟合在 `results/r4/b3_fit.json`，评估点在 `configs/b3_evaluation_r4.toml`。
