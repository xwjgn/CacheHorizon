# RTX 3090 设备基线与 Qwen3-0.6B 正确性验收

2026-12-02，北京时间。GPUHome 单卡 RTX 3090。模式 B 使用 Python 3.12、Transformers 5.24.1、PyTorch 2.9.1+cu128。模型、代码、输入和原始测量的身份分别保存在本目录。

## 模型结果

模型与 tokenizer 使用官方 Qwen/Qwen3-0.6B，revision 为 c1899de289a04d12100db370d81485cdf75e47ca。模型文件摘要与来源见 model/checkpoint-manifest.json。

输入为冻结的 DEVELOPMENT.md 前 2053 个 token。batch=1，BF16，固定 512-token 分块，尾块 5 个，输出 32 个 token。输入 SHA-256 为 55db70fbd4be92ce3a4d03f01d556c4cb204cfe5a3c914fb89f90dfa1ca04996。B3 的 28 层中有 7 层常驻。20 GiB 是分配器上限。

相同分块时，原生 HF 的两次运行以及 B1、B2、B3、B2 释放后复用均逐位匹配。每个分层方案核对了 32 步全词表 logits、生成 token 及全部 28 层最终 K/V，共 239,009,792 字节。该输入采用完整注意力，单请求，未向 SSD 逐出。

原生 HF 整段预填充与原生 512 分块之间，32 个 greedy token 一致。固定 token 序列下 logits 最大绝对差 0.3203125，平均绝对差 0.03980659。事前门槛分别为 0.5、0.02，平均误差超限。两次整段运行彼此逐位一致。

模型对照的协议、输入 ID、逐步误差与逐层摘要见 model/protocol.json、model/input.json、model/verification.json。model/CHECKPOINT_REPORT.md 给出复跑命令。编号文本的初次试跑独立保存在 model/pilot-numbered-records/。

## 同工况短序列测量

标准 b3_bench.py sweep 入口启动独立进程，每种方法先用短输入暖机，再测 3 次。表中是各指标中位数，速度只代表此配置。15 次生成的完整 token 哈希相同。原生比较判定及预期传输量检查见 model/representative-checks.txt。

| 方法 | 首 token 毫秒 | 后续每 token 毫秒 | 端到端秒 | 峰值 allocated MiB |
|---|---:|---:|---:|---:|
| native | 167.5 | 27.9 | 1.035 | 1402.6 |
| offloaded | 234.4 | 35.3 | 1.329 | 1187.6 |
| B1 | 383.6 | 89.2 | 3.146 | 1189.6 |
| B2 | 398.6 | 96.3 | 3.382 | 1197.6 |
| B3 | 359.0 | 82.7 | 2.919 | 1261.6 |

在这个显存余量较大的工作点，原生 HF 最快。官方卸载比 B3 更快，分配显存也更低。20 GiB 上限与 10/16 GiB 压力点、4B 容量边界均需分别解释。

## 设备与有效传输带宽

驱动 580.119.02，物理显存 24 GiB。空闲及持续双向传输时协商 PCIe Gen4 ×16，活动中每条 lane 为 16 GT/s。容器主存上限 100 GiB，测量开始时距上限 80.42 GiB。申请 64 MiB 加一个字节，按页实际注册 67,112,960 字节。进程 VmLck/VmPin 与 PyTorch 缓存分配器统计未覆盖这批直接注册的页。

下表为每种传输大小分别启动五轮测量所得的中位数。GB/s 使用十进制，双向列是同时传输两个方向的合计。

| 每方向每次长度 | H2D GB/s | D2H GB/s | 双向合计 GB/s |
|---|---:|---:|---:|
| 64 KiB | 3.19 | 3.23 | 3.25 |
| 1024 KiB | 18.54 | 14.52 | 22.43 |
| 16384 KiB | 26.18 | 19.80 | 26.07 |
| 65536 KiB | 20.84 | 18.75 | 25.06 |

## 数据盘与 attention 工作区

数据盘是 ext4 上的 LVM 卷，sysfs 可追溯到 Intel SSDPE2KX080T8 NVMe。使用 1 GiB 独立临时文件，Linux O_DIRECT，QD1，三轮读写。每个写入阶段结束执行一次 fdatasync。下表为按轮中位数，写入带宽计入该次同步。随机读写的延迟分位值与逐轮数据见 storage/volume.json。测试文件已删除。

| 模式 | 读 MiB/s | 写 MiB/s |
|---|---:|---:|
| 1 MiB 顺序 | 1502.7 | 2573.8 |
| 64 KiB 随机 | 505.2 | 1248.8 |
| 4 KiB 随机 | 92.2 | 187.8 |

原始 Transformers 调用强制 math、efficient、flash 和 cuDNN，共 12 个后端/形状组合；每个可执行点都通过了预先登记的逐元素误差检查。项目实际固定 efficient 的包装路径另做了算子派发核对。第一层首段 1792 tokens、已有 1792 再输入 256，以及已有 2048 再解码 1 token 的临时峰值分别为 14 MiB、17 MiB、4 KiB。这里计入项目包装层的临时张量，只覆盖 PyTorch 分配器可见部分。单算子与整模型两类证据分别见 attention/ 和 model/。

## 适用范围

本轮给出 3090 设备基线和 0.6B 短输入对照。4B 长序列的 workspace、主机内存压力、SSD 逐出回读与各预算下的最大可运行长度仍需要在对应工作点实测。

## 软件回归与交付

Ran 457 tests in 126.221s；OK (skipped=2)。无 torch 回退用例已在隔离环境单独通过。服务器 Git 工作树快照为 `951cc47f7a4f974b019b9e73140d04f1090b5b79`。完整日志见 full-suite.log。
