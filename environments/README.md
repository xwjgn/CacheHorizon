# RTX 3090 GPU 环境

服务器系统盘的两个 Python 3.12.16 环境分开运行。项目运行时从当前源码目录导入，安装第三方依赖时分别使用对应清单。RTX 3090 为 sm86，实测驱动版本为 580.119.02。

| 模式 | 实际运行栈 | 当前解释器 | Linux x86_64 第三方依赖锁 |
|---|---|---|---|
| A | vLLM 0.32.0+cu129、torch 2.13.0+cu129、Transformers 5.19.0 | `/opt/cachehorizon/envs/vllm/bin/python` | `vllm-cu129-linux-x86_64-py312.txt` |
| B | Transformers 5.24.1、torch 2.9.1+cu128 | `/opt/cachehorizon/envs/hf/bin/python` | `hf-cu128-linux-x86_64-py312.txt` |

在新建的对应 Python 3.12 虚拟环境，从仓库根目录运行 `python -m pip install -r environments/<对应文件>` 和 `python -m pip check`。运行实验时设置 `PYTHONPATH="$PWD/src"`。原始服务器安装记录保存在数据盘的 `runtime/validation-a` 与 `runtime/validation-b/system-disk`。早期验证包的 proj21-core 是本地基线产物，当前项目代码由仓库提供。可复现的模型与输入身份记录在各实验的 manifest 中。
