# 本次 PR 的重新验证

验证对象为暂存 Git tree `2e2acfd90c471aa16fe0c93b140b1042e768124f` 导出的文件，在服务器独立临时目录解包后运行。源码不从服务器活动工作树导入。`source-integrity.json` 逐文件确认最终提交的源码、脚本、测试、环境锁和探针与已测候选版本完全相同。之后仅补入新出现的数据 ZIP、恢复原始结果索引、更新文档和添加本验证记录。

- HF/CUDA：493 项，484 项通过，9 项按环境跳过。
- vLLM 独立环境：8 项通过。
- 无 Torch 回退：1 项通过。
- 两套 GPU 环境的 `pip check` 通过。
- wheel 构建、安装，以及安装包中的 HF/vLLM 模块导入通过。
- 三个原始模型的所有清单文件长度和 SHA-256 通过。
- 真实 Qwen3-0.6B、512 输入、8 输出、128 分块：原生、B3、B3 single-gather 均成功，生成 token SHA-256 完全相同。
- 最终服务器数据覆盖：全部 813 个 runtime/baselines 文件均被清单覆盖，SHA-256 与服务器原件一致；只排除 Python 字节码及工具缓存。

详细命令与返回码见 `summary.json`，每个检查的 stdout/stderr 保存在同名 `.log` 中。三个 `checkpoint-*.json` 是本次真实模型推理的完整结果。`validation-runner.py` 和 `coverage-runner.py` 记录本次服务器临时目录下的验证过程；日常复跑使用仓库的 [复现说明](../../../docs/3090_REPRODUCTION.md)。

测试使用已安装且通过依赖检查的 Linux x86_64 / Python 3.12 双环境及 RTX 3090。上述结果不代表其他框架版本、硬件或原始报告中已列明的失败配置都会通过。
