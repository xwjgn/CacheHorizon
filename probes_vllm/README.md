# vLLM v0.32.0 阶段 0 探针

固定提交：`5df63a7203cdb9328d824a27b682e77c7b9928be`。本目录提供可复现代码、CPU 依赖锁和结果；不包含虚拟环境。

## 实际完成的验证

另建独立 CPU 环境并按正常依赖解析安装官方 wheel：Python 3.12.14、vLLM 0.32.0+cpu、torch 2.13.0+cpu、Transformers 5.19.0。`uv pip check` 检查 152 个包全部兼容；未安装 NVIDIA/CUDA 依赖；根环境与 HF 环境未改。此 CPU 环境用于接口验证，不代表 GPU serving 环境已经验证。

| 验证 | 实际状态 | 边界 |
| --- | --- | --- |
| 依赖范围：HF 5.24.1 与 vLLM 声明 | 已执行，不满足 `>=5.16.1,<5.20.0` | 是依赖约束冲突，不代表每个函数都实测失败 |
| 正式 `CachePolicyFactory` 加载外部类 | 通过 | 外部类继承官方 LRU；不是自研热度算法 |
| 正式 `SecondaryTierFactory` 加载外部类 | 通过 | 继承官方内存示例；不是 SSD I/O |
| 错误 `fs_backend_module_path` 与内置 `fs` 优先规则 | 通过 | 自定义 tier 应使用新 `type` 类名与 `module_path` |
| 实际安装包的 `BlockPool` CPU 元数据机制 | 通过 | 未构造完整 scheduler 或运行 GPU |
| 固定源代码隔离的同一元数据机制 | 通过 | 另列全部隔离假设 |
| 5 个关键安装源码与固定 commit 的 SHA256 | 全部一致 | 见 `result_environment_cpu.json` |

GPU 空闲块机制结果：队列 `[1,2,3,4]` 对块 1 成对 `touch/free_blocks` 后为 `[2,3,4,1]`；free count 保持 4，引用恢复 0，下一次分配选择块 2。证据只支持“可影响 GPU 保留/队列的候选入口”。完整调度准入、异步 DMA、取消、抢占、图执行均未验证；没有执行任何 GPU 推理。

## 重建 CPU 环境

本锁对应 **Linux x86_64、Python 3.12、glibc ≥ 2.39**。`requirements_vllm_cpu_direct.txt` 保留实装的 152 个精确依赖版本，为 vLLM 与 torch 指定官方 CPU wheel 的稳定 URL 和官方 SHA256；torchvision/torchaudio/torchcodec 固定 CPU 版本，Triton 指向官方 CPU release。`requirements_vllm_cpu_frozen.txt` 是原环境的原始 freeze。

需要已安装 `uv`。从本目录执行，选择一个不存在的新环境目录：

```bash
sh install_cpu_environment.sh /absolute/path/to/new_vllm_cpu_env
/absolute/path/to/new_vllm_cpu_env/bin/python probe_factories_installed.py
/absolute/path/to/new_vllm_cpu_env/bin/python probe_gpu_pool_installed.py
```

脚本使用完整依赖解析，不用 `--no-deps`，也不覆盖已有环境。锁文件已限定 CPU 依赖，请勿替换成默认 GPU vLLM 包；这套锁仅用于本目录 CPU 接口探针，不用于部署 GPU 实验。原始安装流程已执行成功；此便利重建脚本仅做语法/锁内容校验，没有重复安装第二次环境。

## 无 vLLM 环境复现隔离验证

两份原始源码随包放在 `upstream/vllm/v1/core/`；附上游 Apache-2.0 LICENSE 及 commit/hash 说明。可以直接运行：

```bash
python probe_gpu_pool_isolated.py --output result_gpu_pool_isolated.json
```

脚本默认使用随包 `upstream/`；也可用 `--source-dir` 指向该固定提交的源码根。它校验文件 SHA256，抽取原 class/function bodies，以标准库/type bindings 替代 imports，延后类型注解求值。使用合成 request，关闭 metrics/events。它没有导入 vLLM/torch，**不是引擎集成验证**。

## 下一项真实引擎边界

通过自定义 connector 的 `kv_connector_module_path` 导入入口，在 scheduler 的 `bind_gpu_block_pool` 覆写方法中确认实际池对象。仅处理有界数量的、hash/代次匹配且 `ref_cnt==0` 的已缓存非 null 块；成对 `touch/free_blocks` 不跨线程或 await，不长期 pin，不直接改队列链表。人工刷新会触发访问遥测，应与真实复用事件分别统计。

`artifact_manifest.json` 是分发白名单。虚拟环境、缓存、临时文件和完整安装/解析日志均不应打包。正式结果 JSON、简短 pip-check 输出和稳定 URL 依赖锁可分发。
