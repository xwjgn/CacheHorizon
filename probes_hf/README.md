# HF 自定义 Cache 与分块 prefill：最小运行验证

## 已完成的验证

在独立虚拟环境中，用随机初始化的 tiny Llama 和 dense Qwen3，实际执行了：

```python
model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    cache=ProbeCache(num_layers),
    cache_implementation=None,
    prefill_chunk_size=7,
    disable_compile=True,
    use_cache=True,
    do_sample=False,
    num_beams=1,
    max_new_tokens=6,
    return_dict_in_generate=True,
    output_logits=True,
)
```

**4 / 4 场景通过。** 两个模型各验证了空缓存开始和从非空缓存恢复。每个场景都比较了原生 `DynamicCache` 整段 prefill、原生缓存分块 prefill、自定义缓存分块 prefill 三条实际路径。

这里的 `ProbeCache` 是真正的 `Cache` 子类；每层 `ProbeLayer` 是直接实现 `CacheLayerMixin` 抽象方法的子类。模型的真实 attention 调用经过它的 `update(..., kwargs=kwargs)`，没有修改 Transformers 源码，没有 monkey patch 框架方法。

本验证证明固定版本中的这一条 **CPU 接口路径已跑通**。自定义缓存保留完整 CPU tensor，目的是检查接口、掩码、位置和长度语义；它尚未实现 CPU 主副本与 GPU 两槽卸载，也不是比赛要求的完整分配器。

## 环境与版本

| 项目 | 实际环境 |
|---|---|
| Python | 3.12.14 |
| torch | 2.9.1+cpu，官方 CPU wheel |
| Transformers | 5.24.1 |
| 审计 commit | `e68083bdf4035ba6d75976a3b7ce15c98a61f278` |
| 执行设备与精度 | CPU、float32 |
| attention | eager |
| 线程、batch、beam | 1、1、1 |
| 模型权重 | 随机初始化，无预训练权重下载 |
| GPU | CUDA 不可用，device count 为 0；未观察到 nvidia-smi 或 NVIDIA 设备文件 |

已安装包中的 8 份关键 Transformers Python 源码，与此前按完整 commit 下载的文件逐一 SHA-256 匹配。对应文件包括 generation/utils、generation/configuration_utils、cache_utils、masking_utils、Llama、Qwen3、Qwen3 config 和 deprecation 工具。

依赖安装在本目录 `.venv`，没有修改根环境。这里没有安装 vLLM。若 vLLM 0.32 的依赖约束为 `transformers<5.20`，应保留独立的 vLLM 环境；不要把该环境与此处 HF 5.24.1 强行合并，也不要为合并而改动本次已经固定的审计版本。共享 core 应保持不导入这两个框架；本探针属于 HF 适配层。

## 模型与输入

两个 tiny 模型均为 3 层、hidden size 32、intermediate size 64、4 个 query heads、2 个 KV heads、head dimension 8、词表 97、位置容量 128。Qwen3 使用 full attention，关闭 sliding window。固定随机种子为 314159。

输入长度 19，chunk size 7，生成 6 个 token：

- 空缓存场景：实际 prefill 输入块为 `7, 7, 5`，随后 5 次单 token decode forward。
- 恢复场景：先 forward 6 个 token 填充缓存；再向 `generate` 提供完整的 19 token 输入和 mask。生成入口只处理剩下的 13 个 token，实际 prefill 块为 `7, 6`，随后 5 次单 token decode forward。

最后输出序列长度为 25，所有层的缓存长度为 24。原因是最后一个刚选出的生成 token 尚未再次送入模型，不应把“缓存少一个 token”误判为错误。

## 数值与调用路径结果

容差为 `atol=1e-6, rtol=1e-5`。下面的最大误差是每个场景的 6 次 next-token logits 中的最大绝对差。

| 模型 / 场景 | 原生整段 vs 自定义分块最大 logits 误差 | 原生分块 vs 自定义分块 | greedy token 序列 | 逐层 KV 与调用断言 |
|---|---:|---|---|---|
| Llama / 空缓存 | 5.9604645e-08 | logits 逐元素完全相同 | 一致 | 通过 |
| Llama / 非空缓存恢复 | 8.9406967e-08 | logits 逐元素完全相同 | 一致 | 通过 |
| Qwen3 / 空缓存 | 5.9604645e-08 | logits 逐元素完全相同 | 一致 | 通过 |
| Qwen3 / 非空缓存恢复 | 7.4505806e-08 | logits 逐元素完全相同 | 一致 | 通过 |

脚本实际检查：

- 每次 model forward 收到的是同一个 Cache 对象，generation 输出也返回该对象。
- 分块 prefill 与 decode 的真实输入长度，符合预期轨迹。
- 自定义层收到额外的 `kwargs` 关键字，每次 `before + append == after`。
- 每层 update 的追加 token 轨迹、最终缓存长度和生成长度。
- 三条路径的 greedy 序列、每步 logits，以及最终每层 K/V tensor。
- 安装版本和关键源文件的哈希与固定审计 commit 一致。

完整原始结果和每次调用记录见 `runtime_results.json`；审计文件哈希见 `audited_source_checksums.json`。

## 复现

下面的精确锁文件对应 **Linux x86_64、glibc 2.28+、Python 3.12**，其中 torch 指向官方 CPU wheel，不会引入 NVIDIA CUDA 运行库。需要联网安装依赖；运行探针本身启用了 HF offline 模式，不下载模型或 tokenizer。

```bash
cd /path/to/probes_hf
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --index-url https://pypi.org/simple requirements.lock.txt
.venv/bin/python run_probe.py --output runtime_results_reproduced.json
```

若只需要重建同一主版本环境而不严格锁定全部传递依赖，可安装 `requirements-cpu-linux-py312.txt`；本次结论对应的精确依赖集合仍以 `requirements.lock.txt` 为准。不要在用户原有环境里直接运行安装命令。

成功时脚本输出四行 `passed: true` 和总结果 `passed: true`，退出码为 0。失败会写入对应场景的异常/traceback 或失败断言，并以非零退出码结束。

## 文件说明

| 文件 | 用途 |
|---|---|
| `probe_cache.py` | 自定义 Cache / CacheLayerMixin 实现及调用轨迹 |
| `run_probe.py` | tiny 模型构造、真实 generate、数值/长度/源码校验 |
| `requirements.lock.txt` | 本次环境的全部依赖版本与 CPU torch URL |
| `requirements-hf.txt` | HF 主版本固定 |
| `requirements-cpu-linux-py312.txt` | CPU wheel 与 HF 依赖入口 |
| `audited_source_checksums.json` | 固定 commit 的 8 个 Python 文件哈希 |
| `runtime_results.json` | 本次原始运行结果与完整轨迹 |

分发源码时保留上述文件；不需要打包 `.venv` 或 `__pycache__`。

## 本次没有验证的事项

没有进行 GPU 两槽复用、H2D/D2H、pinned memory、CPU 主副本一致性、SSD 路径、真实模型权重、长上下文容量或吞吐性能验证。tiny 输入只有 19 个 token，不能据此声称支持 32K/64K/128K 序列。没有验证 torch.compile、CUDA Graph、beam/speculative decoding、混合 batch、sliding-window 或多卡。

下一项独立 gate 是在真实 GPU 上实现槽位生命周期和 append-only 回写，先验证输出一致性与事件依赖，再测传输字节、等待时间和长序列 prefill/decode 峰值。CPU 接口验证的成功不能替代这些实验。

## 对应固定版本来源

- [v5.24.1 release](https://github.com/huggingface/transformers/releases/tag/v5.24.1)
- [完整 commit](https://github.com/huggingface/transformers/commit/e68083bdf4035ba6d75976a3b7ce15c98a61f278)
- [用户 Cache 的 generation 入口](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/utils.py#L2253-L2267)
- [内置 chunked prefill](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/generation/utils.py#L4325-L4419)
- [Llama 的 Cache.update 与 attention 调用](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/llama/modeling_llama.py#L244-L267)
- [Qwen3 的 Cache.update 与 attention 调用](https://github.com/huggingface/transformers/blob/e68083bdf4035ba6d75976a3b7ce15c98a61f278/src/transformers/models/qwen3/modeling_qwen3.py#L245-L269)
