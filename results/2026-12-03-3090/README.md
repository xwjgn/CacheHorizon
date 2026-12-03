# RTX 3090 服务器实验归档（2026-12-03）

本目录保存服务器 `/root/rivermind-data/CacheHorizon/runtime/` 的实验结果、失败点、测试日志、冻结源码、演示、汇总报告和方法表。对应的服务器工作树以 `4e506d2e42011c7651ffc520dcc40a9c7349fd05` 为基线，本次 PR 同时将其未提交的复现代码、测试、环境锁和说明同步到仓库的标准目录。

## 阅读入口

- [服务器进度与四项指标](runtime/PROJECT_PROGRESS.md)
- [实验汇总 HTML](runtime/proj21-contest-inventory-2026-12-03/results.html)
- [逐项证据索引](runtime/proj21-contest-inventory-2026-12-03/evidence-index.json)
- [方法与文献工作簿](runtime/outputs/proj21-methods-2026-12-03/CacheHorizon-methods-and-literature.xlsx)
- [复现说明](../../docs/3090_REPRODUCTION.md)
- [64K single-gather 配对实验](../../docs/3090_64K_SINGLE_GATHER.md)
- [当前实现边界](../../docs/IMPLEMENTATION_STATUS.md)

`runtime/` 保留服务器的原始相对布局。包括真实 4B 容量、规划器标定与留出、模式 A 服务、模式 B 三级存储、数值一致性、传输粒度以及 64K single-gather。OOM、主机内存保护和未达到创新门槛的结果均保留；各组数据的结论与适用条件以对应报告为准。

## 文件完整性

[MANIFEST.json](MANIFEST.json) 记录全部 813 个运行归档及基线文件的字节数和 SHA-256，总计 43,559,919 字节。包括四份顶层分发 ZIP、原校验文件、方法表同目录的总结果 ZIP 和基线 ZIP/wheel。清单不包含自身、本 README 及新增的 PR 验证记录。`runtime/` 和 `baselines/` 文件按下载内容原样保存；Git 属性禁用这两个子树的换行转换，确保跨平台 checkout 后仍可逐字节复核。

在仓库根目录运行以下标准库检查，无需 GPU 或第三方依赖：

```bash
python scripts/verify_3090_archive.py
```

## 恢复服务器目录布局

原始报告和审核脚本约定源码位于 `PROJECT/repo/`，运行记录位于 `PROJECT/runtime/`。报告中的这两类路径均相对于 `PROJECT`，不是本归档所在的 Git 仓库根目录。为保留原始记录，文件内的服务器路径、工作树状态和旧版日志未重写。`runtime/PROJECT_PROGRESS.md` 中原有 `../repo/docs/` 链接也按该历史布局解释；在 GitHub 阅读时请使用上方的仓库文档入口。

在 Linux 上检出本 PR 后，可复制为一个新的临时复核工作区：

```bash
REPOSITORY="$PWD"
PROJECT="$(mktemp -d /tmp/cachehorizon-3090-review.XXXXXX)"
mkdir "$PROJECT/repo"
git archive HEAD | tar -x -C "$PROJECT/repo"
cp -a "$REPOSITORY/results/2026-12-03-3090/runtime" "$PROJECT/runtime"
cd "$PROJECT"
python runtime/implementation-review/verify_points.py
```

`verify_points.py` 仅重算工作点审核并写入该临时副本，不运行推理。需要框架、tokenizer 或 GPU 的复核请使用 [3090_REPRODUCTION.md](../../docs/3090_REPRODUCTION.md) 中的双环境说明。模型权重、服务器虚拟环境及长 trace 下载目录未随本次同步；冻结模型和输入的身份记录仍在各实验 manifest 中。

只排除了 Python 字节码和工具缓存。全部实验分发包、历史归档、冻结源码和失败日志作为实验来源记录保留。两次传输快照的 SHA-256 记录在本目录清单中。

## 模型与可运行入口

服务器上约 10 GB 的三个公开预训练 checkpoint 由其原始模型清单固定版本、文件长度和 SHA-256。它们通过下列命令恢复到服务器约定的 `models/<名称>/<revision>/` 布局，不需要把大权重再次存入 Git。只做核心回归不需要这些权重。

```bash
# 在仓库根目录执行。使用 Python 3.12；下载并校验三个模型。
python scripts/prepare_3090_models.py --destination "$PROJECT/models"
# 如仅复现 Qwen3-0.6B，追加 --model qwen3-0.6b。
# 已有权重时不访问网络，逐文件检查全部字节：
python scripts/prepare_3090_models.py --destination "$PROJECT/models" --verify-only
```

下载器优先使用固定 revision 的官方 URL，再尝试原模型清单的下载源；所有来源都必须通过清单中的 SHA-256。框架 GPU 环境的创建、回归与真实模型 smoke 命令见 [3090_REPRODUCTION.md](../../docs/3090_REPRODUCTION.md)。本次上传的重新验证结果见本目录的 `pr-validation/`。
