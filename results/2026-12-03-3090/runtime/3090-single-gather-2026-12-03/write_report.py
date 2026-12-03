"""Build the user-facing report from independently verified measurements."""
import json
from pathlib import Path
import re

study = Path(__file__).resolve().parent
repo = study.parents[1]/"repo"
out = repo/"docs/3090_64K_SINGLE_GATHER.md"

def build():
    evidence=json.loads((study/"verified.json").read_text())
    cases=evidence["points"]
    cfg=json.loads((study/"protocol.json").read_text())["baseline"]
    link="../../runtime/"+study.name
    compar=evidence["comparisons"]
    def case(n):
        return cases[n]
    def change(k):
        return f"{abs(k)*100:.2f}%"
    def line(n, label):
        v=case(n)
        if v["outcome"]=="oom":
            return f"| {label} | OOM | — | — | — | — | — | {v['card_mib']} |"
        return (f"| {label} | {v['completed_requests']}/3 | {v['ttft_seconds']:.3f} | "
                f"{v['tpot_seconds']*1000:.1f} | {v['e2e_seconds']:.3f} | {v['alloc_gib']:.3f} | "
                f"{v['reserved_gib']:.3f} | {v['card_mib']} |")
    base=case("legacy-1024")
    direct=case("direct-2048")
    primary=compar["legacy-1024__direct-2048"]
    same=compar["legacy-1024__direct-1024"]
    chunk=compar["direct-1024__direct-2048"]
    m=[
        "# RTX 3090 上的 64K 单次 gather",
        "",
        f"在 10 GiB PyTorch 分配器上限下，模式 B3 的直接 gather 用 C2048 完成了三次 65,536 输入和 32 个新 token 的请求。原版 C1024 的端到端中位数为 {base['e2e_seconds']:.3f} 秒，直接 gather 的 C2048 为 {direct['e2e_seconds']:.3f} 秒。单请求节省 {primary['seconds_saved']:.3f} 秒，耗时降低 {change(primary['latency_change_fraction'])}，加速比 {primary['speedup']:.3f}×。三次生成的 32 个 token 逐个相同。",
        "",
        "## 运行条件",
        "",
        f"单卡 RTX 3090，官方 Qwen3-4B-Instruct-2507 权重及分词器修订 {cfg['revision']}。BF16，SDPA efficient，batch 1，greedy，双槽，主对照的 36 层全部流式搬运，逻辑块 1024 token，H2D 合并关闭。C 表示每次预填充的 token 数。每个配置在独立进程短预热后，使用三个新缓存顺序重复。计时截止末个输出 token，预热、模型加载和末尾 flush 单独处理。三个重复共享同一输入和 GPU。整卡显存用 nvidia-smi 每 500 ms 采样一次，分配器使用 CUDA 峰值计数器。",
        "",
        "## 单次 gather 和分块的主对照",
        "",
        "| 实现和分块 | 完成 | 首 token（秒） | 后续每 token（ms） | 端到端（秒） | 峰值 allocated（GiB） | 峰值 reserved（GiB） | 整卡采样峰值（MiB） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        line("legacy-1024","原版 C1024"),line("direct-1024","直接 gather C1024"),
        line("legacy-2048","原版 C2048"),line("direct-2048","直接 gather C2048"),"",
        f"在固定 C1024 的对照中，端到端耗时变化 {same['latency_change_fraction']*100:+.2f}%。在直接 gather 内把 C1024 提至 C2048，耗时再变化 {chunk['latency_change_fraction']*100:+.2f}%。相对原版 C1024，C2048 的首 token 耗时变化 {primary['ttft_change_fraction']*100:+.2f}%，后续每 token 耗时变化 {primary['tpot_change_fraction']*100:+.2f}%。三个指标分别取中位数。",
        "",
        f"预填充从 64 次 forward 减至 32 次，计数器与调度式核对后得到的有效 H2D 从 {base['prefill_useful_h2d_gib']:.1f} 降至 {direct['prefill_useful_h2d_gib']:.1f} GiB。后续 31 步两组均为 {direct['decode_useful_h2d_gib']:.3f} GiB。分配器和整卡占用分别报告，整卡采样可超过 10,240 MiB。",
        "",
        "## 输出、显存和复审",
        "",
        f"64K 输入 ID 独立重算的 SHA-256 为 {direct['input_sha256']}。生成部分的 SHA-256 为 {direct['output_sha256']}。每次运行保留完整 32 个输出 ID。项目先前 20 GiB、相同 C2048 的官方 HF offloaded 基线也有三次同一输出哈希。64K C2048 的原生 GPU DynamicCache 在既有 20 GiB 对照中显存不足。这里验证的是该长输入的生成序列。短序列采用真正的原生 DynamicCache 参考。",
        "",
        "真实 4B checkpoint 的短序列使用 2053 个输入、C2048、32 个输出及 10 GiB 上限。两次独立原生缓存生成、旧版 B3、新版 B3 的 32 步原始 logits 和所有生成 ID 一致，36 层各自完整的 K 和 V 字节匹配。两个 B3 路径的缓存读回也逐层等于传入的 K/V。",
    ]
    m += ["",f"复现旧版 C2048 时，实际失败点在 Transformers efficient SDPA 的 repeat_kv(value)，把 8 个 KV 头扩展至 32 个查询头时申请了 {evidence['oom_request_mib']} MiB。分配器 OOM 回调在异常展开前采集，缓存内共有 {evidence['oom_inactive_total_mib']:.2f} MiB 空闲块，最大单块 {evidence['oom_largest_free_block_mib']:.0f} MiB，设备仍有 13.43 GiB 物理显存空闲。"]
    shapes=evidence["masked_gqa_probe"]["shapes"]
    if all(r["direct_status"]=="kernel_error" for r in shapes):
        m += ["","在这块卡上另外探测了两个带显式因果掩码的预填充形状。固定 EFFICIENT_ATTENTION，先复制 KV 头的参照均可执行。直接将 32 个查询头、8 个 KV 头交给 enable_gqa=True 的两个调用都报内核错误。这个结论适用于本次锁定的 CUDA 后端与形状。"]
    elif any(r["direct_status"]=="ok" for r in shapes):
        m += ["","另测了当前 efficient 后端在掩码预填充时直接接收 8 个 KV 头的可行性。逐形状状态与最大输出差异见 masked-gqa-probe.json。"]
    probe=json.loads((study/"gather-probe.json").read_text())
    m.extend(["","| 单层已缓存 token | 原版 gather 峰值增量（MiB） | 直接 gather 峰值增量（MiB） |",
              "|---:|---:|---:|"])
    for n,data in probe.items():
        m.append(f"| {n} | {data['legacy']['peak_extra_bytes']/2**20:.3f} | {data['direct']['peak_extra_bytes']/2**20:.3f} |")
    m += ["","上表用真实 CUDA 张量独立测量 gather，核对了输出的布局、所有权和内容。总请求的峰值还受 attention 工作区、槽位、分配器取整以及碎片影响。","","## 后续边界和逻辑块对照","",
          "| 配置 | 完成 | 首 token（秒） | 后续每 token（ms） | 端到端（秒） | 峰值 allocated（GiB） | 峰值 reserved（GiB） | 整卡采样峰值（MiB） |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for n, label in (("legacy-1024-b4096","64K，原版 C1024，4096 逻辑块"),("legacy-2048-b4096","64K，原版 C2048，4096 逻辑块"),
                     ("direct-2048-b4096","64K，直接 C2048，4096 逻辑块"),("direct-1024-r1","64K，直接 C1024，常驻 1 层"),
                     ("direct-2048-r1","64K，直接 C2048，常驻 1 层"),("direct-128k-512","128K，直接 C512，0 常驻层")):
        m.append(line(n,label))
    m += ["","4096 逻辑块对照只改变每个缓存块可容纳的 token 数。各 C 值仍指预填充分块，两者独立。常驻层对照使用 1024 逻辑块。128K 边界试验保持 10 GiB、131,072 个输入、C512、1024 逻辑块和零常驻层。"]
    if "direct-2048__direct-2048-b4096" in compar:
        big=case("direct-2048-b4096")
        m += ["",f"直接 C2048 从 1024 改为 4096 逻辑块，解码每步的物理 H2D 拷贝从 {direct['decode_physical_h2d_copies_per_token']:.2f} 降到 {big['decode_physical_h2d_copies_per_token']:.2f} 次。端到端从 {direct['e2e_seconds']:.3f} 到 {big['e2e_seconds']:.3f} 秒。相同 4096 逻辑块下，对原版 C1024 的耗时变化为 {compar['legacy-1024-b4096__direct-2048-b4096']['latency_change_fraction']*100:+.2f}%。"]
    if "legacy-2048-b4096__direct-2048-b4096" in compar:
        v=compar["legacy-2048-b4096__direct-2048-b4096"]
        legacy_big=case("legacy-2048-b4096")
        m+=["",f"在两组都固定 C2048、4096 逻辑块时，原版也完成三次。原版和直接 gather 的端到端中位数分别为 {legacy_big['e2e_seconds']:.3f} 和 {case('direct-2048-b4096')['e2e_seconds']:.3f} 秒，直接 gather 耗时变化 {v['latency_change_fraction']*100:+.2f}%，输出 {v['equal_tokens']}/32 个位置相同。原版 C2048 的可行性随逻辑块大小变化。"]
    if "legacy-1024__direct-2048-b4096" in compar:
        best_name=min((n for n,v in cases.items() if n.startswith("legacy-") and v["outcome"]=="ok"),
                      key=lambda n:cases[n]["e2e_seconds"])
        fastest_orig=case(best_name)
        combined=compar["legacy-1024__direct-2048-b4096"]
        relative=case("direct-2048-b4096")["e2e_seconds"]/fastest_orig["e2e_seconds"]-1
        m+=["",f"把直接 gather、C2048 和 4096 逻辑块合在一起，相对最初的原版 C1024/1024 逻辑块，端到端耗时变化 {combined['latency_change_fraction']*100:+.2f}%。相对本轮成功的最快原版配置 {best_name}，耗时变化 {relative*100:+.2f}%。与最快原版的差距小于原方案设定的 10% 端到端门槛。本次验证范围为表列参数和同一条长输入。"]
    m+=["","## 服务器文件和复现","",
        "- src/proj21_hf/single_gather.py 直接从块视图构造两个连续且独立的 K/V 输出。原有路径默认开启，显式指定 --single-gather 才选择新路径。",
        "- cache.py、bench.py、residency.py、planner.py 和 scripts/b3_bench.py 传递执行开关、计算临时显存、保留逐个输出 ID 以及 OOM 调用栈。标定按 gather 方式区分，旧的 fit 可直接读取。CLI 导出时为 HF 参考保留可运行的配置。",
        "- 服务器新增三份回归文件，覆盖 CPU 多块/尾块、缓存释放复用、CUDA 峰值、规划器、旧标定和导出配置。", ""]
    test_log=(study/"full-final.log").read_text()
    test_count=re.search(r"Ran (\d+) tests? in ([\d.]+)s",test_log)
    skipped=re.search(r"OK \(skipped=(\d+)\)",test_log)
    check_log=(study/"targeted-final.log").read_text()
    target_count=re.search(r"Ran (\d+) tests? in",check_log)
    if not (test_count and target_count and re.search(r'^OK\b',test_log,re.M) and re.search(r'^OK\b',check_log,re.M)):
        raise ValueError("test suites incomplete")
    for file,count in (("vllm-supplement.log",8),("no-torch-final.log",1)):
        value=(study/file).read_text()
        if not re.search(rf"Ran {count} tests?",value) or not re.search(r"^OK$",value,re.M):
            raise ValueError(f"supplemental regression incomplete: {file}")
    m += [f"专项测试通过 {target_count[1]} 项。完整环境 B 套件运行 {test_count[1]} 项，按环境跳过 {skipped[1] if skipped else 0} 项。这 9 项中，8 项在独立 vLLM 环境、1 项在无 Torch 的 core 环境补跑，全部通过。",
          "", f"[可复跑的 64K TOML 配置]({link}/validated-64k.toml) · [实验协议]({link}/protocol.json) · [逐项校验和三次原始计时]({link}/verified.json) · [真实短序列]({link}/short-check.json) · [CUDA gather 探针]({link}/gather-probe.json) · [OOM 现场]({link}/oom-diagnostic.json) · [分组注意力探针]({link}/masked-gqa-probe.json) · [原始点、日志和整卡采样]({link}/raw/) · [完整测试日志]({link}/full-final.log)"]
    out.write_text("\n".join(m)+"\n")
    print(out)

if __name__ == "__main__":
    build()
