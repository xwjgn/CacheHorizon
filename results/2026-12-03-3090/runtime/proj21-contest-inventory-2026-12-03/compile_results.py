"""Build the competition report from the server's completed experiments. Standard library only."""
from pathlib import Path
from statistics import median
from html import escape
from collections import Counter
import hashlib
import json
import os
import re

folder = Path(__file__).resolve().parent
project = folder.parents[1]
runtime, repo = project/"runtime", project/"repo"
nm = {
 "native":"Hugging Face Transformers 原生全显存动态键值缓存推理",
 "offloaded":"Hugging Face Transformers 官方按层主机内存卸载动态键值缓存推理",
 "B0":"单显存层槽同步加载、全量回写键值缓存推理",
 "B1":"单显存层槽同步加载、仅回写新增键值缓存推理",
 "B2":"双显存层槽预取下一层、异步增量回写键值缓存推理",
 "B3":"可配置层常驻显存、其余层双槽预取和异步增量回写的分块预填充推理",
}
vn={"native":"vLLM 原生显存前缀缓存服务","builtin":"vLLM 内置主机内存卸载与最近最少使用淘汰的前缀缓存服务",
    "tiered":"vLLM 真实复用优先的主机内存淘汰与磁盘区间存储三级前缀缓存服务"}
policy={"lru":"最近最少使用缓存替换","lfu":"最不经常使用缓存替换","arc":"自适应替换缓存"}
schedulers={"demand_first":"当前需求优先的恢复调度","fixed_window":"固定窗口提前预取的恢复调度",
            "edf":"最早截止时间优先的恢复调度","deadline":"感知截止时间与剩余恢复量的恢复调度",
            "deadline_bw":"同时考虑截止时间、读写带宽预算和预取让行的恢复调度"}
outcomes={"ok":"完成","oom":"显存不足","host_budget_guard":"主机物理内存余量保护停止",
          "host_working_set_guard":"主机工作集余量保护停止","host_memory_guard":"主机可用内存保护停止",
          "cpu_capacity_exhausted":"主机键值缓存池空间耗尽","error":"运行错误","timeout":"超时",
          "crash":"子进程退出","spill":"超出共享显存口径","skipped_host_memory":"因主机可用内存不足跳过"}
studies={"3090-4b":"真实模型容量、独立复验和分块敏感性","3090-ablation":"模型长度与单阶段机制消融",
 "3090-granularity":"逻辑块大小和物理拷贝合并对照","3090-planner":"设备标定、规划留出、局部网格和创新门槛",
 "3090-single-gather-2026-12-03":"直接写入最终键值张量的聚合及配对对照","3090-baseline":"真实小模型的同条件五方法对照",
 "literature-review-2026-12-03":"原聚合方式的显存边界补测"}
frozen_names = {"run-source","before","source","unverified-points","__pycache__"}
catalog = {}
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def relative(path):
    return str(path.relative_to(project))
def read(path):
    return json.loads(path.read_text(encoding="utf-8"))
def source(path):
    if isinstance(path,str):path=project/path
    k=relative(path)
    if k not in catalog:catalog[k]=sha(path)
    return k
def st(v):
    return outcomes.get(v,v or "未记录")
def fmt(v, digits=3):
    return "—" if v is None else f"{v:.{digits}f}"
def med(rows, key):
    xs=[row[key] for row in rows if row.get(key) is not None]
    return median(xs) if xs else None
def peak(rows,key):
    xs=[row[key] for row in rows if row.get(key) is not None]
    return max(xs)/(1<<30) if xs else None
def resident(p,runs):
    if runs and isinstance(runs[0].get("layout",{}).get("resident"),list):
        return len(runs[0]["layout"]["resident"])
    choice=p.get("resident","")
    if not choice:return 0
    if isinstance(choice,list):return len(choice)
    if ":" in choice:return int(choice.rsplit(":",1)[1])
    return len(str(choice).split(","))
def ispoint(a):
    return isinstance(a,dict) and isinstance(a.get("point"),dict) and a["point"].get("method") in nm and isinstance(a.get("runs"),list) and "outcome" in a
def decode_point(a,path,line=0,historical=False):
    p=a["point"]; status=a["outcome"]; runs=a["runs"]
    okruns=runs if status=="ok" else []
    mode=p["method"]; exp=path.relative_to(runtime).parts[0] if not historical else ""
    parts=path.relative_to(project).parts
    new=p.get("new")
    tt, tp, end = [med(okruns,k) for k in ("ttft_seconds","tpot_seconds","e2e_seconds")]
    tok = med(okruns,"generated_tokens_per_s")
    if tok is None and end and new:tok=median(new/v["e2e_seconds"] for v in okruns)
    sources=list(sorted({r.get("tokens_sha256") for r in okruns if r.get("tokens_sha256")}))
    mid=p.get("model",""); weights=a.get("provenance",{}).get("weights","")
    real=bool(p.get("checkpoint") or weights=="checkpoint")
    model={"qwen3-4b-2507":"Qwen3-4B-Instruct-2507","qwen3-0.6b":"Qwen3-0.6B","tiny":"微型模型","gpt-neo-125m":"GPT-Neo-125M"}.get(mid,mid)
    if historical or not real:model+=" 架构（随机权重）"
    stage=studies.get(exp,"GeForce RTX 5060 Ti 历史工作点")
    if exp=="3090-planner":
        if "oracle-32k" in parts:stage="32K 联合规划局部网格与逐分块原生参考"
        elif "innovation" in parts:stage="原自适应联合规划创新门槛"
        elif path.name.startswith("cal-"):stage="设备专用规划器标定"
        else:stage="预先留出的独立规划器工作点"
    suffix=""
    if p.get("single_gather"):suffix="，键和值直接写入最终连续张量"
    elif mode in ("B0","B1","B2","B3"):suffix="，先拼接缓存块再分别复制键和值"
    if path.name=="layer-end-measured.json":suffix+="，整层收齐后合并主机至显存拷贝"
    elif p.get("coalesce_h2d"):suffix+="，连续物理区间分段提前提交"
    return dict(study=stage,model=model,method=nm[mode]+suffix,method_id=mode,input=p.get("prompt"),
        new=new,chunk=p.get("chunk"),block=p.get("block_tokens"),resident_layers=resident(p,runs) if mode in ("B0","B1","B2","B3") else None,
        placement=p.get("resident") or "",budget_gib=p.get("budget_bytes")/(1<<30) if p.get("budget_bytes") else None,
        repeats=len(runs),status=st(status),status_code=status,first_s=tt,next_ms=tp*1000 if tp is not None else None,
        total_s=end,tokens_s=tok,peak_alloc_gib=peak(okruns,"peak_allocated_bytes"),peak_reserved_gib=peak(okruns,"peak_reserved_bytes"),
        hash=sources,source=source(path),line=line, label=p.get("label",""),error=a.get("error"),
        reported_runs=[{k:r.get(k) for k in ("e2e_seconds","ttft_seconds","tpot_seconds","tokens_sha256","generated_token_ids")} for r in runs])
def ledger():
    gpu=[];old=[]
    for exp in studies:
        root=runtime/exp
        for path in sorted(root.rglob("*.json")):
            if frozen_names.intersection(path.relative_to(root).parts) or path.stat().st_size>25_000_000:continue
            a=read(path)
            if ispoint(a):gpu.append(decode_point(a,path))
        if exp=="3090-baseline":
            path=root/"model/representative.jsonl"
            for i,line in enumerate(path.read_text().splitlines(),1):
                a=json.loads(line)
                if ispoint(a):gpu.append(decode_point(a,path,i))
    for path in sorted((repo/"results/2026-12-02-b3-5060ti").rglob("*.jsonl")):
        for i,line in enumerate(path.read_text().splitlines(),1):
            a=json.loads(line)
            if ispoint(a):old.append(decode_point(a,path,i,True))
    return gpu,old
def simulations():
    replay=[];sim=[]
    for path in sorted((repo/"results/2026-12-01-p1-policy-replay").glob("replay_*.json")):
        d=read(path)
        for row in d["runs"]:
            m=row["segments"]["test"];p=row["policy"];s=p.lower() if isinstance(p,str) else p["name"]
            replay.append(dict(trace=path.stem[-1],case=row["case"],policy=policy[s],capacities=row["capacities_in_logical_blocks"],
                 order=row["admit_order"],requests=m["requests"],blocks=m["blocks"],hit=m["reused"],fraction=m["prefix_reuse_ratio"],source=source(path)))
    for root in sorted((repo/"results").glob("2026-12-01-p1-*")):
        for path in sorted(root.rglob("*.json")):
            a=read(path)
            for row in a.get("results",[]) if isinstance(a,dict) else []:
                if not isinstance(row,dict) or not isinstance(row.get("scheduler"),dict):continue
                sched=row["scheduler"];m=row["metrics"]
                sim.append(dict(revised="kvcap" in root.name, study=str(path.relative_to(root)),point=row["working_point"],segment=row["segment"],
                  method=schedulers[sched["name"]],options={k:v for k,v in sched.items() if k!="name"},label=row.get("label"),requests=m["requests"],
                  p99_wait=m["recovery_wait_s"].get("p99"),p95_decode=m.get("tpot_token_p95_s"),goodput=m.get("slo_goodput_rps"),
                  tokens_s=m.get("output_throughput_tokens_per_s"),source=source(path)))
    return replay,sim
def read_src(rel):
    p=project/rel
    source(p)
    return read(p)
def esc(v):
    return escape(str(v),quote=True)
def area(tag,txt):
    return f"<{tag}>{esc(txt)}</{tag}>"
def link(rel, label="原始记录"):
    p=project/rel
    assert p.exists(), rel
    if p.is_file():source(p)
    return f'<a href="{esc(os.path.relpath(p,folder))}">{esc(label)}</a>'
def navlink(url, label):
    return f'<a href="{esc(url)}">{esc(label)}</a>'
def table(headers, rows, raw_cols=()):
    return '<div class="scroll"><table><thead><tr>'+''.join(area('th',h) for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join(f"<td>{str(val) if i in raw_cols else esc(val)}</td>" for i,val in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def textp(value):
    return area("p",value)
def detail(title,contents):
    return '<details><summary>'+esc(title)+'</summary>'+contents+'</details>'
def sec(name,title):
    return f'<h2 id="{name}">{esc(title)}</h2>'
def combined_links(pairs):
    return '<p class="sources">'+' · '.join(link(p,t) for p,t in pairs)+'</p>'

def make_report(gpu,old,replay,sim):
    official="https://os.xtnl.org.cn/#/core?TYPE=26OS_F"
    verified=read_src("runtime/3090-single-gather-2026-12-03/verified.json")
    point_by_path={a["source"]:a for a in gpu}
    def g(rel):return point_by_path["runtime/"+rel]
    sections=[]
    def append(*content):sections.extend(content)
    append(sec("goals","一　赛题要求与覆盖情况"),
           '<p>《面向AI推理负载的异构存储管理系统优化》，公开编号 proj21，命题日期 2026-01-31，记录标识 69ba533d82a886197d09f8ff。可在功能挑战题库按编号查询。'+navlink(official,"出题方公开题库")+'</p>')
    append(table(["正式任务","已经运行的方法与证据","实际边界"],[
        ["监控大语言模型键值缓存的访问模式，计算每块热度","记录逻辑块的读取、写入、访问步、释放和重分配，按层与键值头组维护带时间衰减的热度。在线计数与事件回放进行一致性验证。","密集注意力通常读取全部可见历史。现有测量不足以证明任意模型的各个头具有不同访存频率。"],
        ["依据热度在显存、主机内存和外存之间动态迁移","已运行显存层常驻、主机页池和文件区间换出，冷块回读并实际参与注意力计算。服务在显存逐出前缀后从外部恢复。","vLLM 的显存淘汰仍由上游管理。该版本公开状态不足以识别所有在途读取，自研显存热块主动改序保持关闭。"],
        ["为动态增长的键值缓存实现分配器，改善碎片并兼容现有优化","统一逻辑块、版本、引用和写时复制，配合显存层槽、主机大小类别页池、文件区间分配与回收。vLLM 通过外置插件复用分页块管理。","已测单层聚合的临时显存减半，并捕获真实碎片失败。跨正式负载的碎片率降低幅度与命中率改善尚缺系统对照。"],
        ["少量配置接入推理，降低迁移等待、提高吞吐和扩展单条上下文","Hugging Face Transformers 自定义缓存及 vLLM 外置连接器均已运行。真实模型最高完成 196,608 个输入与 32 个输出词元。","单请求、并发服务和仿真使用各自的工作负载与分母。官方标准测例成绩尚未取得。"]]))
    append(table(["题面列出的五项特征","进展与未测范围"],[
        ["识别按生成步、层和头的特有访问模式","实测密集分组查询注意力，另以 GPT-Neo-125M 核验六个全局层与六个局部层。底层仍保存完整历史。"],
        ["根据模型结构与输入特征自适应","按层数、键值头数、序列长度、块长和显存预算建模。已测不同输入长度与布局，跨不同任务类型的自适应仍待验证。"],
        ["透明集成主流框架","已验证 Hugging Face Transformers 和 vLLM。vLLM 安装包的 2,879 个 Python 源文件与发行清单匹配。题面举例的 TensorRT-LLM 尚无本项目运行记录。"],
        ["用四个核心指标量化性能","已有显存需求命中、字节加权等待、最长实跑上下文，以及同条件的生成吞吐和服务吞吐。各方法全负载的命中与等待仍缺测。"],
        ["覆盖所列异构硬件组合及高速互联","主机为 AMD EPYC 7742，主卡为 NVIDIA GeForce RTX 3090，PCI Express 4.0 ×16。另有 NVIDIA GeForce RTX 5060 Ti 的独立历史实验。AMD 图形处理器、国产异构设备、NVLink 和 HCCS 均缺实机证据。"]]))
    append(table(["评分维度","权重","能提交的材料与缺口"],[
        ["性能提升","30%","四指标、同预算强基线、成功与失败记录。尚无官方标准测例成绩。"],
        ["系统开销","20%","迁移字节、等待、显存峰值、主机缓存池、文件和设备读。仍缺所有正式负载下处理器占用与监控启停开销的完整对照。"],
        ["通用性","20%","两个框架、两个真实 Qwen3 模型和一个混合窗口模型，另有独立旧显卡结果。国产硬件及其他互联待验证。"],
        ["创新性","15%","恢复调度、层常驻与预填充分块联合规划、聚合和块粒度均有消融。两个长输入点均较最强单因素基线快 10% 的项目门槛尚未达到。"],
        ["工程质量","15%","源码、依赖锁、脚本、失败注入、原始数据、校验和及演示视频已有归档。正式提交与评分以赛方记录为准。"]]))
    append(combined_links([("repo/docs/IMPLEMENTATION_STATUS.md","服务器验收总表"),("repo/DEVELOPMENT.md","项目工程规范"),("runtime/implementation-review/demo/CacheHorizon-3090.webm","服务器演示视频")]))
    append(sec("metrics","二　四项核心指标"),
        table(["核心指标","实测","分母与基线"],[
        ["键值缓存命中率","Qwen3-0.6B 三级缓存预填充 46.73%，逐词生成 47.34%。vLLM 共享前缀服务为 1,008 / 4,197，约 24.02%。","前者按需求到达时显存已就绪的历史键值字节计数。后者按共享前缀命中的输入词元计数。"],
        ["平均访问延迟","同一三级样本的需求就绪等待为 0.339 / 0.445 毫秒（预填充 / 逐词生成）。每层最后一块的平均等待为 0.437 / 0.858 毫秒。","第一组按层与历史词元加权。另一次 vLLM 冷恢复为 85.35 毫秒，只有一个样本。"],
        ["有效上下文长度扩展倍数","Qwen3-4B-Instruct-2507、20 GiB 分配器、32 个输出。原生全显存最高确认 61,440，官方主机卸载 98,304，自研三层常驻流式推理 196,608。","按各自已验证最高输入，自研对原生为 3.20 倍，对官方主机卸载为 2.00 倍。原生最高点预填充分块 512，自研最高点 2048。"],
        ["吞吐率提升幅度","固定九层常驻流式推理对官方主机卸载，32K 与 64K 生成吞吐分别提升约 47.6%、44.9%。vLLM 共享前缀负载的三级服务对原生吞吐下降约 3.28%。","单请求按 32 个输出除以端到端时间。并发服务用同一轮总输出除以服务墙钟时间。"]]))
    append(textp("1K 等于 1,024 个词元。GiB 和 MiB 使用二进制。预算为 PyTorch 分配器上限，整卡显存、主机内存与文件页缓存另外计量。"))
    append(sec("engine","三　环境和单条序列推理对照"),
           table(["项目","实际条件"],[["设备","单卡 NVIDIA GeForce RTX 3090，标称 24 GiB，驱动 580.119.02。AMD EPYC 7742，容器主存上限 100 GiB，PCI Express 4.0 ×16。"],
           ["长序列环境","Python 3.12.16、Hugging Face Transformers 5.24.1、PyTorch 2.9.1+cu128，系统盘 /opt/cachehorizon/envs/hf。"],
           ["服务环境","Python 3.12.16、vLLM 0.32.0+cu129、PyTorch 2.13.0+cu129、Hugging Face Transformers 5.19.0，系统盘 /opt/cachehorizon/envs/vllm。"],
           ["代码、模型、原始数据","数据盘 /root/rivermind-data/CacheHorizon 的 repo、models 和 runtime。4B 权重和分词器修订 cdbee75f17c01a7cc42f958dc650907174af0554。"]]),
           combined_links([("repo/environments/README.md","安装方法与版本"),("repo/environments/hf-cu128-linux-x86_64-py312.txt","长序列依赖锁"),("repo/environments/vllm-cu129-linux-x86_64-py312.txt","服务依赖锁")]))
    def perf(q):
        return [q["model"],q["input"],nm[q["method_id"]],q["chunk"] or "整段",q["resident_layers"] if q["resident_layers"] is not None else "—",
                q["repeats"] if q["status_code"]=="ok" else q["status"],fmt(q["first_s"]),fmt(q["next_ms"],1),fmt(q["total_s"]),fmt(q["tokens_s"])]
    heads=["模型","输入词元","方法全名","预填充分块","常驻显存层数","完成次数或终止原因","首词元秒","后续每词元毫秒","端到端秒","生成词元/秒"]
    tab=[q for q in gpu if q["source"].endswith("representative.jsonl")]
    tab+=sorted((q for q in gpu if "runtime/3090-ablation/" in q["source"]),key=lambda q:(q["model"],q["input"],list(nm).index(q["method_id"])))
    tab += [g(f"3090-4b/points/{n}k-{m}.json") for n in (32,64) for m in ("native","offloaded","B2","B3")]
    append(textp("同一输入内对比，20 GiB 预算、批量一、脑浮点 16 位精度、贪心生成 32 个词元。0.6B 的 8K 和 16K 扩展点各测一次。三次运行的配置按指标分别取中位数。"),table(heads,[perf(q) for q in tab]),
           textp("32K 时原生全显存推理 17.590 秒，九层常驻流式推理 23.344 秒。相对原生，后者延迟增加约 32.7%，生成吞吐下降约 24.65%。64K 原生显存不足，该处只比较成功方法。"))
    append(sec("capacity","四　长序列容量和联合规划"),
           table(["方法全名","已完成","边界与复验"],[
           [nm["native"],"固定预填充分块 2048 时 56K，允许调整分块时 60K（分块 512）。","两处均独立复验。64K 的 512、1024、2048、4096、8192、16384、32768 和整段共八种分块均显存不足。"],
           [nm["offloaded"],"96K 独立确认。","128K 两次由主机物理余量保护、主机工作集保护分别终止，未得到完整 32 词元。"],
           [nm["B2"],"20 GiB 的主性能表完成 64K。","这一组没有测出独立上限。"],
           [nm["B3"]+"（均匀常驻九层）","128K 完成并独立确认。","192K 显存不足。"],
           [nm["B3"]+"（均匀常驻三层）","192K 两次端到端为 444.16、441.78 秒，输入与输出摘要逐次相同。","同长度缺少成功的原生全显存输出。最高实测输入与模型的标称最大上下文分别记录。"]]),
           textp("192K 容量属于三层常驻的实测布局。其中键值缓存在显存与主机内存之间搬运。文件回读的贡献由独立的三级实验测量。"),
           combined_links([("repo/docs/3090_CONTEXT.md","容量和复验"),("repo/docs/3090_PLANNER.md","联合规划和网格")]))
    select={"bytes":"按所需传输字节联合选择","e2e":"按预计端到端耗时联合选择","ttft":"按预计首词元延迟联合选择","fixed":"固定配置对照"}
    hold=[];hf=runtime/"3090-planner/holdout.jsonl"
    for line in hf.read_text().splitlines():
        a=json.loads(line);q=decode_point(a,hf);p=a["point"];by=a.get("selection",[])
        if isinstance(by,str):by=by.split("/")
        if isinstance(by,dict):by=by.keys()
        hold.append([p["prompt"],fmt(q["budget_gib"],0),nm[p["method"]],"、".join(select.get(x,x) for x in by),p["chunk"],q["resident_layers"] if q["resident_layers"] is not None else "—",q["status"],fmt(q["first_s"]),fmt(q["total_s"])])
    append(table(["输入词元","预算 GiB","执行方法全名","选择依据","预填充分块","常驻层数","结果","首词元秒","端到端秒"],hold),
           textp("设备标定使用 7 个全常驻点和 7 个双槽点。32K、16 GiB 的独立工作点实跑 20 个候选。预计端到端时间最优的方案为 18.211 秒，实测网格最优为 17.834 秒，差 2.11%。这里按传输字节选择得到分块 4096、全部 36 层常驻。另有固定分块只调常驻层数、零常驻只调分块、前置常驻、后置常驻和均匀常驻等对照。"),
           textp("旧规划器在 64K、10 GiB 选到零常驻和分块 1024，与只调分块的方案重合，三次中位 74.936 秒。128K 在同一设备拟合与预算没有候选。两个长输入点都比最佳单因素对照快 10% 是项目内部门槛，目前未通过。"))
    append(sec("direct","五　10 GiB 下直接聚合缓存的全部十个实测点"))
    direct=[]
    for n,d in verified["points"].items():
        q=g(f"3090-single-gather-2026-12-03/raw/{n}.json")
        direct.append([q["input"],q["method"],q["chunk"],q["block"],q["resident_layers"],q["status"],q["repeats"],fmt(q["first_s"]),fmt(q["next_ms"],1),fmt(q["total_s"]),fmt(q["tokens_s"]),fmt(q["peak_reserved_gib"]),d["card_mib"]])
    append(table(["输入词元","方法全名","预填充分块","逻辑块词元","常驻层数","结果","完成次数","首词元秒","后续每词元毫秒","端到端秒","生成词元/秒","峰值预留 GiB","整卡峰值采样 MiB"],direct),
           textp("针对 1024 词元逻辑块，先拼接再复制、预填充分块 1024 耗时 75.126 秒。直接聚合、预填充分块 2048 耗时 70.154 秒。耗时下降 6.62%，同量输出的吞吐提升 7.09%。固定预填充分块 1024 时，单改聚合只减少 0.48% 耗时。64K 单层聚合临时显存实测从 512 降至 256 MiB。原版分块 2048 在扩展值缓存头时申请 480 MiB 失败，最大空闲块只有 360 MiB。"),
           textp("在 4096 词元逻辑块、2048 词元预填充分块下，先拼接再复制和直接聚合分别为 65.184、65.113 秒，只差 0.11%。13.33% 是同时换聚合、放大逻辑块和预填充分块后，相对 75.126 秒的组合耗时降幅。六个成功的 64K 配置均完成三次，32 个生成词元逐个相同，也与历史官方主机卸载结果相符。"),
           combined_links([("runtime/3090-single-gather-2026-12-03/verified.json","十个工作点及输出"),("runtime/3090-single-gather-2026-12-03/gather-probe.json","聚合显存实测"),("runtime/3090-single-gather-2026-12-03/validated-64k.toml","可复跑配置")]))
    append(sec("service","六　多请求前缀复用服务"))
    service_rows=[];slo_rows=[]
    for file,kernel in (("http-summary","默认推理内核"),("invariant-summary","官方批次不变推理内核")):
        rel=f"runtime/3090-mode-a/{file}.json"
        a=read_src(rel)
        for flow,flowname in (("shared","共享前缀"),("private","无共享前缀")):
            for mid,mname in vn.items():
                d=a["modes"][mid][flow]
                service_rows.append([kernel,flowname,mname,d["requests"],f'{d["cached_tokens"]:,} / {d["input_tokens"]:,}',
                                     fmt(d["throughput_median"],2),fmt(1000*d["ttft_p50_s"],2),fmt(1000*d["tpot_p50_s"],2),fmt(1000*d["ttft_p99_s"],2)])
                for v in d.get("posthoc_slo_sensitivity",[]):
                    trials=v["trials"]
                    good=median(t["tokens"]/t["elapsed_s"] for t in trials)
                    slo_rows.append([kernel,flowname,mname,round(v["ttft_limit_s"]*1000),round(v["tpot_limit_s"]*1000),
                                     v["accepted"],v["completed"],fmt(good,2)])
    append(textp("真实 Qwen3-0.6B。每种服务配置在共享、无共享各取十个请求，分别重复三轮。通过 HTTP 测量总生成吞吐，按单请求汇总首词元及后续词元时间。三组使用相同的 48 个显存块，上游卸载和自研三级使用相同的 48 MiB 主机预算，三级另配 256 MiB 文件区间。"),
           table(["内核","流量","方法全名","请求数","前缀命中/输入词元","生成词元/秒","首词元中位毫秒","后续每词元中位毫秒","首词元第99百分位毫秒"],service_rows),
           textp("默认内核在无共享流量中，两个卸载方法分别 30/30 个输出与原生一致。共享流量中，内置主存卸载为 28/30，自研三级为 27/30，原生自身也出现跨轮分叉。批次不变内核重跑 180 个请求，两个卸载方法各 60/60 与对应原生一致，三组的相同输入跨重复稳定。每格只有 30 个请求，首词元第99百分位在这些样本中等于最大值。匿名样本的磁盘回读为零。"),
           detail("各方法在事后指定的服务时延上限下的有效吞吐",table(["内核","流量","方法","首词元上限毫秒","后续每词元上限毫秒","达标请求","请求数","达标生成词元/秒"],slo_rows)),
           combined_links([("runtime/3090-mode-a/http-summary.json","默认内核全量服务结果"),("runtime/3090-mode-a/invariant-summary.json","批次不变内核服务结果")]))
    append(table(["缓存压力对照方法","立即共享命中词元","八个干扰请求之后命中词元"],[
        [vn["native"],80,0],["vLLM 自研真实复用优先的最近最少使用主机缓存淘汰，关闭磁盘",80,0],
        [vn["tiered"]+"，普通缓冲文件回读",80,80],[vn["tiered"]+"，受控驱逐操作系统文件页后冷读",80,80]]),
        textp("以上每个引擎运行 11 个请求，各输入 81 个词元，生成 4 个。四组输出逐请求一致。普通文件回读约 1.96 毫秒，受控冷读约 61.87 毫秒。另一次独立单样本从需求到显存就绪 85.35 毫秒。真实 4B 模型的三段自然输入上，原生与三级各生成 24 个词元，24/24 一致，三段命中数同为 0、80、0。"),
        combined_links([("runtime/3090-mode-a/smoke-summary.json","受压前缀复用"),("runtime/3090-mode-a/qwen4b-natural-summary.json","自然文本"),("runtime/3090-mode-a/timed-demand.json","单次冷恢复")]))
    append(sec("tiering","七　热度、三级主副本迁移、存储分配和正确性"))
    tierdata=read_src("runtime/3090-tiering/summary.json")
    def tiername(case):
        p=case.split("-");mid=next(x for x in p if x in nm); n=int(p[-1])
        if p[0]=="native":return nm["native"],n
        suffix="，显存与主机两级" if p[0]=="two" else "，显存、主机与文件三级"
        if "bg" in p:suffix+="，有界在途字节的后台文件读写"
        if "cold" in p:suffix+="，受控冷文件读回"
        if "meter" in p:suffix+="，需求就绪计量"
        if "span" in p:suffix+="，连续物理区间分段提前提交"
        return nm[mid]+suffix,n
    tierrows=[]
    for row in tierdata["cases"]:
        method,n=tiername(row["case"])
        compare=row.get("native_comparison") or {}
        tierrows.append([method,n,st(row["generation"]),fmt(row.get("cpu_peak")/(1<<20),4) if row.get("cpu_peak") is not None else "—",
                         "逐位一致" if compare.get("all_logits_bitwise_equal") else ("原生参考" if row['case'].startswith("native") else "—")])
    extra=read_src("runtime/3090-tiering/three-bg-span-B2-128.json")
    if extra["case"] not in {r["case"] for r in tierdata["cases"]}:
        name,n=tiername(extra["case"]);tierrows.append([name,n,st(extra["outcome"]),fmt(extra["cpu_physical_reservations"]["peak"]/(1<<20),4),
                                                        "逐位一致" if extra["native_comparison"]["all_logits_bitwise_equal"] else "查看原始记录"])
    append(textp("真实 Qwen3-0.6B，4 GiB 显存分配器、10 MiB 锁页主机键值缓存池，三级另配 48 MiB 文件区。预填充分块 32，逻辑块 16，生成 6 个词元。热度按逻辑步对最近性和累计访问次数进行指数衰减，再按自首次访问以来的衰减权重归一化。"),
           table(["方法全名","输入词元","结果","主机键值缓存峰值 MiB","生成及逐步模型输出比较"],tierrows),
           textp("三个三级方法均与同分块的原生推理逐步对上六个输出、共 911,616 个词表分值。对一个 64 KiB 缓存块，写前、文件、读回、主机暂存、注意力实际消费的数据摘要一致。受控冷读时文件驻留页从 16 降到 0，再回到 16，执行线程的设备读增加 65,536 字节。普通生成的文件读取可能由操作系统页缓存满足。"))
    meter=read_src("runtime/3090-tiering/three-meter-B3-128.json")["demand_meter"]["phases"]
    mrows=[]
    for k,title in (("prefill","预填充"),("decode","逐词生成")):
        d=meter[k];mrows.append([title,d["layer_updates"],d["gpu_hit_bytes"],d["demand_bytes"],fmt(d["gpu_hit_ratio"]*100,2)+"%",
            fmt(d["mean_wait_s_per_valid_byte"]*1000),fmt(d["mean_last_ready_wait_s_per_layer_update"]*1000),fmt(d["mean_host_update_return_s"]*1000)])
    append(table(["阶段","层更新次数","就绪字节","历史需求字节","显存需求命中率","按有效字节平均等待毫秒","按层末块平均等待毫秒","层缓存函数平均耗时毫秒"],mrows),
           combined_links([("repo/docs/3090_TIERING.md","三级实机方法说明"),("runtime/3090-tiering/summary.json","逐方法原始汇总"),("runtime/3090-tiering/three-bg-cold-B2-128.json","单块冷读证据"),("repo/docs/T1_T2_HOTNESS_TIERING.md","热度计算方法与正确性测试")]))
    short=[]
    for model,rel in (("Qwen3-0.6B","runtime/3090-numerics/native-paths.json"),("Qwen3-4B-Instruct-2507","runtime/3090-numerics/4b/native-paths.json")):
        v=read_src(rel)
        for label,o in v["results"].items():
            dtype,backend=label.split("/")
            short.append([model,{"bfloat16":"脑浮点16位","float32":"32位浮点"}[dtype],{"math":"数学参考缩放点积注意力","efficient":"内存高效缩放点积注意力"}[backend],
                          "原生整段预填充与原生每次512词元分块预填充",fmt(o["max_abs"],8),fmt(o["mean_abs"],8),str(o["argmax_equal_steps"])+"/32"])
    append(textp("两个真实 Qwen3 模型，同一 2,053 词元输入、相同预填充分块、相同后端下，原生重复、单槽增量回写、双槽预取、部分层常驻和双槽释放后复用均完成 32 步全词表输出与最终逐层缓存逐位比对。另对直接聚合与原生作了 2,053 输入、分块 2048、32 输出的同口径复查，36 层键和值逐字节相同。"),
           table(["模型","数据类型","注意力计算方法","同一原生模型的比较路径","最大绝对分值差","平均绝对分值差","最大分值词元一致步数"],short),
           textp("项目跨分块标准是最大绝对差不超过 0.5、平均绝对差不超过 0.02。两个真实模型的脑浮点 16 位内存高效注意力均未通过全部阈值，即使 32 个贪心输出相同。GPT-Neo-125M 的 309 输入、分块 73、8 输出跨过 256 词元局部窗口，原生与三个分层方法通过同路径校验。"),
           combined_links([("runtime/3090-window/verification.json","混合局部及全局注意力模型"),("runtime/3090-4b/short/verification.json","真实4B模型短序列"),("runtime/3090-single-gather-2026-12-03/short-check.json","直接聚合原生对照")]))
    mixed=read_src("runtime/3090-window/verification.json")
    append(table(["GPT-Neo-125M 同分块对照方法全名","输入 / 输出词元","逐步正确性结果","最终缓存与原生"],[
           [nm[k],"309 / 8","通过" if row["pass_same_path"] else "未通过",("原生参考" if k=="native" else ("一致" if row["kv_equal_native"] else "分叉"))]
           for k,row in mixed["methods"].items()]))
    append(sec("transfer","八　搬运粒度、硬件开销与故障边界"),
        table(["方法全名或对照","工况","实测结果"],[
        ["双显存层槽预取与异步增量回写，增大逻辑缓存块","20 GiB，真实4B，预填充分块2048，开启性能跟踪，逻辑块从1024增至4096","16K 后续每词元从194.812降至146.933毫秒（降低24.58%）。32K 从344.085降至264.732毫秒（降低23.06%）。峰值已分配显存各增加24 MiB。"],
        ["逐个逻辑块提交主机至显存拷贝","16K，固定逻辑块1024，同配置重新配对","后续每词元191.891毫秒，平均每步610.87次物理主机至显存拷贝。"],
        ["整层缓存块收齐后合并连续物理拷贝","同上","212.793毫秒，322.87次拷贝，延迟增加10.89%。"],
        ["每至多四个连续物理块提前合并提交","同上","183.741毫秒，322.87次拷贝，延迟降低4.25%。端到端10.608秒，逐块提交为10.873秒。"],
        ["冷文件定位读与操作系统块层记账","独立16 MiB文件","进程、容器和映射块设备均记到16 MiB实际读取。"],
        ["内存高效缩放点积注意力的分组查询直接输入","两种带显式因果掩码的预填充形状，查询头32、键值头8","先复制键值头的参照可运行。限定该后端时，两个直接分组输入调用都返回没有可用内核。"]]),
        combined_links([("runtime/3090-granularity/logical-and-physical.json","逻辑块和物理拷贝三次采样"),
                        ("runtime/3090-single-gather-2026-12-03/masked-gqa-probe.json","后端兼容探针"),("runtime/3090-tiering/cold-io.json","文件冷读和轮询")]))
    append(sec("simulation","九　缓存替换逻辑回放与恢复调度仿真"))
    samp=[x for x in replay if x["case"]=="sim_profile"]
    rep_rows=[[x['trace'],x['policy'],x['requests'],x['hit'],x['blocks'],fmt(100*x['fraction'],2)+"%"] for x in samp]
    append(textp("阿里云百炼匿名轨迹 A 有 43,058 个请求，轨迹 B 有 172,800 个。每条轨迹 24 组回放配置。以下为时间切分后的测试段，配置为显存、主机内存、磁盘分别 2,048、16,384、262,144 个逻辑块。"),
           table(["轨迹","缓存替换方法全名","测试段请求数","复用前缀块","总块数","前缀块复用率"],rep_rows),
           textp("恢复仿真比较当前需求优先、固定窗口提前预取、最早截止时间优先、感知截止时间与剩余恢复量，以及同时考虑截止时间和带宽预算的五类调度方法。下表使用修正动态键值缓存增长和重算抢占后的测试结果。百分比为恢复等待第99百分位相对同点最强基线的变化，正值表示等待增加。仿真的硬件与带宽参数为假设值。"),
           table(["测试段压力点","最早截止时间优先的第99百分位恢复等待（秒）","感知截止时间与剩余恢复量","截止时间、读写带宽与预取预算联合调度"],[
            ["轨迹A，磁盘3 GB/s","0.556","+2.0%","+10.3%"],["轨迹A，磁盘1.5 GB/s","1.241","+2.6%","+21.7%"],
            ["轨迹B，磁盘3 GB/s","0.113","+1.6%","+2.5%"],["轨迹B，磁盘1.5 GB/s","1.963","+3.1%","+41.4%"]]),
           textp("两类自研恢复调度在修正后的门槛点都通过 0/4。早期未约束动态增长的仿真曾有一个点报告改善 11.8%，修正后为等待增加 3.1%。服务的生产恢复队列继续由 vLLM 上游调度。"),
           combined_links([("repo/docs/P1_KV_CAPACITY_RECHECK.md","修正后的最终判定"),("repo/docs/P1_RECOVERY_SCHEDULING_EVAL.md","第一轮及替换策略"),("repo/docs/P1_ROUND2_BANDWIDTH_BUDGET_EVAL.md","带宽预算与消融")]))
    matched=read_src("repo/results/2026-12-01-p1-kvcap/r2/test_A-ssd3.json")["results"]
    keep={"demand_first","fixed_window[window=256]","edf","deadline[hopeless_s=0.0]","deadline_bw[write_guard=inf,prefetch_yield=1.0,prefetch_budget=0.5]"}
    examples=[[schedulers[x["scheduler"]["name"]],fmt(x["metrics"]["recovery_wait_s"]["p99"]),x["metrics"]["requests"]]
              for x in matched if x["label"] in keep]
    assert len(examples)==5
    append(table(["同一轨迹A、3 GB/s仿真压力点的五种恢复调度","恢复等待第99百分位秒","测试段请求数"],examples))
    append(sec("historical","十　历史 GeForce RTX 5060 Ti 实验（单独归档）"),
           textp("Windows、PyTorch 2.8、Hugging Face Transformers 4.57.1，10 GiB 分配器上限。该组使用 Qwen3 4B 架构的随机权重。正式评估有 94 条配置记录，成功工作点预热后通常重复两次。下表将该卡与当前真实权重的 GeForce RTX 3090 分开。"),
           table(["方法全名","8K 端到端秒","16K 端到端秒","32K 端到端秒"],[
            ["按预计端到端时间联合选择预填充分块和显存常驻层数","5.44","14.33","44.38"],
            ["实测候选中最快的布局（含放置消融）","5.44","14.32","44.15"],
            ["零常驻层、仅调整预填充分块","6.61","14.67","45.61"],
            ["双显存层槽预取与异步增量回写，预填充分块固定2048","7.27","16.86","45.61"],
            [nm["native"]+"，各长度选较优分块","5.28","显存不足","显存不足"],
            [nm["offloaded"]+"，各长度选较优分块","8.66","18.66","未完成"]]),
           textp("后续独立容量阶梯中，原生全显存的最高成功输入为 10,240，官方主存卸载为 24,576，双显存层槽预取与异步增量回写为 57,344。按时间规划的 32K 评估点与这批最大长度阶梯属于不同实验。"),
           combined_links([("repo/results/2026-12-02-b3-5060ti/REPORT_r4.md","历史正式评估"),("repo/results/2026-12-02-b3-5060ti/r5/README.md","历史容量复验")]))
    append(sec("system","十一　设备标定、工程回归和交付边界"))
    dev=read_src("runtime/3090-baseline/device/summary.json")
    append(table(["每方向拷贝大小 KiB","主机到显存 GB/s","显存到主机 GB/s","双向同时传输合计 GB/s"],
                 [[d["bytes"]//1024,*[fmt(d[k]["median"],2) for k in ("h2d_decimal_GBps","d2h_decimal_GBps","duplex_decimal_GBps")]] for d in dev["bandwidth"]]))
    cx=read_src("runtime/3090-system-supplement/compute-link.json")
    directions={"H2D":"主机到显存","D2H":"显存到主机","duplex":"双方向同时传输"}
    rate_rows=[]
    for name in directions:
        for yn in (False,True):
            u=[x for x in cx["runs"] if x["direction"]==name and x["compute"]==yn]
            rate_rows.append([directions[name],"同时做矩阵乘法计算" if yn else "单独传输",len(u),fmt(med(u,"gbps"),2)])
    append(detail("计算与数据搬运重叠实测",table(["方向","方法","重复次数","有效带宽中位 GB/s"],rate_rows)))
    vol=read_src("runtime/3090-baseline/storage/volume.json")["medians"]
    title_map={"seq1m":"每次1 MiB顺序","rand64k":"每次64 KiB随机","rand4k":"每次4 KiB随机"}
    volrows=[]
    for prefix,title in title_map.items():
        rr,ww=vol[prefix+"_read"],vol[prefix+"_write"]
        volrows.append([title+"直接文件读写",fmt(rr["mib_s"],1),fmt(ww["mib_s_including_fdatasync"],1)])
    mix=read_src("runtime/3090-system-supplement/mixed-volume.json")["cases"]
    mixrows=[]
    for depth in sorted({x["depth"] for x in mix}):
        tests=[x for x in mix if x["depth"]==depth]
        mixrows.append([depth,len(tests),fmt(med(tests,"total_mib_s"),1),fmt(median(t["read"]["p95_us"] for t in tests),1),fmt(median(t["write"]["p95_us"] for t in tests),1)])
    append(detail("独立测试文件读写及混合输入输出",table(["方法","读 MiB/s","含最终同步的写 MiB/s"],volrows)+table(["混合读写最大并行深度","重复次数","总 MiB/s","读第95百分位微秒（取轮中位）","写第95百分位微秒（取轮中位）"],mixrows)))
    att=read_src("runtime/3090-baseline/attention/summary.json")["passes"]
    backendnames={"math":"PyTorch 数学参考缩放点积注意力","efficient":"PyTorch 内存高效缩放点积注意力","flash":"PyTorch FlashAttention 缩放点积注意力","cudnn":"NVIDIA cuDNN 缩放点积注意力"}
    shapes={"initial_prefill":"首次预填充","chunk_prefill":"含历史的分块预填充","decode":"单词元解码"}
    atrows=[]
    for key,vv in att.items():
        for case,o in vv.items():
            state=o.get("status",""); memory=o.get("temporary_min_median_max_bytes")
            atrows.append([backendnames[key],shapes[case],{"supported_pass":"可执行，误差检查通过","unsupported":"该形状无可用实现","unsupported_for_call":"该形状无可用实现"}.get(state,state),fmt(memory[1]/2**20,4) if memory else "—"])
    append(detail("四类注意力后端在三种形状下的能力实测",table(["计算方法全名","输入形状类别","结果","临时显存中位 MiB"],atrows)),
           textp("正式环境 B 回归收集 493 项，484 项当场通过。按运行环境跳过的 8 项在 vLLM 环境补跑，1 项在无 PyTorch 环境补跑，均通过。7 项直接聚合专项测试包含在总套件中。另有版本化源码、依赖锁、补丁重放与 SHA-256 校验，以及实机演示录像。材料只能证明这里列出的工作，尚无正式赛事验收分数。"),
           combined_links([("runtime/3090-single-gather-2026-12-03/full-final.log","完整回归"),("runtime/3090-single-gather-2026-12-03/vllm-supplement.log","服务环境补跑"),("runtime/3090-single-gather-2026-12-03/no-torch-final.log","无框架环境补跑")]))
    append(sec("appendix","十二　完整逐点清单"),
           textp(f"GeForce RTX 3090 标准单请求基准共 {len(gpu)} 条文件记录，其中 {sum(x['status_code']=='ok' for x in gpu)} 条完成。独立复验、标定和诊断均保留为各自记录，文件数不等同独立工作负载数。服务、真实三级实验和逐步数值校验已经在上文列出。历史 GeForce RTX 5060 Ti 共 {len(old)} 条逐点记录。标定和留出结果的汇总文件与已列单点重复的内容不重复计数。历史旧卡表保留各阶段原始状态，早期标定和诊断不作为正式评估的独立成绩。下列附表可展开并在页内筛选。"))
    labelnames={"grid":"规划候选网格","adaptive":"按预计耗时选择","bytes":"按搬运字节选择","placement-first":"前置常驻","placement-last":"后置常驻",
                "native":"原生对照","offloaded":"官方主存卸载对照"}
    def ledger_table(rows):
        hdr=["实验或来源批次","模型","执行方法全名","输入/生成词元","预填充分块","逻辑块长","常驻层数与放置","预算 GiB","完成次数","状态","首词元秒","后续每词元毫秒","端到端秒","生成词元/秒","已分配 / 已预留峰值 GiB","选择或备注","原始记录"]
        data=[]
        for q in rows:
            src=q["source"]
            n=q["resident_layers"]
            placement=q["placement"]
            if placement.startswith("spread:"):place="均匀分布"
            elif placement.startswith("first:"):place="靠前"
            elif placement.startswith("last:"):place="靠后"
            elif placement:place="层号 "+placement
            else:place=""
            stage=q["study"] if not src.startswith("repo/results/2026-12-02") else "独立历史批次 "+src.split("/")[-2]
            bits=[labelnames.get(s,s) for s in re.split(r"[+]",q["label"] or "") if s]
            data.append([stage,q["model"],q["method"],str(q["input"])+" / "+str(q["new"]),q["chunk"] or "整段",q["block"],"—" if n is None else str(n)+" "+place,
                         fmt(q["budget_gib"],1),q["repeats"],q["status"],fmt(q["first_s"]),fmt(q["next_ms"],2),fmt(q["total_s"]),fmt(q["tokens_s"]),
                         fmt(q["peak_alloc_gib"])+" / "+fmt(q["peak_reserved_gib"]),"、".join(bits) or "—",link(src,"原始记录"+(f" 第{q['line']}行" if q["line"] else ""))])
        return table(hdr,data,{16})
    append(detail(f"GeForce RTX 3090 全部 {len(gpu)} 条标准单请求基准记录",ledger_table(gpu)),
           detail(f"GeForce RTX 5060 Ti 全部 {len(old)} 条历史逐点基准（随机权重，独立口径）",ledger_table(old)))
    replay_rows=[]
    cases={"sim_profile":"模拟器默认的三级容量","v4_capacity":"小容量三级","single_tier":"单层缓存","admit_order":"准入顺序消融"}
    for x in replay:
        cap=x["capacities"]
        replay_rows.append([x["trace"],cases[x["case"]],x["policy"],"从后缀开始准入" if x["order"]=="suffix_first" else "按前缀顺序准入",
                            "/".join(str(cap.get(k,0)) for k in ("gpu_model","cpu_model","ssd_model")),x["requests"],x["hit"],x["blocks"],fmt(x["fraction"]*100,3)+"%",link(x["source"])])
    append(detail(f"匿名逻辑回放全部 {len(replay)} 组测试段结果",table(["轨迹","容量/顺序实验","缓存替换方法全名","准入顺序","显存/主机/磁盘逻辑块","请求数","复用块","总块","复用率","来源"],replay_rows,{9})))
    simlabels={"ablation:deadline_bw+prefetch_yield=0.5":"消融：预取提前让行阈值0.5","ablation:deadline_bw+write_guard=1.0":"消融：写入保护阈值1.0",
               "bound:deadline+free_writes+unlimited_staging":"上界：截止时间调度、写入零成本、暂存无限","bound:free_writes":"上界：写入零成本",
               "bound:free_writes+unlimited_staging":"上界：写入零成本、暂存无限","bound:instant_io":"上界：输入输出瞬时完成","bound:no_write_cap":"上界：取消写入上限","bound:unlimited_staging":"上界：暂存无限"}
    simparameter={"hopeless_s":"放弃无望请求的时间阈值（秒）","horizon_s":"预取时间范围（秒）","prefetch_budget":"预取预算比例","prefetch_yield":"预取让行阈值",
                  "window":"固定窗口大小","write_guard":"写回保护阈值","writes":"写回调度"}
    for revised in (True,False):
        batch=[x for x in sim if x["revised"]==revised];data=[]
        for x in batch:
            note=simlabels.get(x["label"],"")
            params="，".join(simparameter[k]+"="+str(v) for k,v in x["options"].items() if v is not None)
            data.append([x["point"],{"test":"测试","tune":"调参","warmup":"预热"}.get(x["segment"],x["segment"]),x["method"],note or "常规配置",params or "默认",
                         x["requests"],fmt(x["p99_wait"]),fmt(x["p95_decode"]*1000,2) if x["p95_decode"] is not None else "—",
                         fmt(x["goodput"]),fmt(x["tokens_s"]),link(x["source"])])
        title="加入逐步容量与重算抢占后的仿真" if revised else "早期仿真，保留历史结果"
        append(detail(f"{title}，全部 {len(data)} 条调参、测试、诊断及上界记录",table(["预设工作点","记录段","恢复调度方法全名","附加对照","参数","请求数","恢复等待第99百分位（秒）","每词元第95百分位（毫秒）","服务目标达标请求/秒","窗口实际生成词元/秒","原始记录"],data,{10})))
    append(textp("完整输入摘要、逐次输出哈希、工作点配置与错误原因保存在所引服务器原始记录。汇编日期为 2026-12-03。本清单从已完成实验重算，未新增模型计时。"))
    return "".join(sections)

def main():
    gpu,old=ledger()
    replay,sim=simulations()
    verify=read_src("runtime/3090-single-gather-2026-12-03/verified.json")
    for name,v in verify["points"].items():
        [q]=[p for p in gpu if p["source"]==f"runtime/3090-single-gather-2026-12-03/raw/{name}.json"]
        assert q["status_code"]==v["outcome"] and q["repeats"]==v["completed_requests"]
        if q["status_code"]=="ok":
            assert abs(q["total_s"]-v["e2e_seconds"])<1e-8 and v["output_sha256"] in q["hash"]
    assert len(replay)==48 and {r["method"] for r in sim}==set(schedulers.values())
    assert {p["method_id"] for p in gpu}==set(nm) and len(gpu)==114
    for v in gpu+old:
        if v["status_code"]!="ok":assert v["total_s"] is None
    body=make_report(gpu,old,replay,sim)
    style="""body{margin:0;color:#17282e;background:#f8faf9;font:16px/1.65 "Microsoft YaHei","PingFang SC","Noto Sans CJK SC",sans-serif}main{max-width:1400px;margin:auto;padding:2rem clamp(14px,4vw,60px) 5rem;background:white}h1{font-size:clamp(25px,3.2vw,40px);line-height:1.25}h2{font-size:23px;border-bottom:2px solid #217b74;margin:2.1em 0 .65em;padding-bottom:.3em;color:#163d43}a{color:#12685e}td,th{padding:8px 10px;vertical-align:top;text-align:left;border-bottom:1px solid #d8e2e2}th{background:#eaf2f1;white-space:normal}table{border-collapse:collapse;width:100%;font-size:.91rem}tbody tr:nth-child(even){background:#f7f9f9}.scroll{overflow-x:auto;margin-bottom:1rem}.sources{font-size:.87em}details{margin:.9em 0}summary{cursor:pointer;font-weight:650;color:#185c5b}nav{display:flex;flex-wrap:wrap;gap:.4rem 1.1rem}label{margin:1.2rem 0;display:block}input{font:inherit;padding:3px 7px;border:1px solid #869da0}@media print{main{padding:0}.scroll{overflow:visible}thead{display:table-header-group}label,nav{display:none}td,th{padding:3px;font-size:9pt}}"""
    nav_items=[("goals","赛题要求"),("metrics","四项指标"),("engine","各方法性能"),("capacity","容量与规划"),("direct","直接聚合"),("service","并发服务"),("tiering","三级与正确性"),("transfer","数据搬运"),("simulation","轨迹与仿真"),("historical","历史显卡"),("system","设备和回归"),("appendix","全部逐点记录")]
    nav="<nav>"+"".join(f'<a href="#{key}">{label}</a>' for key,label in nav_items)+"</nav>"
    script="""const box=document.querySelector('input');box.addEventListener('input',()=>{const text=box.value.trim().toLowerCase();for(const row of document.querySelectorAll('tbody tr')){row.hidden=Boolean(text)&&!row.textContent.toLowerCase().includes(text)}for(const section of document.querySelectorAll('details')){if(text&&section.querySelector('tbody tr:not([hidden])'))section.open=true}})"""
    title="CacheHorizon 第21题要求与全部已跑方法结果"
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>'+title+'</title><style>'+style+'</style><main>'+area("h1",title)+textp("截至 2026-12-03。服务器正式工作点、正确性参考、逻辑回放和历史实验均可逐项复核。")+nav+'<label>筛选表格　<input type="search" placeholder="方法、模型、长度或失败原因"></label>'+body+'</main><script>'+script+'</script></html>'
    target=folder/"results.html"
    target.write_text(html,encoding="utf-8")
    catalogfile=folder/"evidence-index.json"
    catalogfile.write_text(json.dumps({"date":"2026-12-03","official_topic":{"url":"https://os.xtnl.org.cn/#/core?TYPE=26OS_F","id":"69ba533d82a886197d09f8ff","code":"proj21"},
        "counts":{"rtx3090_benchmark_records":len(gpu),"rtx3090_outcomes":dict(Counter(q["status_code"] for q in gpu)),"rtx5060ti_historical_records":len(old),
                  "replay_configurations":len(replay),"simulation_records":len(sim),"revised_simulations":sum(x["revised"] for x in sim)},
        "files_sha256":dict(sorted(catalog.items())),"report_sha256":sha(target)},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(target,target.stat().st_size,sha(target),len(catalog),"source files")
if __name__=="__main__":main()
