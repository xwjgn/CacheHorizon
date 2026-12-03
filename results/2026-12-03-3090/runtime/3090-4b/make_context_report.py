"""Rebuild the 4B report from measured rows and both independent confirmations."""
from pathlib import Path
from statistics import median
import hashlib,json,subprocess,sys
out=Path(__file__).resolve().parent; root=out.parent.parent; repo=root/'repo'
subprocess.run([sys.executable,str(out/'summarize.py')],check=True,stdout=subprocess.DEVNULL)
def read(file): return json.loads((out/file).read_text())
ss=read('short/verification.json'); meta=read('checkpoint-manifest.json'); study=read('summary.json'); br=read('native-bracket.json'); ext=read('extended-capacity.json')
expected={'native_1','native_2','B1','B2','B3','B2_reuse','native_whole','native_whole_repeat'}
assert set(ss['methods'])==expected
rows=study['rows']; statuses=study['per_length_checks']
def fmt(value,digits=2):
    return f'{value:.{digits}f}'
def minmax(v,d):
    return f"{v['median']:.{d}f} [{v['min']:.{d}f}, {v['max']:.{d}f}]"
w=ss['methods']['native_whole']; cross=w['teacher_forced_logits']; p=ss['point'];layers=len(ss['methods']['B3']['kv']); count=ss['methods']['B3']['kv_bytes_checked']; src=ss['provenance']
lines=['# RTX 3090 上真实 Qwen3-4B 的输入容量与延迟','',
    '## 模型、输入与预算','',
    f"模型与 tokenizer 均为 `{meta['model']}` 的固定 revision `{meta['revision']}`。11 个文件使用 Hugging Face 官方 Git blob 或 LFS SHA 校验，三片权重合计 8,044,982,000 字节。所有点均在一张 RTX 3090 上独占运行，BF16、SDPA efficient（固定单一后端）、batch 1、20 GiB PyTorch allocator 上限、greedy 固定生成 32 个 token。每个性能点使用新的进程，进程内先做 64-token 短热身，再在相同长输入上运行三次；容量点运行一次并另用新进程确认各方法的最高成功点。",
    '',f"语料由项目固定 Git 提交的 107 份文档或源文件组成，共 {src['total_file_tokens']:,} 个 token。各长度取完整 tokenizer 序列相应的前缀，seed 为 0。整份语料 SHA-256 为 `{src['source_sha256']}`。工作点 JSON 还记录实际 token ID 的 SHA-256。长工作点分块 2048、KV 块 1024，B3 在 36 层中固定常驻 9 层（spread:9）。该点的布局固定，未根据此表调整。",
    '','## 短序列正确性','',
    f"原生两次、B1、B2、B3 和 B2 释放后复用，在同一个 2,053-token 输入、512 分块、256-token KV 块和 32-token 输出上通过。逐步完整词表 logits 在同一 teacher-forced 序列上逐位相同，各组的自由生成也逐 token 相同。全部 {layers} 层最终 K/V 的 {count:,} 字节均与原生对齐，分层组还与各层进入缓存时的独立副本逐字节对齐。短测的 B3 使用 7 个常驻层。",
    '',f"原生整段与 512 分块的最大绝对 logit 差为 {cross['max_abs']:.7f}，平均为 {cross['mean_abs']:.8f}，预定上限分别为 0.5 和 0.02，因此跨分块验收未通过。两条路径生成的 32 个 token 一致，两次原生整段自身的 logits、输出、KV 均逐位一致。比较采用相同的 teacher-forced token 序列。",
    '','## 同长度性能','',
    '表中时间为三次正式运行的中位数 [最小值, 最大值]。TTFT 和 E2E 用秒，TPOT 为首个输出后的 31 个 token 的平均时间，单位毫秒。显存为每组 PyTorch 峰值中的最大值。失败点没有延迟数值。','',
    '|输入|方法|结果|TTFT (s)|TPOT (ms)|E2E (s)|allocated / reserved (GiB)|','|---:|---|---|---:|---:|---:|---:|']
for k in (32,64):
    for m in ('native','offloaded','B2','B3'):
        r=rows[f'{k}k-{m}']
        if r['outcome']!='ok': lines.append(f"|{k}K|{m}|{r['outcome']}|—|—|—|—|");continue
        assert r['actual_new_tokens']==[32]*r['repeats'] and r['repeats']==3
        t={key:value*1000 for key,value in r['tpot_seconds'].items()}
        lines.append(f"|{k}K|{m}|ok|{minmax(r['ttft_seconds'],2)}|{minmax(t,1)}|{minmax(r['e2e_seconds'],2)}|{r['peak_allocated_bytes']['max']/2**30:.2f} / {r['peak_reserved_bytes']['max']/2**30:.2f}|")
for k in (32,64):
    verdict=statuses[str(k)]
    assert verdict['same_prompt_hash']
    lines.extend(['',f"{k}K 的完整输出 SHA-256 判定为 `{verdict['full_output_sha256_status']}`，成功方法为 {', '.join(verdict['successful_methods'])}。"])
for kk in (32,64):
    ee=lambda method:rows[f'{kk}k-{method}']['e2e_seconds']['median']
    b3e=ee('B3'); hfe=ee('offloaded'); b2e=ee('B2')
    speed=f"{kk}K 时，固定 B3 配置的 E2E 中位数相对官方卸载降低 {(1-b3e/hfe)*100:.1f}%，相对 B2 降低 {(1-b3e/b2e)*100:.1f}%。"
    native=rows[f'{kk}k-native']
    if native['outcome']=='ok':
        speed+=f"与原生对比，B3 在这个工作点耗时增加 {(b3e/native['e2e_seconds']['median']-1)*100:.1f}%。"
    else: speed+="同长度固定分块的原生失败，该点没有相对原生的延迟倍数。"
    lines.extend(['',speed])

lines+=['','## 容量与复验','','K 表示 1024 个 token。本表固定 C=2048，B3 常驻 9 层，空白表示未测试；每个成功点均完成预填充及 32 个输出 token。60K 采用 C=512 的成功点与 192K 常驻 3 层的成功点分别见后文。','',
'|输入|原生|官方 CPU 卸载|B2|B3|输出哈希状态|','|---:|---|---|---|---|---|']
for k in sorted({r['k_tokens'] for r in rows.values()}):
    vals=[rows.get(f'{k}k-{m}',{}).get('outcome','—') for m in ('native','offloaded','B2','B3')]
    lines.append('|'+ '|'.join([f'{k}K',*vals,statuses.get(str(k),{}).get('full_output_sha256_status','—')])+'|')
lines.extend(['',f"原生在本次搜索中最高成功 {br['highest_tested_success_in_bracket_k']}K，独立复验结果为 `{br['independent_confirmation']}`。相邻的实测失败点是 {br['lowest_tested_failure_k']}K。区间精度为 4K，未遍历其中每个整数长度；不同的内存分配器设置和分块策略可改变边界。"])
for m,x in ext['confirmations'].items(): lines.extend(['',f"{m} 在原 5 GiB 保护网格内最高已完成 {x['highest_success_k']}K，独立新进程复验为 `{x['confirmation']}`；输入与完整输出 SHA-256 两次相同为 `{x['full_hashes_match']}`。"])
lines+=['','模型配置原生最大上下文 262,144。最高已验证长度仅覆盖本次实际输入与固定输出。上述性能及容量实验使用数据盘上的模型与语料，模式 B 卸载路径在 GPU 与 CPU 之间搬运 KV；这些数据不能量化 SSD 的贡献。容量点只有单试次或独立确认，跨容量点的吞吐数字不能用作同条件加速比。','',
'## 复跑与证据','','服务器工作目录为 `/root/rivermind-data/CacheHorizon`，Python 解释器为 `/opt/cachehorizon/envs/hf/bin/python`。按以下顺序调用；每个 GPU 工作点单独获取项目共用文件锁。首次执行会写入结果，续跑会跳过已原子保存且含 outcome 的点（包括 OOM）。中断的 .partial 不当作正式结果。若要有意重新测量一个已有失败点，应先手动归档对应输出；复验点另写 capacity-confirmation/。','',
'```bash','cd /root/rivermind-data/CacheHorizon/runtime/3090-4b','py=/opt/cachehorizon/envs/hf/bin/python','"$py" fetch_checkpoint.py','"$py" run_study.py','"$py" bracket_native.py','"$py" extended_capacity.py','"$py" recover_capacity.py','"$py" chunk_sensitivity.py','"$py" make_context_report.py','```','',
'依赖和程序在系统盘环境及数据盘 repo 中，核验模型、输入和所有原始测量保存在 [实验目录](../../runtime/3090-4b/)。按需从 [短序列验证](../../runtime/3090-4b/short/verification.json)、[逐点数据](../../runtime/3090-4b/points/)、[原生边界](../../runtime/3090-4b/native-bracket.json)、[高端容量门槛及复验](../../runtime/3090-4b/extended-capacity.json) 或 [模型 SHA 清单](../../runtime/3090-4b/checkpoint-manifest.json) 审计。']
sens=read('native-sensitivity.json')
recovery=read('capacity-recovery.json')
assert sens.get('confirmed') and recovery.get('complete') and all(q.get('confirmation')=='ok' and q.get('full_hashes_match') for q in ext['confirmations'].values())
notes=['## 原生预填充分块敏感性','',
       f"在固定 C=2048 的首个失败点继续改变 chunk，最高成功为 {sens['highest_observed_k']}K（C={sens['best_successful_chunk']}），独立复验输入与输出完整哈希一致。首个标准候选全部失败的网格点为 {sens['first_no_success_grid_k']}K。扫描间隔为 4K；在成功点首次发现可行分块后推进到更长输入，未采样的其它分块仍标为未测。",
       '','|输入|实际分块与结果|','|---:|---|']
for length, options in sens['tried'].items():
    notes.append(f"|{length}K|"+'；'.join(f"{c} {info['outcome']}" for c,info in options.items())+'|')
original=read('points/128k-offloaded.json')
retry=read(recovery['official_offloaded_128']['retry']['file']);diag=retry['observed']['memory_diagnostic']
notes+=['','## 主存保护与 192K 扩容','',
        f"官方卸载首次 128K 触发预定 5 GiB cgroup 物理余量保护，状态为 `{original['outcome']}`。实测总用量峰 {original['observed']['cgroup_peak_sample_bytes']/2**30:.2f} GiB，同时约 13.71 GiB inactive_file。内核在原试验与恢复试验均未新增 oom 或 oom_kill。这里的保护停止与 CUDA 或 Linux OOM 分别记录。",
        '',f"在同一 100 GiB 实例另存一次工作集诊断。以 inactive_file 的 75%、至多 8 GiB 作有限可回收额度，维持最低 7 GiB、快速增长时 10 GiB 的保护。结果为 `{retry['outcome']}`。进程 RSS 最高 {diag['maximum']['VmRSS']/2**30:.2f} GiB，shmem 最高 {diag['maximum']['shmem']/2**30:.2f} GiB；保守估算的最低余量 {diag['minimum']['estimated_available']/2**30:.2f} GiB。VmPin、VmLck 不是 CUDA 全部锁页的精确计量。逐样本证据位于 [工作集诊断](../../runtime/3090-4b/working-set-retry/)。"]
hfmax=ext['confirmations']['offloaded']['highest_success_k']
if retry['outcome']=='ok':
    conf=recovery['official_offloaded_128']['confirmation'];notes.append(f"独立确认状态为 `{conf['outcome']}`，输入及输出完整哈希匹配为 `{conf['input_and_output_match']}`。")
    if conf['input_and_output_match']: hfmax=128
if retry['outcome']!='ok':notes.append('两次官方 128K 尝试均未产出完整 32-token 结果，此轮没有官方 128K 或 192K 成功对照。')
best_b3=ext['confirmations']['B3']['highest_success_k']
for tag in ('fixed_9','variant_3'):
    item=recovery['b3_192'].get(tag)
    if not item: continue
    q=read(item['file']); text=f"192K B3（{q['point']['resident']}、C2048）的实测结果为 `{q['outcome']}`。"
    if q['runs']:
        t=q['runs'][0];text+=f"完整运行预填充与 32-token 输出，TTFT {t['ttft_seconds']:.2f} s、TPOT {t['tpot_seconds']:.4f} s、E2E {t['e2e_seconds']:.2f} s，CUDA allocated/reserved 峰值 {t['peak_allocated_bytes']/2**30:.2f}/{t['peak_reserved_bytes']/2**30:.2f} GiB。"
    notes.extend(['',text])
for tag in ('fixed_confirmation','variant_confirmation'):
    item=recovery['b3_192'].get(tag)
    if item:
        q=read(item['file']); notes.extend(['',f"192K 独立复验为 `{q['outcome']}`，输入和输出完整哈希匹配为 `{item['input_and_output_match']}`。"])
        if item['input_and_output_match']: best_b3=192
n=sens['highest_observed_k']; notes.extend(['',f"综合实测与独立确认，本次原生最高 {n}K，官方卸载最高 {hfmax}K，B3 最高 {best_b3}K。B3 与原生的网格已验证长度比为 {best_b3}/{n}={best_b3/n:.2f} 倍。该数值受 BF16、20 GiB allocator、固定 32 输出和这次候选布局约束，不代表精确的长度极限。在没有同条件原生参照的单一成功方法上，只能确认该路径可完整运行，与自身复验输出一致。"])
tree=read('run-source/SOURCE.json'); unmarked=[p.stem for p in sorted((out/'points').glob('*.json')) if not json.loads(p.read_text()).get('runner_source')]
notes+=['','## 测量源码','',f"后续点和独立确认使用的冻结源码为 `run-source/`，文件 SHA 清单聚合摘要为 `{tree['tree_sha256']}`。冻结前由活跃工作树启动的点为 {', '.join(unmarked)}；短序列验证也由当时的工作树启动。本次均未启用可选文件存储层或需求计量。",'']
pos=lines.index('## 复跑与证据')
lines[pos:pos]=notes

(repo/'docs/3090_CONTEXT.md').write_text('\n'.join(lines)+'\n')
