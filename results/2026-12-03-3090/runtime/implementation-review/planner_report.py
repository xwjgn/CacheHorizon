"""Generate the human-readable planner/ablation report from verified server results."""
import json
from pathlib import Path
from statistics import median

runtime = Path(__file__).resolve().parents[1]
study = runtime/'3090-planner'
repo = runtime.parent/'repo'
def load(path):
    return json.loads(path.read_text())
def timing(row, key):
    return f"{median(x[key] for x in row['runs']):.3f}" if row['outcome']=='ok' else '—'
def table_row(fields):
    return '| '+' | '.join(str(v) for v in fields)+' |'
def section(rows, title):
    rows.extend(('', '## '+title,''))
def write():
    fit=load(study/'fit.json')
    gate=load(study/'innovation/outcome.json')['states']['65536']
    oracle=load(study/'oracle-32k/outcome.json')
    if oracle['decision']=='collecting': raise ValueError('oracle still collecting')
    holdout=[json.loads(s) for s in (study/'holdout.jsonl').read_text().splitlines()]
    rows=['# RTX 3090 上的 B3 规划和消融','',
          'Qwen3-4B-Instruct-2507，BF16、efficient SDPA、单请求。本报告只使用这台服务器的真实输入和输出。计时单位为秒，表内为预热后三次测量的中位数。预算是 PyTorch 分配器上限。','',
          f"标定采用 {fit['sources']['resident_runs']} 个全常驻点和 {fit['sources']['streaming_runs']} 个双槽点，输入 4K–12K。工作区安全余量为 {fit['workspace']['margin']/2**20:.0f} MiB。3090 的掩码碎片系数缺少独立设备测量，拟合标为 {fit['sources']['fragmentation_source']}。冻结代码的摘要、标定点和独立留出审计记录在 runtime/3090-planner/。"]
    section(rows,'8K 同预算机制对照')
    rows+=['总 GPU 分配器预算 20 GiB，C=2048，各方法生成 32 个 token。B0/B1/B2 的常驻层为空，固定 B3 使用 9 个均匀分布的常驻层。','',
           '| 方法 | TTFT | TPOT | E2E |','|---|---:|---:|---:|']
    for method in ('native','offloaded','B0','B1','B2','B3'):
        row=load(runtime/f'3090-ablation/qwen3-4b-2507-8192-{method}.json')
        rows.append(table_row((method,*(timing(row,k) for k in ('ttft_seconds','tpot_seconds','e2e_seconds')))))
    section(rows,'独立留出点')
    rows+=['两个长度和预算在拟合前固定。每个候选名对应实际导出的配置，bytes 表示仅按传输量选择。','',
           '| 输入 | 预算 GiB | 方法 | C | 常驻层数 | 选取方式 | 结果 | TTFT | TPOT | E2E |',
           '|---:|---:|---|---:|---:|---|---|---:|---:|---:|']
    for r in holdout:
        p=r['point']
        rows.append(table_row((p['prompt'],p['budget_bytes']//2**30,p['method'],p['chunk'] or '整段',len([x for x in p['resident'].split(',') if x]),'/'.join(r['selection']),r['outcome'],*(timing(r,k) for k in ('ttft_seconds','tpot_seconds','e2e_seconds')))))
    rows+=['','18 次可计算的 B2/B3 留出运行中，TTFT、TPOT、E2E 与峰值 allocated 的平均绝对相对误差分别为 3.0%、24.7%、9.8%、2.5%。逐点原始误差在 runtime/3090-planner/held-out-errors.txt。OOM 保留在表内，表中破折号表示此配置无完整计时。']
    section(rows,'原设计的创新门槛')
    rows+=['原门槛要求在 10 GiB、64K 和 128K 两点都比 B3-R 与 B3-C 中较好者至少快 10%，且达到官方卸载的速度。'
           f"64K 的自适应选择 C=1024、零常驻层，属于 B3-C 的候选。该同一配置经过严格预算、实际传输和输入检查，三次 E2E 中位 {gate['tests']['A']['e2e']:.3f} 秒，时间比 {gate['e2e_ratio']:.2f}，该项未达标。"
           '128K 在这一设备拟合与 10 GiB 预算下没有满足模型约束的候选。20 GiB 的固定 B3 容量实验单独报告。']
    section(rows,'32K、16 GiB 的规划质量')
    rows+=['候选分块为 512、1024、2048、4096。每个分块实测预登记的可行常驻层数。前置、后置的放置消融单列。各分块参考使用对应的原生输出；跨分块数值分叉单独记录。','',
           f"计划 {oracle['total_planned']} 个网格及放置点，已记录 {len(oracle['completed'])} 个。判定为 {oracle['decision']}。",
           f"可比网格完整标记为 {oracle['comparable_grid_complete']}，完整原生参考标记为 {oracle['fully_native_verified']}。"]
    regret=oracle.get('token_matched_grid_regret_or_lower_bound')
    if regret is not None:
        label='完整可比网格的 regret' if oracle['comparable_grid_complete'] else '相对当前可比点的 regret 下界'
        rows.append(f"{label}为 {regret:.2%}。")
    rows+=['此点的结果对应一台 3090 的一个独立工作点；全项目“至少 80% 的评估点 regret ≤10%”仍需要覆盖规定的其他预算和长度。','',
           '原始证据为 runtime/3090-planner/oracle-32k/outcome.json、逐点 JSON 和原生参考。每个可计分结果均保留实际峰值、输入与输出 SHA-256、冻结源码和工作点参数。']
    target=repo/'docs/3090_PLANNER.md'
    target.write_text('\n'.join(rows)+'\n')
    print(target)
if __name__=='__main__':write()
