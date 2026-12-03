import hashlib, json, statistics,subprocess
from pathlib import Path
root=Path('/root/rivermind-data/CacheHorizon')
out=root/'runtime/3090-granularity'
hist=root/'repo/results/2026-12-02-b3-5060ti/r3/b3_granularity.jsonl'
read=lambda p:json.loads(p.read_text())
def describe(xs):
    return dict(median=statistics.median(xs),minimum=min(xs),maximum=max(xs),all=xs)
histrows={}
for row in (json.loads(line) for line in hist.read_text().splitlines()):
    r=row['runs'][0]; p=row['point']
    histrows[f"T{p['prompt']}-bt{p['block_tokens']}"]=dict(tpot_ms=r['tpot_seconds']*1000,copies=r['decode_step']['copies'],
      submit_ms=1000*r['decode_step']['submit_seconds'],stall_ms=1000*r['decode_step']['stall_seconds'],
      submit_plus_stall_over_tpot=(r['decode_step']['submit_seconds']+r['decode_step']['stall_seconds'])/r['tpot_seconds'])
history=dict(source=str(hist.relative_to(root/'repo')),source_sha256=hashlib.sha256(hist.read_bytes()).hexdigest(),rows=histrows,
 historical_precommit='docs/B3_JOINT_OPTIMIZATION.md §4.9 item 5: B2, T16K/32K, C2048, 1024 logical tokens/block. If submit+stall >10% TPOT OR TPOT >120% byte/link estimate, implement physical range consolidation for contiguous blocks before evaluation.',
 recorded_decision='§4.10 item 1 openly records a deviation. 4096 logical block measurements reduced TPOT by about 5% versus 1024 at 16K despite the gate being triggered; team optimized host metadata instead. Official evaluation retained 1024. §4.11 changed the mask-fragmentation memory margin only. No physical range coalescing implementation tested. Coarser logical blocks do not provide a mathematically strict gain ceiling for physical batching.',
 independent_p1='The separate P1 recovery scheduling EDF/deadline/bandwidth-budget NO-GO was 0/4 gate points on capacity recheck. This is not the B2 block-size experiment.')
(out/'historical-decision.json').write_text(json.dumps(history,indent=2)+'\n')
linkfile=out/'full-block-bandwidth.json'
if not linkfile.is_file(): raise SystemExit('Awaiting same-size link calibration')
rates=read(linkfile)['rates_bytes_per_s']
rows={}
def raw_fields(row,link):
    vals=[]
    for r in row['runs']:
        step=r['decode_step']; secs=r['tpot_seconds']; traffic=r['layout']['traffic']; reps=traffic['decode_steps']
        h=traffic['h2d_decode']/reps; d=traffic['d2h_decode']/reps
        # Independent-direction ideal wall time, useful (non-padding) bytes only.
        bound=max(h/link['h2d_bytes_per_s'],d/link['d2h_bytes_per_s'])
        vals.append(dict(tpot_ms=1000*secs,submit_ms=1000*step['submit_seconds'],stall_ms=1000*step['stall_seconds'],
            e2e_seconds=r['e2e_seconds'],ttft_seconds=r['ttft_seconds'],allocation_peak_GiB=r['peak_allocated_bytes']/2**30,reservation_peak_GiB=r['peak_reserved_bytes']/2**30,
            copy_count_per_decode_step=step['copies'],h2d_copies_per_step=step['copies_h2d'],d2h_copies_per_step=step['copies_d2h'],events_per_step=step['events'],mean_copy_bytes=step['mean_copy_bytes'],
            submit_ratio=step['submit_seconds']/secs,stall_ratio=step['stall_seconds']/secs,submit_plus_stall_ratio=(step['submit_seconds']+step['stall_seconds'])/secs,
            useful_h2d_bytes_per_step=h,useful_d2h_bytes_per_step=d,optimistic_link_ms=bound*1000,tpot_excess_over_link=secs/bound-1,
            serial_link_ms=(h/link['h2d_bytes_per_s']+d/link['d2h_bytes_per_s'])*1000))
    return {k:describe([v[k] for v in vals]) for k in vals[0]}
points=[]
for bt in (1024,4096):
    row=read(out/f'B2-T16384-C2048-bt{bt}.json')
    assert row['outcome']=='ok' and len(row['runs'])==3
    p=row['point'].copy(); p.pop('block_tokens'); points.append(p)
    key=str(bt)
    rows[key]=raw_fields(row,rates[str(bt*4096)])
    rows[key]['hashes']=[x['tokens_sha256'] for x in row['runs']]
    rows[key]['weights_bytes']=row['weights_bytes']
assert points[0]==points[1]
assert len(set(rows['1024']['hashes']+rows['4096']['hashes']))==1
a,b=rows['1024'],rows['4096']
release=dict(scope='Real Qwen3-4B-Instruct-2507 on one RTX 3090; B2 single request, 16,384 input, C2048, 32 generated: 31 decode intervals. Within-pair profile=true, 20 GiB budget, efficient SDPA, same prompt/hash and model/tokenizer revision. Medians of three warm runs, separate process per logical block size. No physical transfer coalescing, performance checked only at the measured point.',historical=history,effective_profile=points[0],link_microbench=rates,results=rows,
 tpot_drop_fraction=(a['tpot_ms']['median']-b['tpot_ms']['median'])/a['tpot_ms']['median'],throughput_inverse_tpot_relative_gain=a['tpot_ms']['median']/b['tpot_ms']['median']-1,
 original_first_gate_1024_median=a['submit_plus_stall_ratio']['median']>.1,original_second_gate_1024_median=a['tpot_excess_over_link']['median']>.2,
 link_method='Each 4 MiB or 16 MiB full block is 4096 BF16 KV bytes per token per layer. Useful decode H2D/D2H bytes divided by 31; lower-bound proxy is max(direction bytes divided by five-run isolated median bandwidth at corresponding full-block size). Tail blocks are smaller; actual queue/backends and bandwidth saturation vary. Submit and stall may overlap. The two historical trigger criteria are alternatives, not end-to-end speed thresholds.')
for bt,r in rows.items():
    print(bt,{k:round(r[k]['median'],4) for k in ['tpot_ms','submit_ms','stall_ms','copy_count_per_decode_step','submit_plus_stall_ratio','allocation_peak_GiB','reservation_peak_GiB','optimistic_link_ms','tpot_excess_over_link']})
print('relative_tpot_drop',release['tpot_drop_fraction'])
(out/'summary.json').write_text(json.dumps(release,indent=2)+'\n')
