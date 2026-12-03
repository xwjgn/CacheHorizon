import datetime,hashlib,json,statistics
from pathlib import Path
g=Path('/root/rivermind-data/CacheHorizon/runtime/3090-granularity')
repo=Path('/root/rivermind-data/CacheHorizon/repo')
def read(n): return json.loads((g/n).read_text())
def agg(seq):return {'median':statistics.median(seq),'min':min(seq),'max':max(seq),'values':seq}
rates=read('full-block-bandwidth.json')['rates_bytes_per_s']
def metric(r,bt):
  x=r['decode_step']; pre=r['counters_prefill']; total=r['counters_total']; ns=x['steps']; b=ns
  logical=(total.get('logical_h2d',total['copies_h2d'])-pre.get('logical_h2d',pre['copies_h2d']))/ns
  physical=(total['copies_h2d']-pre['copies_h2d'])/ns
  useful=r['layout']['traffic']; bw=rates[str(bt*4096)]
  lb=max(useful['h2d_decode']/ns/bw['h2d_bytes_per_s'],useful['d2h_decode']/ns/bw['d2h_bytes_per_s'])
  return dict(tpot_ms=r['tpot_seconds']*1000,ttft_s=r['ttft_seconds'],e2e_s=r['e2e_seconds'],submit_ms=x['submit_seconds']*1000,host_blocked_ms=x['blocked_seconds']*1000,host_wait_ms=x['wait_seconds']*1000,device_wait_ms=x['device_wait_seconds']*1000,stall_ms=x['stall_seconds']*1000,submit_fraction=x['submit_seconds']/r['tpot_seconds'],stall_fraction=x['stall_seconds']/r['tpot_seconds'],gate_submit_plus_stall=(x['submit_seconds']+x['stall_seconds'])/r['tpot_seconds'],gate_link_excess=r['tpot_seconds']/lb-1,optimistic_link_ms=lb*1000,physical_h2d_per_step=physical,logical_h2d_per_step=logical,h2d_saved_per_step=logical-physical,all_physical_copies_per_step=x['copies'],events_per_step=x['events'],h2d_bytes_per_step=(total['bytes_h2d']-pre['bytes_h2d'])/ns,d2h_bytes_per_step=(total['bytes_d2h']-pre['bytes_d2h'])/ns,peak_allocated_GiB=r['peak_allocated_bytes']/2**30,peak_reserved_GiB=r['peak_reserved_bytes']/2**30)
def point(name):
 d=read(name); assert d['outcome']=='ok' and len(d['runs'])==3
 vals=[metric(r,d['point']['block_tokens']) for r in d['runs']]
 return dict(file=name,point=d['point'],prompt_sha=d['provenance']['input_ids_sha256'],generation_sha=[v['tokens_sha256'] for v in d['runs']],values={k:agg([v[k] for v in vals]) for k in vals[0]})
def checked(left,right,skip):
 a,b=left['point'].copy(),right['point'].copy()
 for k in skip: a.pop(k,None);b.pop(k,None)
 assert a==b,(a,b)
 assert left['prompt_sha']==right['prompt_sha'] and len(set(left['generation_sha']+right['generation_sha']))==1
 x,y=left['values'],right['values']
 return dict(tpot_fraction_decrease=1-y['tpot_ms']['median']/x['tpot_ms']['median'],input_verified=True,generation_sha=left['generation_sha'][0],ranges_disjoint=y['tpot_ms']['max']<x['tpot_ms']['min'] or x['tpot_ms']['max']<y['tpot_ms']['min'],median_allocated_GiB_increase=y['peak_allocated_GiB']['median']-x['peak_allocated_GiB']['median'],median_d2h_bytes_equal=x['d2h_bytes_per_step']['median']==y['d2h_bytes_per_step']['median'],median_h2d_bytes_equal=x['h2d_bytes_per_step']['median']==y['h2d_bytes_per_step']['median'])
out=dict(at=datetime.datetime.now().astimezone().isoformat(),historical='historical-decision.json',by_prompt={},physical={},notes='All rows on this card: real Qwen3-4B-Instruct-2507, 20 GiB process budget, B2, C=2048, 32 generated, 31 measured decode intervals, warmup+three repeats, profile=true, no sharing across unrelated prior results. Physical experiment holds logical block size at 1024. Submit and device stall times overlap.')
for t in (16384,32768):
 n=[f'B2-T{t}-C2048-bt{bt}.json' for bt in (1024,4096)]
 if any(not (g/f).exists() or (g/f).stat().st_size==0 for f in n):continue
 a,b=map(point,n);out['by_prompt'][t]=dict(default1024=a,logical4096=b,comparison=checked(a,b,['block_tokens','coalesce_h2d']))
 print(t,[(z['values']['tpot_ms']['median'],z['values']['all_physical_copies_per_step']['median']) for z in (a,b)],out['by_prompt'][t]['comparison'])
n=['paired-control-B2-T16384-C2048-bt1024.json','span-B2-T16384-C2048-bt1024.json']
if (g/n[0]).is_file() and (g/n[0]).stat().st_size:
 a=point(n[0]);out['physical']['disabled']=a
 for key,name in [('layer_end','variants/layer-end-measured.json'),('bounded','streaming-span-B2-T16384-C2048-bt1024.json')]:
  if not (g/name).is_file() or not (g/name).stat().st_size:continue
  b=point(name);out['physical'][key]=dict(enabled=b,comparison=checked(a,b,['coalesce_h2d']))
  print(key,[(z['values']['tpot_ms']['median'],z['values']['physical_h2d_per_step']['median'],z['values']['ttft_s']['median']) for z in (a,b)],out['physical'][key]['comparison'])
out['code_sha256']={p:hashlib.sha256((repo/p).read_bytes()).hexdigest() for p in ['src/proj21_hf/layer_slots.py','src/proj21_hf/bench.py','src/proj21_core/allocator.py','scripts/b3_bench.py']}
out['variant_source_sha256']={'layer_end':hashlib.sha256((g/'variants/layer_slots_layer_end.py').read_bytes()).hexdigest(),'bounded':out['code_sha256']['src/proj21_hf/layer_slots.py']}
(g/'logical-and-physical.json').write_text(json.dumps(out,indent=2)+'\n')
