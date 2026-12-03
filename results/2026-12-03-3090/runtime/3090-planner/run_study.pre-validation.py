"""3090-only B3 calibration and independent real-checkpoint holdouts. Resume completed point files."""
import datetime, fcntl, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path
root=Path('/root/rivermind-data/CacheHorizon'); repo= root / 'runtime/3090-4b/run-source'; out=Path(__file__).resolve().parent
sys.path.insert(0,str(repo/'src'))
from proj21_hf.planner import Calibration, evaluation_points
py='/opt/cachehorizon/envs/hf/bin/python'; bench=repo/'scripts/b3_bench.py'; four=root/'runtime/3090-4b'
rev='cdbee75f17c01a7cc42f958dc650907174af0554'
base=dict(model='qwen3-4b-2507',revision=rev,checkpoint=str(root/'models/Qwen3-4B-Instruct-2507'/rev),
          prompt_file=str(four/'prompt-source.txt'),dtype='bfloat16',device='cuda',attn='sdpa',
          sdpa_backend='efficient',block_tokens=1024,seed=0,warmup=True)
grid=[(4096,512),(4096,2048),(8192,512),(8192,2048),(8192,4096),(12288,1024),(12288,4096)]
holds=[(16384,10),(32768,16)]
protocol=dict(model=base,training=grid,training_methods=['B3-all36','B2'],training_output=8,training_budget_gib=20,
              validation=holds,holdout_output=32,holdout_repeats=3,candidates=[512,1024,2048,4096],
              holdout_methods=['adaptive E2E','adaptive TTFT','bytes-only','B2 C2048','native C2048','offloaded C2048'],
              scope='Prespecified subset of the full oracle grid; cannot establish global oracle proximity or project-wide GO.',
              fragmentation='No RTX 3090 fragmentation factor measured; do not transfer RTX 5060 Ti factor.',
              link='componentwise median across five RTX 3090 link runs per byte size')
def save(path,data):
    tmp=path.with_suffix('.writing');tmp.write_text(json.dumps(data,indent=1)+'\n');tmp.replace(path)
def jsonl(path,rows):
    tmp=path.with_suffix('.writing');tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows));tmp.replace(path)
def same(path,obj):
    if path.exists():
        if json.loads(path.read_text())!=json.loads(json.dumps(obj)): raise ValueError('existing study differs: '+str(path))
    else: save(path,obj)
same(out/'protocol.json',protocol)
gpu_lock=Path('/tmp/cachehorizon-project-gpu.lock')
def run(tag,config):
    path=out/(tag+'.json')
    if path.exists(): row=json.loads(path.read_text())
    else:
        tmp=path.with_suffix('.point.tmp')
        with gpu_lock.open('a') as lock,(out/(tag+'.log')).open('w') as log:
            fcntl.flock(lock,fcntl.LOCK_EX)
            done=subprocess.run([py,bench,'point','--point-json',json.dumps(config),'--output',tmp],cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=1800)
        if not tmp.is_file(): raise RuntimeError(f'{tag}: child exit {done.returncode}')
        row=json.loads(tmp.read_text());row['calibration_study']=dict(tag=tag,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        row['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
        save(path,row);tmp.unlink()
        time.sleep(0.5)
    print(tag,row['outcome'],str(row.get('error',''))[:90],flush=True)
    return row
while not (four/'checkpoint-manifest.json').exists(): time.sleep(5)
rows=[]
for prompt,chunk in grid:
    for method in ('B3','B2'):
        config=dict(base,method=method,prompt=prompt,chunk=chunk,new=8,repeats=1,budget_bytes=20*2**30,resident='spread:36' if method=='B3' else '',layer_events=True)
        rows.append(run(f'cal-{prompt}-{chunk}-{method}',config))
jsonl(out/'calibration.jsonl',rows)
assert all(r['outcome']=='ok' for r in rows),'Incomplete calibration'
links=[json.loads((root/f'runtime/3090-baseline/device/link-{i}.json').read_text()) for i in range(1,6)]
data=dict(env=links[0]['env'],link=[])
for i in range(len(links[0]['link'])):
    point={k:statistics.median(link['link'][i][k] for link in links) for k in links[0]['link'][i]}
    point['bytes']=int(point['bytes']); data['link'].append(point)
save(out/'link.json',data)
with (out/'fit.log').open('w') as log: subprocess.run([py,bench,'fit','--link',out/'link.json','--results',out/'calibration.jsonl','--output',out/'fit.json'],cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
fit=Calibration.from_dict(json.loads((out/'fit.json').read_text())); assert fit.sources['fragmentation_source']=='no_device_measurement'
held=[]
for prompt,budget in holds:
    selection={}
    for objective in ('e2e','ttft'):
        for p in evaluation_points(fit,prompt,32,budget*2**30,chunk_sizes=protocol['candidates'],objective=objective):
            labels=p.get('label','').split('+')
            keep=[objective if label=='adaptive' else 'bytes' for label in labels if label in ('bytes','adaptive')]
            if keep:
                key=(p['method'],p['chunk'],p['resident']); selection.setdefault(key,[]).extend(keep)
    for method in ('B2','native','offloaded'): selection[(method,2048,'')]=['fixed']
    same(out/f'selection-{prompt}-{budget}.json',[dict(method=k[0],chunk=k[1],resident=k[2],labels=sorted(set(v))) for k,v in selection.items()])
    for (method,chunk,resident),labels in selection.items():
        config=dict(base,method=method,prompt=prompt,new=32,repeats=3,budget_bytes=budget*2**30,chunk=chunk,resident=resident)
        tag=f'eval-{prompt}-{budget}-{method}-{chunk}-'+hashlib.sha256(resident.encode()).hexdigest()[:7]
        row=dict(run(tag,config),selection=sorted(set(labels)));held.append(row)
jsonl(out/'holdout.jsonl',held)
with (out/'held-out-errors.txt').open('w') as log:
 subprocess.run([py,bench,'check','--fit',out/'fit.json','--results',out/'holdout.jsonl'],cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
print('study complete',flush=True)
