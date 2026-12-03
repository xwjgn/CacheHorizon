"""Measure one complete prespecified grid, or stop on a strict 25% regret counterexample."""
from pathlib import Path
import fcntl, hashlib, json, os, statistics, subprocess, sys, time
out=Path(__file__).resolve().parent
study=out.parent
runtime=study.parent
snap=runtime/'3090-4b/run-source'
sys.path.insert(0,str(snap/'src'))
from proj21_hf.planner import Calibration,evaluation_points
def dump(path,x):
    temp=path.with_suffix('.writing')
    temp.write_text(json.dumps(x,indent=2)+'\n');temp.replace(path)
rules=dict(prompt=32768,new=32,budget_gib=16,chunks=[512,1024,2048,4096],repeats=3,
           grid='spread {0,L/4,L/2,3L/4,r_max}, only predicted feasible points',
           placement='measure first-r and last-r at the chosen C, keep separate from the spread-grid oracle',
           order='adaptive, resident-free at each C, other spread points, placement pairs',
           early_rejection='if adaptive OOM, or adaptive/any feasible candidate >1.25, the local gate is disproved; record lower bound, not full oracle',
           provenance='frozen 4B; require same input and within-config stable output plus exact scheduled bytes; report cross-chunk token divergence separately',
           scope='one preregistered 3090 validation budget and length. Other evaluation points do not inherit this regret.')
dump(out/'protocol.json',rules)
while not (study/'holdout.jsonl').exists():
    time.sleep(5)
fit=Calibration.from_dict(json.loads((study/'fit.json').read_text()))
config=json.loads((study/'protocol.json').read_text())['model']
planned=evaluation_points(fit,rules['prompt'],rules['new'],2**30*rules['budget_gib'],chunk_sizes=rules['chunks'])
points=[p for p in planned if p['method']=='B3' and ('grid' in p['label'].split('+') or p['label'].startswith('placement-'))]
points.sort(key=lambda p:(0 if 'adaptive' in p['label'].split('+') else 3 if 'placement-' in p['label'] else 1 if not p['resident'] else 2,p['chunk'] or rules['prompt'],p['resident']))
assert 'adaptive' in points[0]['label'].split('+')
seen=[]
for p in points:
    label=p['label']; chunk=p['chunk'];resident=p['resident']
    stem=f'eval-{rules["prompt"]}-{rules["budget_gib"]}-B3-{chunk}-'+hashlib.sha256(resident.encode()).hexdigest()[:7]
    measured=study/(stem+'.json')
    if not measured.is_file():measured=out/(stem+'.json')
    if not measured.is_file():
        runner=dict(config,method='B3',prompt=rules['prompt'],new=rules['new'],budget_bytes=rules['budget_gib']*2**30,
                    chunk=chunk,resident=resident,repeats=rules['repeats'])
        target=measured.with_suffix('.partial')
        with open('/tmp/cachehorizon-project-gpu.lock','a') as lock,measured.with_suffix('.log').open('w') as log:
            fcntl.flock(lock,fcntl.LOCK_EX)
            subprocess.run([sys.executable,snap/'scripts/b3_bench.py','point','--point-json',json.dumps(runner),'--output',target],
                           cwd=snap,env={**os.environ,'PYTHONPATH':str(snap/'src'),'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1'},
                           stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
        row=json.loads(target.read_text());row['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
        dump(measured,row);target.unlink();time.sleep(0.5)
    row=json.loads(measured.read_text());r=row['runs']
    value=statistics.median(x['e2e_seconds'] for x in r) if row['outcome']=='ok' and len(r)==rules['repeats'] else None
    hashes=sorted({x['tokens_sha256'] for x in r})
    if value is not None and len(hashes)!=1:raise ValueError(f'within-point token variation: {measured}')
    seen.append(dict(method=label,chunk=chunk,resident=resident,file=str(measured.relative_to(runtime)),outcome=row['outcome'],
                     input=row.get('provenance',{}).get('input_ids_sha256'),outputs=hashes,e2e_s=value))
    a=seen[0]
    if a['e2e_s'] is None:break
    if value is not None and seen[-1]['input']!=a['input']:raise ValueError('different input IDs')
    if 'grid' in label.split('+') and value is not None and hashes==a['outputs'] and a['e2e_s']/value>1.25:
        break
comparable=[s['e2e_s'] for s in seen if 'grid' in s['method'].split('+') and s['e2e_s'] is not None and s['outputs']==seen[0]['outputs']]
regret=seen[0]['e2e_s']/min(comparable)-1 if comparable else None
full=len(seen)==len(points)
dump(out/'outcome.json',dict(protocol=rules,total_planned=len(points),completed=seen,exhausted=full,
    token_matched_grid_regret_or_lower_bound=regret,all_successful_have_same_output=all(s['outputs']==seen[0]['outputs'] for s in seen if s['e2e_s'] is not None)))
print(len(seen),'of',len(points),'regret or lower bound',regret,flush=True)
