"""Test the design's 10 GiB innovation gate with registered early rejection on a counterexample."""
import datetime,fcntl,hashlib,json,os,statistics,subprocess,sys,time
from pathlib import Path
root=Path('/root/rivermind-data/CacheHorizon')
repo= root / 'runtime/3090-4b/run-source';sys.path.insert(0,str(repo/'src'))
from proj21_hf.planner import Calibration,decide
py=sys.executable
study=Path(__file__).resolve().parent
out=study/'innovation';out.mkdir(exist_ok=True)
def write(p,obj):
 t=p.with_suffix('.writing');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
protocol=dict(budget_gib=10,prompts=[65536,131072],new=32,repeats=3,required_improvement=0.10,
 goal='B3-A must beat the better of B3-R and B3-C by >=10% E2E at both lengths and not trail official offload. Default planner grid. Rejection is final for this fit if one point is infeasible, A OOMs, or any feasible predeclared comparator disproves the bound. The reduced rejection experiment cannot establish an oracle pass.',
 baselines='R: max fitting model count at C2048, tested if available; C: empty resident at every feasible candidate chunk (test A chunk first); O: official offload same chunk as A first.',
 lock='/tmp/cachehorizon-project-gpu.lock')
write(out/'protocol.json',protocol)
while not (study/'fit.json').exists():time.sleep(5)
fit=Calibration.from_dict(json.loads((study/'fit.json').read_text()))
common=json.loads((study/'protocol.json').read_text())['model']
def measure(length,method,chunk,resident):
 key='-'.join((str(length),method,str(chunk),hashlib.sha256(resident.encode()).hexdigest()[:8]))
 path=out/(key+'.json')
 if not path.exists():
  config=dict(common,method=method,prompt=length,new=32,chunk=chunk,resident=resident,budget_bytes=10*2**30,repeats=3)
  temp=path.with_suffix('.partial')
  with open(protocol['lock'],'a') as lock,(out/(key+'.log')).open('w') as log:
   fcntl.flock(lock,fcntl.LOCK_EX); subprocess.run([py,repo/'scripts/b3_bench.py','point','--point-json',json.dumps(config),'--output',temp],cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=3600,check=True)
  raw=json.loads(temp.read_text())
  raw['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
  temp.write_text(json.dumps(raw)+'\n'); temp.replace(path)
 r=json.loads(path.read_text())
 value=statistics.median(x['e2e_seconds'] for x in r['runs']) if r.get('outcome')=='ok' and len(r['runs'])==3 else None
 tokens=sorted({run['tokens_sha256'] for run in r.get('runs',[])})
 return dict(file=path.name,method=method,chunk=chunk,resident=resident,e2e=value,outcome=r['outcome'],
             input_sha256=r.get('provenance',{}).get('input_ids_sha256'),tokens_sha256=tokens)
states={}
for length in protocol['prompts']:
 item=states[str(length)]={'tests':{}}
 try:
  best,cs=decide(fit.geometry,length,32,fit.memory(10*2**30),fit.workspace,fit.compute,fit.link,last_token_apart=fit.last_token_apart)
 except ValueError as e:
  item.update(decision='rejected_no_feasible_plan',error=str(e));break
 def spec(c):return ','.join(map(str,c.resident))
 eligible=[c for c in cs if c.chunk==2048]
 A=measure(length,'B3',best.chunk,spec(best));item['tests']['A']=A
 if A['outcome']!='ok':
  item['decision']='rejected_adaptive_failed';break
 controls=[]
 if eligible: controls.append(('R','B3',2048,spec(eligible[0])))
 controls+=[('C-at-A','B3',best.chunk,''),('O-at-A','offloaded',best.chunk,'')]
 controls += [(f'C-{c.chunk}','B3',c.chunk,'') for c in cs if c.chunk!=best.chunk]
 for label,method,chunk,resident in controls:
  same=method=='B3' and chunk==best.chunk and resident==spec(best)
  ref=dict(A) if same else measure(length,method,chunk,resident)
  item['tests'][label]=ref
  if ref['e2e'] is None: continue
  if A['input_sha256'] != ref['input_sha256'] or not A['input_sha256']:
   raise ValueError('two gate measurements have different or missing input IDs')
  if A['tokens_sha256']!=ref['tokens_sha256'] or len(A['tokens_sha256'])!=1:
   item.update(decision='observed_token_divergence_without_native_attribution',comparator=label)
   break
  limit=1.0 if method=='offloaded' else 0.90
  if A['e2e']>limit*ref['e2e']:
   item.update(decision='rejected_by_comparator',comparator=label,identical_configuration=same,e2e_ratio=A['e2e']/ref['e2e']);break
 if 'decision' in item: break
 item['decision']='sampled_comparators_not_disproven'
write(out/'outcome.json',dict(states=states,requirement=protocol,global_oracle_measured=False,measured_at=datetime.datetime.now(datetime.timezone.utc).isoformat()))
print(json.dumps(states))
