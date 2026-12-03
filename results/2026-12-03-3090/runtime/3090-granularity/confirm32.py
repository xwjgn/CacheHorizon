"""Paired logical block size experiment on the real 3090 Qwen3 4B checkpoint."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
import datetime as dt

base=Path('/root/rivermind-data/CacheHorizon')
out=base/'runtime/3090-granularity'
repo=base/'repo'
model_point=base/'runtime/3090-4b/points/32k-B2.json'
source=json.loads(model_point.read_text())
def stamp():return dt.datetime.now().astimezone().isoformat()
protocol=dict(start=stamp(),source_point=str(model_point),source_sha256=hashlib.sha256(model_point.read_bytes()).hexdigest(),
 device='RTX3090',purpose='Countercheck grouping proxy on 3090 using coarser logical blocks. Not testing physical coalescing or deadline scheduling.',controls=source['point'],cases=[],thresholds={'submit_plus_stall_over_tpot_greater_than':0.10,'or_measured_tpot_relative_to_byte_link_lower_bound_greater_than':1.20},notes='Confirmatory 32K run follows prespecified 10% and disjoint-range trigger at 16K (both conditions passed). Historical §4.9 used the same two alternative gates; submit and GPU stall may overlap and their sum is a gate, not distinct fractions of wall time. Profile enabled in both points. Results do not assert that physical transfer coalescing would yield the same benefit.')
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(repo/'src'),OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
for bt in (1024,4096):
    point=dict(source['point'],prompt=32768,new=32,chunk=2048,block_tokens=bt,repeats=3,profile=True,warmup=True)
    protocol['cases'].append(point)
(out/'protocol-32k.json').write_text(json.dumps(protocol,indent=2)+'\n')
for p in protocol['cases']:
    bt=p['block_tokens']
    rawfile=out/f'B2-T32768-C2048-bt{bt}.json'
    log=out/f'32k-bt{bt}.log'
    if rawfile.exists() and rawfile.stat().st_size:
        with rawfile.open() as f: prior=json.load(f)
        if prior.get('outcome')=='ok' and len(prior.get('runs',[]))==3:
            print('already complete',bt,flush=True);continue
    print('queue',bt,stamp(),flush=True)
    cmd=['flock','/tmp/cachehorizon-project-gpu.lock','/opt/cachehorizon/envs/hf/bin/python','scripts/b3_bench.py','point','--point-json',json.dumps(p)]
    with rawfile.open('w') as f,log.open('w') as err:
        subprocess.run(cmd,cwd=repo,env=env,stdout=f,stderr=err,check=True)
    d=json.loads(rawfile.read_text())
    if d['outcome']!='ok': raise RuntimeError(d.get('error',d['outcome']))
    assert len(d['runs'])==3
    print('done',bt,stamp(),[v['tpot_seconds'] for v in d['runs']],flush=True)
