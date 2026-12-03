import datetime as dt
import json
import os
import subprocess
from pathlib import Path
g=Path('/root/rivermind-data/CacheHorizon/runtime/3090-granularity')
repo=Path('/root/rivermind-data/CacheHorizon/repo')
seed=json.loads((g/'protocol.json').read_text())['cases'][0]
env=dict(os.environ,PYTHONPATH=str(repo/'src'),PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1')
for coalesce,tag in ((True,'span'),(False,'paired-control')):
    point=dict(seed,coalesce_h2d=coalesce)
    path=g/f'{tag}-B2-T16384-C2048-bt1024.json'
    if path.exists() and path.stat().st_size:
        archived=json.loads(path.read_text())
        if archived['outcome']=='ok' and len(archived['runs'])==3:
            print('existing completed records:',path,flush=True)
            continue
    print('queued',tag,dt.datetime.now().astimezone().isoformat(),flush=True)
    with path.open('w') as f,(g/(tag+'-16k.log')).open('w') as log:
        subprocess.run(['flock','/tmp/cachehorizon-project-gpu.lock','/opt/cachehorizon/envs/hf/bin/python','scripts/b3_bench.py','point','--point-json',json.dumps(point)],cwd=repo,env=env,stdout=f,stderr=log,check=True)
    d=json.loads(path.read_text())
    assert d['outcome']=='ok' and len(d['runs'])==3,d.get('error')
    print('done',tag,[(x['tpot_seconds'],x['counters_total']) for x in d['runs']],flush=True)
