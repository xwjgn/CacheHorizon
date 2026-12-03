"""Run audited experiments from a frozen source tree, preserving unsuccessful technical attempts."""
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import time
import uuid

from point_evidence import validate, EvidenceError, source_digest

study = Path(__file__).resolve().parent
root = study.parents[1]
snapshot = root / 'runtime/3090-4b/run-source'
manifest = snapshot / 'SOURCE.json'
source_tag = str(manifest.relative_to(root))
tree = json.loads(manifest.read_text())['tree_sha256']
early = json.loads((study/'early-calibration-hashes.json').read_text())
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def check(row, config, allow_live=False):
    audit=validate(row,config,require_frozen=not allow_live,allow_live_calibration=allow_live)
    if audit['status'] not in ('ok','oom'):
        raise ValueError('inconclusive measurement: '+str(audit.get('reason')))
    return audit

def measured(path, config, *, timeout):
    if path.exists():
        allowed = path.parent == study and early.get(path.name) == sha(path)
        try:
            row=json.loads(path.read_text())
            check(row,config,allow_live=allowed)
            return row
        except (EvidenceError,KeyError,ValueError,TypeError,AssertionError) as e:
            print('Rejected cached record',path.name,type(e).__name__,str(e),flush=True)
            archive=path.parent/'unverified-points';archive.mkdir(exist_ok=True)
            path.rename(archive/(path.stem+'-'+uuid.uuid4().hex[:10]+'.json'))
    failures=[]
    for attempt in range(2):
        token=uuid.uuid4().hex[:12]
        partial=path.with_name('.'+path.name+'.'+token+'.partial')
        log=path.with_name(path.stem+'-'+token+'.log')
        try:
            with open('/tmp/cachehorizon-project-gpu.lock','a') as lock,log.open('x') as output:
                fcntl.flock(lock,fcntl.LOCK_EX)
                digest=source_digest()
                with tempfile.TemporaryFile(mode='w+t') as samples:
                    monitor=subprocess.Popen(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits','--loop-ms=500'],
                                             stdout=samples,stderr=subprocess.DEVNULL)
                    try:
                        subprocess.run([sys.executable,snapshot/'scripts/b3_bench.py','point','--point-json',json.dumps(config),
                                        '--output',partial],cwd=snapshot,env={**os.environ,'PYTHONPATH':str(snapshot/'src'),
                                        'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'},
                                       stdout=output,stderr=subprocess.STDOUT,timeout=timeout,check=True)
                    finally:
                        monitor.terminate()
                        try: monitor.wait(timeout=4)
                        except subprocess.TimeoutExpired:
                            monitor.kill();monitor.wait()
                    samples.seek(0)
                    used=[int(line.strip()) for line in samples if line.strip().isdigit()]
            row=json.loads(partial.read_text())
            row["observed"]=dict(card_used_sampled_peak_mib=max(used,default=None),card_samples=len(used),sampling="nvidia-smi, whole device every 500 ms; allocator cap checked separately")
            row.update(runner_source=source_tag, runner_source_sha256=digest,
                       completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            check(row,config)
        except (EvidenceError,subprocess.SubprocessError,OSError,KeyError,ValueError,TypeError,AssertionError) as e:
            failures.append(dict(log=log.name,type=type(e).__name__,error=str(e)))
            if partial.exists():
                archive=path.parent/'unverified-points';archive.mkdir(exist_ok=True)
                partial.rename(archive/(path.stem+'-'+token+'.json'))
            continue
        partial.write_text(json.dumps(row)+'\n')
        partial.replace(path)
        time.sleep(0.5)
        return row
    raise RuntimeError(f'{path.name} inconclusive after two attempts: {failures}')
