"""Run fixed 4B study on the remote host, one fair GPU lock per work point."""
from pathlib import Path
import json,os,subprocess,sys,time
root=Path('/root/rivermind-data/CacheHorizon');out=root/'runtime/3090-4b';repo=root/'repo'; short=out/'short'
snap=root/'models/Qwen3-4B-Instruct-2507/cdbee75f17c01a7cc42f958dc650907174af0554'
env={**os.environ,'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','PYTHONPATH':str(repo/'src')}
lock=['flock','/tmp/cachehorizon-project-gpu.lock']
def locked(args,stream=None):
    print('waiting for GPU:',args[1:4],flush=True)
    done=subprocess.run([*lock,*args],cwd=repo,env=env,stdout=stream,stderr=subprocess.STDOUT)
    time.sleep(1)
    return done.returncode
def point(k,m,reps):
    rc=locked([sys.executable,str(out/'run_point.py'),str(k),m,str(reps)])
    result=out/'points'/f'{k}k-{m}.json'
    if rc or not result.is_file(): raise RuntimeError(f'incomplete point {k} {m}: {rc}')
    return json.loads(result.read_text()).get('outcome')
while not (out/'checkpoint-manifest.json').exists(): time.sleep(5)
if not (short/'verification.json').exists() or 'passes_same_path' not in json.loads((short/'verification.json').read_text()):
    with (short/'verification.log').open('w') as f:
        rc=locked([sys.executable,str(repo/'scripts/check_hf_checkpoint.py'),'--model-preset','qwen3-4b-2507','--checkpoint',str(snap),'--prompt-file',str(out/'prompt-source.txt'),'--out',str(short)],f)
    print('finished short, rc',rc,flush=True)
valid=json.loads((short/'verification.json').read_text());print('short flags',valid.get('passes_same_path'),valid.get('passes_whole_vs_chunk'),flush=True)
if 'passes_same_path' not in valid:raise RuntimeError('short evidence incomplete')
# Even an explicit numerical failure is reported instead of overwriting it;
# capacity and observed timings remain separately labelled.
for k in (32,64):
    for m in ('native','offloaded','B2','B3'):point(k,m,3)
# Bracket native capacity at the exact same chunk, memory and output rules.
for k in (96,):
    point(k,'native',1)
for k in (80,):
    point(k,'native',1)
p80=json.loads((out/'points/80k-native.json').read_text())['outcome']
bound=88 if p80=='ok' else 72
point(bound,'native',1)
for k in (96,128):point(k,'B3',1)
print('fixed study finished',flush=True)
