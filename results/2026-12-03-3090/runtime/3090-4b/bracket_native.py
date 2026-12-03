from pathlib import Path
import json,os,sys,subprocess,time
out=Path('/root/rivermind-data/CacheHorizon/runtime/3090-4b')
env={**os.environ,'OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'}
def call(k,check=False):
    label='capacity-confirmation' if check else 'points'
    result=out/label/f'{k}k-native.json'
    if not result.exists():
        done=subprocess.run(['flock','/tmp/cachehorizon-project-gpu.lock',sys.executable,str(out/'run_point.py'),str(k),'native','1',label],env=env)
        if done.returncode: raise RuntimeError(f'point {k}, code {done.returncode}')
    rc=json.loads(result.read_text())['outcome'];print(k,label,rc,flush=True);time.sleep(1);return rc
low,high=32,64
assert call(low)=='ok' and call(high)=='oom'
history=[low,high]
while high-low>4:
    k=((low+high)//2)//4*4
    outcome=call(k)
    if outcome=='ok': low=k
    elif outcome=='oom': high=k
    else: raise RuntimeError(f'non-OOM failure while refining: {k} {outcome}')
    history.append(k)
repeat=call(low,True)
(out/'native-bracket.json').write_text(json.dumps(dict(unit=1024,lowest_tested_failure_k=high,highest_tested_success_in_bracket_k=low,independent_confirmation=repeat,checked_k=history,scope='fixed 20 GiB/2048 prefill/32 decode, 4K grid bracket; not an exact all-integer maximum'),indent=2)+'\n')