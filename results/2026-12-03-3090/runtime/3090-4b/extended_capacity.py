from pathlib import Path
import datetime,json,subprocess,sys,time
out=Path('/root/rivermind-data/CacheHorizon/runtime/3090-4b')
def point(k,m,label='points'):
    f=out/label/f'{k}k-{m}.json'
    if not f.is_file():
        subprocess.run(['flock','/tmp/cachehorizon-project-gpu.lock',sys.executable,str(out/'run_point.py'),str(k),m,'1',label],check=True)
        time.sleep(1)
    return json.loads(f.read_text())
def reason(r, limit):
    duration=r['observed']['point_wall_seconds']
    cgroup_peak=r['observed']['cgroup_peak_sample_bytes']
    # A deliberately conservative envelope before allocating at the next rung.
    return {'eligible': duration*2.5<3400 and 1.5*cgroup_peak<limit-5*2**30,
            'estimate_192_seconds':duration*2.5,'cgroup_128_peak':cgroup_peak,
            'conservative_192_total_bytes':int(1.5*cgroup_peak),'cgroup_limit':limit}
while not (out/'points/128k-B3.json').is_file(): time.sleep(5)
# Existing B3 outputs live under the same conditions; extending the official control after them.
for k in (96,128): point(k,'offloaded')
a=point(128,'B3');b=point(128,'offloaded')
limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
status={'128k_gate':{'B3':a['outcome'],'offloaded':b['outcome']},'checks':{},'confirmations':{}}
if all(r['outcome']=='ok' for r in [a,b]):
    for m,r in [('B3',a),('offloaded',b)]:
        decision=reason(r,limit);status['checks'][m]=decision
        if decision['eligible']: point(192,m)
for m in ('B3','offloaded'):
    available=[]
    for k in (64,96,128,192):
        f=out/'points'/f'{k}k-{m}.json'
        if f.is_file() and json.loads(f.read_text())['outcome']=='ok':available.append(k)
    if available:
        k=max(available); r=point(k,m); confirm=point(k,m,'capacity-confirmation')
        match=confirm['outcome']=='ok' and confirm['provenance']['input_ids_sha256']==r['provenance']['input_ids_sha256'] and set(x['tokens_sha256'] for x in r['runs'])=={x['tokens_sha256'] for x in confirm['runs']}
        status['confirmations'][m]=dict(highest_success_k=k,confirmation=confirm['outcome'],full_hashes_match=match)
status['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(out/'extended-capacity.json').write_text(json.dumps(status,indent=2)+'\n');print(status,flush=True)