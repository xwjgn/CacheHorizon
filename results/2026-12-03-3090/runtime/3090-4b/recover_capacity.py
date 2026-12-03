from pathlib import Path
import json,subprocess,sys,time
out=Path('/root/rivermind-data/CacheHorizon/runtime/3090-4b')
def load(rel):return json.loads((out/rel).read_text())
def test(k,m,loc,resident=None):
    spec=[sys.executable,str(out/'run_point.py'),str(k),m,'1',loc]
    if resident is not None:spec.extend(['2048',str(resident)])
    file=f'{loc}/{k}k-{m}'+(f'-c2048-r{resident}' if resident is not None else '')+'.json'
    subprocess.run(['flock','/tmp/cachehorizon-project-gpu.lock',*spec],check=True);time.sleep(1)
    return file,load(file)
def matches(a,b):
    return a['outcome']==b['outcome']=='ok' and a['provenance']['input_ids_sha256']==b['provenance']['input_ids_sha256'] and {v['tokens_sha256'] for v in a['runs']}=={v['tokens_sha256'] for v in b['runs']}
record={'b3_192':{},'official_offloaded_128':{}}
def save():
    f=out/'capacity-recovery.json'; tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(record,indent=2)+'\n');tmp.replace(f)
b=load('points/128k-B3.json')
assert b['outcome']=='ok' and b['observed']['point_wall_seconds']*2.5<3400 and b['observed']['cgroup_peak_sample_bytes']*1.5 < b['observed']['cgroup_limit']-5*2**30
bf,br=test(192,'B3','points')
record['b3_192']['fixed_9']=dict(file=bf,outcome=br['outcome']);save()
of,orr=test(128,'offloaded','working-set-retry')
record['official_offloaded_128']['retry']=dict(file=of,outcome=orr['outcome']);save()
if br['outcome']=='ok': 
    cf,cr=test(192,'B3','capacity-confirmation');record['b3_192']['fixed_confirmation']=dict(file=cf,outcome=cr['outcome'],input_and_output_match=matches(br,cr));save()
elif br['outcome']=='oom':
    # Independent placement variant to distinguish a fixed-9 budget from B3 capability.
    bf,br=test(192,'B3','capacity-layout',3);record['b3_192']['variant_3']=dict(file=bf,outcome=br['outcome']);save()
    if br['outcome']=='ok':
        cf,cr=test(192,'B3','capacity-layout-confirmation',3);record['b3_192']['variant_confirmation']=dict(file=cf,outcome=cr['outcome'],input_and_output_match=matches(br,cr));save()
if orr['outcome']=='ok':
    cf,cr=test(128,'offloaded','working-set-confirmation');record['official_offloaded_128']['confirmation']=dict(file=cf,outcome=cr['outcome'],input_and_output_match=matches(orr,cr));save()
    # Estimate per-length scaling of unreclaimable pressure from the total charge, subtracting at most
    # the observed eligible inactive file credit. The 192K forecast must leave 7 GiB room.
    a=load('points/96k-offloaded.json')['observed']['cgroup_peak_sample_bytes']
    o=orr['observed']; diag=o['memory_diagnostic']
    growth=max(0, o['cgroup_peak_sample_bytes']-a)
    predicted=o['cgroup_peak_sample_bytes']+2*growth-diag['minimum']['conservative_credit']
    record['official_offloaded_128']['192k_guard']=dict(projected_effective_bytes=predicted,limit_bytes=o['cgroup_limit'],required_spare_bytes=7*2**30,eligible=predicted<o['cgroup_limit']-7*2**30);save()
    if predicted<o['cgroup_limit']-7*2**30:
        f191,r191=test(192,'offloaded','working-set-retry');record['official_offloaded_128']['192k']=dict(file=f191,outcome=r191['outcome']);save()
        if r191['outcome']=='ok':
            c191,c192=test(192,'offloaded','working-set-confirmation');record['official_offloaded_128']['192k_confirmation']=dict(file=c191,outcome=c192['outcome'],input_and_output_match=matches(r191,c192));save()
record['complete']=True;save();print(json.dumps(record),flush=True)
