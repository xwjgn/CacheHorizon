"""Run one 3090 capacity/performance point in a fresh process, under the project GPU lock."""
import datetime, json, os, pathlib, signal, subprocess, sys, time
from statistics import median
p=pathlib.Path('/root/rivermind-data/CacheHorizon')
out=p/'runtime/3090-4b'; r=out/'run-source'; label=sys.argv[4] if len(sys.argv)>4 else 'points'
if label not in ('points','capacity-confirmation','native-chunks','native-chunks-confirmation','working-set-retry','working-set-confirmation','capacity-layout','capacity-layout-confirmation'): raise ValueError(label)
points=out/label; points.mkdir(exist_ok=True)
k=int(sys.argv[1]); method=sys.argv[2]; reps=int(sys.argv[3]); rev='cdbee75f17c01a7cc42f958dc650907174af0554'
chunk_arg=sys.argv[5] if len(sys.argv)>5 else '2048'
chunk=None if chunk_arg=='whole' else int(chunk_arg)
if chunk is not None and chunk<1: raise ValueError(chunk)
suffix=f'-c{chunk_arg}' if label.startswith('native-chunks') else (f'-c{chunk_arg}-r{sys.argv[6]}' if label.startswith('capacity-layout') else '')
dest=points/f'{k}k-{method}{suffix}.json'; completed=dest.exists() and json.loads(dest.read_text()).get('outcome')
if completed: print(f'{dest.name}: already {completed}',flush=True);sys.exit(0)
if not (out/'checkpoint-manifest.json').is_file(): raise RuntimeError('checkpoint is not verified')
config=dict(model='qwen3-4b-2507',checkpoint=str(p/'models/Qwen3-4B-Instruct-2507'/rev),revision=rev,
            prompt_file=str(out/'prompt-source.txt'),method=method,prompt=k*1024,new=32,chunk=chunk,block_tokens=1024,
            device='cuda',dtype='bfloat16',attn='sdpa',sdpa_backend='efficient',budget_bytes=20*2**30,seed=0,
            warmup=True,repeats=reps,resident=('spread:'+sys.argv[6] if len(sys.argv)>6 else 'spread:9') if method=='B3' else '')
working_set=label.startswith('working-set-')
started=time.time(); mem=pathlib.Path('/sys/fs/cgroup/memory.current'); lim=pathlib.Path('/sys/fs/cgroup/memory.max')
try: hard_limit=int(lim.read_text())
except (ValueError,FileNotFoundError): hard_limit=None
point_log=points/(dest.stem+'.log'); tmp=dest.with_suffix('.partial')
def write(value): tmp.write_text(json.dumps(value)+'\n');tmp.replace(dest)
with point_log.open('w') as log:
    child=subprocess.Popen([sys.executable,str(r/'scripts/b3_bench.py'),'point','--point-json',json.dumps(config),'--output',str(tmp)],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','PYTHONUNBUFFERED':'1','PYTHONPATH':str(r/'src')})
    host_max=0; whole_peak_mib=0; samples=0; failure=None
    cg=pathlib.Path('/sys/fs/cgroup')
    def named(file):
        return {key:int(value) for key,value in (ln.split() for ln in file.read_text().splitlines())}
    start_events=named(cg/'memory.events')
    monitor_max={}; monitor_min={}; prev=None; reason=None
    trace=points/(dest.stem+'-memory.jsonl') if working_set else None
    if trace: trace.write_text('')
    while child.poll() is None:
        current=int(mem.read_text()) if mem.exists() else 0
        host_max=max(host_max,current)
        if hard_limit is not None and working_set:
            stat=named(cg/'memory.stat'); now=time.monotonic(); since=time.time()-started
            inactive=stat['inactive_file']
            # Credit at most 8 GiB, and at most 75% of documented inactive file pages.
            credited=min(8*2**30,int(.75*inactive))
            available=hard_limit-current+credited
            growth=0 if prev is None else max(0,(current-credited-prev[0])/max(now-prev[1],.001))
            prev=(current-credited,now)
            metrics={'current':current,'inactive_file':inactive,'active_file':stat.get('active_file',0),
                     'shmem':stat.get('shmem',0),'file':stat.get('file',0),'anon':stat.get('anon',0),
                     'unevictable':stat.get('unevictable',0),'conservative_credit':credited,
                     'estimated_available':available,'working_set_rise_bytes_per_s':round(growth)}
            try:
                status=pathlib.Path(f'/proc/{child.pid}/status').read_text()
                for line in status.splitlines():
                    if line.split(':')[0] in ('VmRSS','VmLck','VmPin','RssShmem'):
                        key,value=line.split(':');metrics[key]=int(value.split()[0])*1024
            except (FileNotFoundError,ProcessLookupError):pass
            for key,value in metrics.items():
                monitor_max[key]=max(monitor_max.get(key,0),value)
                monitor_min[key]=min(monitor_min.get(key,value),value)
            with trace.open('a') as handle:handle.write(json.dumps(dict(t=round(since,3),**metrics))+'\n')
            events=named(cg/'memory.events')
            if events['oom']>start_events['oom'] or events['oom_kill']>start_events['oom_kill']:
                reason='cgroup_oom_event'
            elif available<7*2**30 or (growth>1.5*2**30 and available<10*2**30):
                reason='conservative_available_or_fast_growth'
            elif hard_limit-current<2**30 and inactive<3*2**30:
                reason='raw_headroom_and_inactive_cache_low'
            if reason: failure='host_working_set_guard'
        elif hard_limit is not None and hard_limit-current<5*2**30: failure='host_budget_guard'
        if time.time()-started > 3600: failure='point_timeout'
        if failure:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL); child.wait()
            break
        try:
            val=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=3)
            whole_peak_mib=max(whole_peak_mib,int(val.strip()));samples+=1
        except (OSError,ValueError,subprocess.TimeoutExpired): pass
        time.sleep(.5)
    child.wait()
if not failure and child.returncode==0 and tmp.is_file():
    row=json.loads(tmp.read_text())
else: row=dict(point=config,outcome=failure or 'crash',runs=[],returncode=child.returncode,error=point_log.read_text()[-2048:])
row['runner_source']=json.loads((r/'SOURCE.json').read_text())['tree_sha256']
row['observed']={'point_wall_seconds':time.time()-started,'card_used_sampled_peak_mib':whole_peak_mib,'card_samples':samples,'sampling':'nvidia-smi loop 500ms; includes weights load and warmup','cgroup_peak_sample_bytes':host_max,'cgroup_limit':hard_limit,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
if working_set:
    row['observed']['memory_diagnostic']=dict(events_before=start_events,events_after=named(cg/'memory.events'),
        maximum=monitor_max,minimum=monitor_min,guard_reason=reason,trace_file=trace.name,
        guard='unchanged 100GiB cgroup; max 8GiB and 75% credit for inactive_file; keep 7GiB adjusted, 10GiB when growing >1.5GiB/s; emergency threshold 1GiB raw+less than 3GiB inactive or new OOM event')
write(row)
print(dest.name,row.get('outcome'),[(round(x['ttft_seconds'],3),round(x['tpot_seconds'],4)) for x in row.get('runs',[])],str(row.get('error',''))[:240],flush=True)
