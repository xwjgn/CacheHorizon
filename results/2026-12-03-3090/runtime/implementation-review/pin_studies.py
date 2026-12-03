"""Switch only idle study coordinators to the frozen model runner; preserve finished points."""
import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path('/root/rivermind-data/CacheHorizon');runtime=root/'runtime'
snapshot=runtime/'3090-4b/run-source'
identity=json.loads((snapshot/'SOURCE.json').read_text())
for name,digest in identity['files'].items():
    if hashlib.sha256((snapshot/name).read_bytes()).hexdigest()!=digest: raise ValueError(name)
studies=[(runtime/'3090-planner/run_study.py','study.log'),(runtime/'3090-planner/innovation_gate.py','innovation.log'),(runtime/'3090-ablation/run.py','study.log')]
for path,logname in studies:
    s=path.read_text()
    old= "repo = root / \"repo\"" if 'ablation' in str(path) else "repo=root/'repo'"
    if old not in s:
        print('already pinned',path);continue
    new=old.split('=')[0]+"= root / 'runtime/3090-4b/run-source'"
    s=s.replace(old,new,1)
    if path.name=='run_study.py':
        s=s.replace('save(path,row);tmp.unlink()',"""row['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
        save(path,row);tmp.unlink()""")
    elif 'ablation' in str(path):
        s=s.replace('    temp.replace(dest)',"""    row['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
    temp.write_text(json.dumps(row)+'\\n')
    temp.replace(dest)""")
    else:
        s=s.replace("  temp.replace(path)","""  raw=json.loads(temp.read_text())
  raw['runner_source']='runtime/3090-4b/run-source/SOURCE.json'
  temp.write_text(json.dumps(raw)+'\\n'); temp.replace(path)""")
        s=s.replace(" return dict(file=path.name,method=method,chunk=chunk,resident=resident,e2e=value,outcome=r['outcome'])",""" tokens=sorted({run['tokens_sha256'] for run in r.get('runs',[])})
 return dict(file=path.name,method=method,chunk=chunk,resident=resident,e2e=value,outcome=r['outcome'],
             input_sha256=r.get('provenance',{}).get('input_ids_sha256'),tokens_sha256=tokens)""")
        s=s.replace("  if ref['e2e'] is None: continue","""  if ref['e2e'] is None: continue
  if A['input_sha256'] != ref['input_sha256'] or not A['input_sha256']:
   raise ValueError('two gate measurements have different or missing input IDs')
  if A['tokens_sha256']!=ref['tokens_sha256'] or len(A['tokens_sha256'])!=1:
   item.update(decision='observed_token_divergence_without_native_attribution',comparator=label)
   break""")
    compile(s,str(path),'exec')
    matching=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv=(proc/'cmdline').read_bytes().split(b'\0')
            if b'python' in argv[0] and any(arg.decode(errors='ignore').endswith('/'.join(path.parts[-2:])) for arg in argv[1:3]):
                matching.append(proc)
        except FileNotFoundError: pass
    if len(matching)!=1: raise RuntimeError(f'{path}: expected one coordinator, got {matching}')
    p=matching[0];pid=int(p.name)
    while True:
        if (p/'wchan').read_text() in ('locks_lock_inode_wait','hrtimer_nanosleep') and not (p/'task'/p.name/'children').read_text().strip():
            os.kill(pid,signal.SIGSTOP)
            time.sleep(.1)
            if not (p/'task'/p.name/'children').read_text().strip():break
            os.kill(pid,signal.SIGCONT)
        time.sleep(1)
    try:
        (path.parent/(path.stem+'.initial.py')).write_text(path.read_text())
        path.write_text(s)
        with (path.parent/logname).open('a') as dest:
            print('Resume using validated frozen source at',time.strftime('%F %T'),file=dest,flush=True)
            service=subprocess.Popen([sys.executable,'-u',str(path)],cwd=root,stdout=dest,stderr=subprocess.STDOUT,
                env={**os.environ,'PYTHONPATH':str(snapshot/'src'),'OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1'},start_new_session=True)
    except BaseException:
        os.kill(pid,signal.SIGCONT);raise
    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    print(path.name,pid,'->',service.pid,flush=True)
