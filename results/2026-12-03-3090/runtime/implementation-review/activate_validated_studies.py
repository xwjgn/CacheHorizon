"""Upgrade idle study coordinators to audited resume without interrupting any GPU point."""
from pathlib import Path
import os,signal,subprocess,sys,time

runtime=Path(__file__).resolve().parents[1]
study=runtime/'3090-planner'
root=runtime.parent
for path,log in [(study/'run_study.py','study.log'),(study/'innovation_gate.py','innovation.log')]:
    source=path.with_name(path.stem+'.verified.py').read_text()
    compile(source,str(path),'exec')
    if source==path.read_text():
        print('already activated',path.name);continue
    procs=[]
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            cmd=(proc/'cmdline').read_bytes().split(b'\x00')
            if b'python' in cmd[0] and os.fsencode(str(path)) in cmd[1:3]:procs.append(proc)
        except FileNotFoundError: pass
    if len(procs)>1:raise ValueError(f'multiple {path} coordinators')
    pid=None
    if procs:
        proc=procs[0];pid=int(proc.name);children=proc/'task'/proc.name/'children'
        while proc.exists():
            if (proc/'wchan').read_text() in ('locks_lock_inode_wait','hrtimer_nanosleep') and not children.read_text().strip():
                os.kill(pid,signal.SIGSTOP);time.sleep(.1)
                if not children.read_text().strip():break
                os.kill(pid,signal.SIGCONT)
            time.sleep(1)
        if not proc.exists():pid=None
    try:
        path.with_name(path.stem+'.pre-validation.py').write_text(path.read_text())
        path.write_text(source)
        env={**os.environ,'PYTHONPATH':str(runtime/'3090-4b/run-source/src'),'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1'}
        with (study/log).open('a') as f:
            print('Applying strict evidence validation',time.strftime('%F %T'),file=f,flush=True)
            new=subprocess.Popen([sys.executable,'-u',path],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    except BaseException:
        if pid:os.kill(pid,signal.SIGCONT)
        raise
    if pid:
        os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
    print(path.name,pid,'->',new.pid,flush=True)
