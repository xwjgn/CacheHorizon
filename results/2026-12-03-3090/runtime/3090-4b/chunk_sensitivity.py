from pathlib import Path
import sys,subprocess,json,time
out=Path('/root/rivermind-data/CacheHorizon/runtime/3090-4b'); results={}
def put():
    f=out/'native-sensitivity.json'; tmp=f.with_suffix('.partial');tmp.write_text(json.dumps(results,indent=2)+'\n');tmp.replace(f)
def candidate(k):
    n=k*1024; return [c for c in (512,1024,'whole',2048,4096,8192,16384,32768,65536) if c=='whole' or c<n]
def run(k,c,confirm=False):
    if c==2048 and not confirm and (f:=out/'points'/f'{k}k-native.json').is_file():return json.loads(f.read_text()),'points/'+f.name
    label='native-chunks-confirmation' if confirm else 'native-chunks'; path=out/label/f'{k}k-native-c{c}.json'
    if not path.exists():
        subprocess.run(['flock','/tmp/cachehorizon-project-gpu.lock',sys.executable,str(out/'run_point.py'),str(k),'native','1',label,str(c)],check=True)
        time.sleep(1)
    return json.loads(path.read_text()),label+'/'+path.name
while not (out/'native-bracket.json').exists(): time.sleep(5)
b=json.loads((out/'native-bracket.json').read_text())
best=b['highest_tested_success_in_bracket_k']; chosen=2048; k=b['lowest_tested_failure_k']; tried={}
results.update(unit=1024,grid_k=4,fixed_chunk_bracket=b,tried=tried)
while k<=96:
    candidates=candidate(k); order=([chosen] if chosen in candidates and k>b['lowest_tested_failure_k'] else [])+candidates
    observed={};tried[str(k)]=observed;winner=None
    for c in dict.fromkeys(order):
        row,file=run(k,c); observed[str(c)]={'outcome':row['outcome'],'file':file}
        print(k,c,row['outcome'],flush=True);put()
        if row['outcome']=='ok':
            winner=c; break
    if winner is None:
        results['first_no_success_grid_k']=k; results['all_c_for_first_no_success_grid']=len(observed)==len(candidates)
        break
    chosen=winner;best=k;k+=4
results.update(highest_observed_k=best,best_successful_chunk=chosen)
if best==b['highest_tested_success_in_bracket_k'] and chosen==2048:
    path=out/'capacity-confirmation'/f'{best}k-native.json'; r=json.loads(path.read_text()); file=str(path.relative_to(out))
else: r,file=run(best,chosen,True)
orig,_=run(best,chosen)
ok=r['outcome']=='ok' and r['provenance']['input_ids_sha256']==orig['provenance']['input_ids_sha256'] and {x['tokens_sha256'] for x in orig['runs']}=={x['tokens_sha256'] for x in r['runs']}
results.update(confirmed=ok,confirmation=file,scope='observed maximum on tested 4K-token grid and listed chunks, no unobserved lengths marked failed')
put();print('chunk sensitivity done:',best,chosen,ok,flush=True)
