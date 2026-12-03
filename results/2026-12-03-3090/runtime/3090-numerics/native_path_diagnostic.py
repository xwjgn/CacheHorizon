"""Native precision/backend control on the frozen 0.6B prompt; a diagnosis, not a new acceptance threshold."""
import gc, hashlib, json, runpy, sys, time
from dataclasses import replace
from pathlib import Path
import torch
root=Path('/root/rivermind-data/CacheHorizon')
repo=root/'repo'
sys.path.insert(0,str(repo/'src'))
from proj21_hf import bench
api=runpy.run_path(str(root/'runtime/3090-baseline/model/check_hf_checkpoint.used.py'))
data=json.loads((root/'runtime/3090-baseline/model/verification.json').read_text())
saved=json.loads((root/'runtime/3090-baseline/model/input.json').read_text())
out=Path(__file__).resolve().parent
protocol={'model_revision':data['provenance']['model_revision'],'input_ids_sha256':data['provenance']['input_ids_sha256'],'prompt':2053,'new':32,'chunks':[None,512],'cases':[['bfloat16','efficient'],['bfloat16','math'],['float32','math']],'hypothesis':'If increasing compute precision reduces native schedule drift while B1/B2/B3 remain exact for matching schedules, schedule sensitivity occurs independently of KV movement. This experiment does not relax the original 0.5/0.02 thresholds or isolate a single kernel.'}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
ids=torch.tensor([saved['token_ids']],dtype=torch.int64,device='cuda')
tokens=data['methods']['native_1']['greedy']
assert hashlib.sha256(ids.cpu().numpy().astype('<i8').tobytes()).hexdigest()==protocol['input_ids_sha256']
torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(20*2**30/torch.cuda.get_device_properties(0).total_memory)
base=bench.Point(**data['point'])
runs={}; control=None
for dtype,backend in protocol['cases']:
 p=replace(base,method='native',dtype=dtype,sdpa_backend=backend)
 model=bench.build_model(p); pair=[]
 for ch in protocol['chunks']:
    point=replace(p,chunk=ch); cache,_,_=bench.make_kv_cache(point,model)
    try:
        _,logits=api['generate'](model,point,ids,cache,force=tokens,audit=True)
    finally: bench._release(cache)
    assert len(logits)==32
    pair.append(logits)
 comparison=api['comparisons'](*pair)
 row={'max_abs':comparison['max_abs'],'mean_abs':comparison['mean_abs'],'bit_exact':comparison['bit_exact'],'steps':comparison['steps'],'argmax_equal_steps':sum(s['argmax_equal'] for s in comparison['steps'])}
 runs[dtype+'/'+backend]=row
 print(dtype,backend,row['max_abs'],row['mean_abs'],row['argmax_equal_steps'],flush=True)
 del pair,model,logits; gc.collect();torch.cuda.empty_cache()
(out/'native-paths.json').write_text(json.dumps({'protocol':protocol,'results':runs,'torch':torch.__version__,'gpu':torch.cuda.get_device_name()},indent=2)+'\n')
