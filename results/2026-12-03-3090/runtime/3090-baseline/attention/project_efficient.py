import gc
import json
import statistics
import time
from unittest.mock import patch
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.profiler import profile,ProfilerActivity
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from proj21_hf.bench import Point,_sdpa_kernel
import attention_probe as p

p.torch=torch
point=Point(method='native',model='qwen3-0.6b',prompt=2048,new=1,attn='sdpa',sdpa_backend='efficient',checkpoint=str(p.model_dir),revision=p.model_dir.name)
original=ALL_ATTENTION_FUNCTIONS['sdpa']
get=ALL_ATTENTION_FUNCTIONS.get_interface
inputs={}
def wrap(module,q,k,v,mask,*a,**kw):
    if module.layer_idx==0:
        phase={1792:'initial_prefill',256:'chunk_prefill',1:'decode'}[q.shape[-2]]
        assert phase not in inputs
        inputs[phase]=(module,q,k,v,mask,a,dict(kw))
    return original(module,q,k,v,mask,*a,**kw)
def dispatch(*args,**kwargs):
    selected=get(*args,**kwargs)
    return wrap if selected==original else selected
def measure(call):
    for _ in range(3):
        y=call(); torch.cuda.synchronize(); del y
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        y=call(); torch.cuda.synchronize(); del y
    operators=[e.key for e in trace.key_averages() if 'scaled_dot_product' in e.key]
    assert any('scaled_dot_product_efficient_attention' in op for op in operators)
    del trace
    raw=[]
    for i in range(5):
        torch.cuda.synchronize(); base=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter_ns()
        y=call(); torch.cuda.synchronize(); elapsed=time.perf_counter_ns()-t
        peak=torch.cuda.max_memory_allocated(); after=torch.cuda.memory_allocated(); out_bytes=y.untyped_storage().nbytes()
        raw.append(dict(base_bytes=base,peak_bytes=peak,after_bytes=after,output_storage_bytes=out_bytes,scratch_bytes=peak-base-out_bytes,wall_ns=elapsed))
        if i<4: del y
    return y,dict(dispatch=operators,measurements=raw,scratch_min_median_max_bytes=[min(r['scratch_bytes'] for r in raw),statistics.median(r['scratch_bytes'] for r in raw),max(r['scratch_bytes'] for r in raw)])
def compare(actual,math):
    a,b=actual.float(),math.float(); d=(a-b).abs()
    finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    bad=int((d>p.ATOL+p.RTOL*b.abs()).sum())
    return dict(finite=finite,violations=bad,elements=a.numel(),max_abs=d.max().item(),passed=finite and bad==0)

start=p.now()
with patch.object(ALL_ATTENTION_FUNCTIONS,'get_interface',new=dispatch), _sdpa_kernel(point):
    inner,prompt=p.capture()
assert inner.keys()==inputs.keys()
from hashlib import sha256
out=dict(start=start,method="Qwen3-0.6B BF16 real layer-0 operands captured while repository bench._sdpa_kernel(efficient) forces the real model forward into efficient. The outer probe reruns the original Transformers sdpa_attention_forward on original Q/K/V and mask, including Transformers repeat_kv / pack_gqa and its output formatting. The inner probe measures only the effective torch SDPA call. GPU allocated peak minus pre-call allocation minus output storage. Three warmups, dispatch verification, five synchronized samples. A separate outer torch MATH call uses native (unforced) Transformers GQA. Per-element BF16 atol 1/256 and rtol 1/64 with finite tensors. Driver private allocations excluded.",
         torch=torch.__version__,model=str(p.model_dir),model_file_revision=p.model_dir.name,project_bench_file_sha256=sha256(Path('/root/rivermind-data/CacheHorizon/repo/src/proj21_hf/bench.py').read_bytes()).hexdigest(),prompt=prompt,results={})
with torch.inference_mode():
    for phase,(q,k,v,kwargs) in inner.items():
        module,oq,ok,ov,mask,a,kw=inputs[phase]
        def run_outer(): return original(module,oq,ok,ov,mask,*a,**kw)[0]
        def run_inner(): return torch.nn.functional.scaled_dot_product_attention(q,k,v,**kwargs)
        with sdpa_kernel(SDPBackend.MATH):
            om=run_outer()
            im=run_inner()
        with _sdpa_kernel(point):
            y,outer_stats=measure(run_outer)
            outer_agree=compare(y,om); del y
            y,inner_stats=measure(run_inner)
            inner_agree=compare(y,im); del y
        out['results'][phase]=dict(original_q=p.summary_shape(oq),original_k=p.summary_shape(ok),original_v=p.summary_shape(ov),
            actual_q=p.summary_shape(q),actual_k=p.summary_shape(k),actual_v=p.summary_shape(v),actual_mask=p.summary_shape(kwargs.get('attn_mask')),actual_flags={key:value for key,value in kwargs.items() if key!='attn_mask'},
            shares_storage=dict(q=oq.untyped_storage().data_ptr()==q.untyped_storage().data_ptr(),k=ok.untyped_storage().data_ptr()==k.untyped_storage().data_ptr(),v=ov.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()),
            new_kv_storage_bytes=sum(x.untyped_storage().nbytes() for x,old in ((k,ok),(v,ov)) if x.untyped_storage().data_ptr()!=old.untyped_storage().data_ptr()),
            outer=outer_stats,outer_versus_native_gqa_math=outer_agree,inner=inner_stats,inner_versus_same_shape_math=inner_agree)
        del om,im
        p.save('project-efficient.json',out)
out['end']=p.now()
p.save('project-efficient.json',out)
for c,r in out['results'].items():
    print(c,r['actual_q']['shape'],r['actual_k']['shape'],r['new_kv_storage_bytes'],r['outer']['scratch_min_median_max_bytes'],r['inner']['scratch_min_median_max_bytes'],r['outer_versus_native_gqa_math'],flush=True)
if not all(r['outer_versus_native_gqa_math']['passed'] and r['inner_versus_same_shape_math']['passed'] for r in out['results'].values()): raise SystemExit(2)
