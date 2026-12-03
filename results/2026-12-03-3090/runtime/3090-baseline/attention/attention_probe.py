"""Real Qwen layer-0 SDPA backend and visible CUDA allocator scratch calibration."""
import argparse
from collections import Counter
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import warnings
from unittest.mock import patch
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parent
model_dir = Path('/root/rivermind-data/CacheHorizon/models/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca')
BACKENDS = ('math', 'efficient', 'flash', 'cudnn')
ATOL, RTOL = 1.0/256, 1.0/64
def now():
    return dt.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='milliseconds')
def save(name, obj):
    (root/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def summary_shape(x):
    if x is None: return None
    return dict(shape=list(x.shape),stride=list(x.stride()),storage_offset=x.storage_offset(),
                dtype=str(x.dtype),contiguous=x.is_contiguous(),address_mod_256=x.data_ptr()%256)
def sha(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def capture():
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    model = AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    prefix = 'CacheHorizon compares the memory traffic and token latency of long-context generation. '
    pattern=tokenizer.encode(prefix,add_special_tokens=False)
    ids=(pattern*((2048+len(pattern)-1)//len(pattern)))[:2048]
    cache=DynamicCache(config=model.config)
    captured={}; active=''; selected=False
    def pre_hook(*_, **__):
        nonlocal selected
        selected=True
    def post_hook(*_, **__):
        nonlocal selected
        selected=False
    # Hook boundaries ensure the call is from decoder layer 0, independent of wrapper dispatch.
    hook1=model.model.layers[0].self_attn.register_forward_pre_hook(pre_hook)
    hook2=model.model.layers[0].self_attn.register_forward_hook(post_hook)
    original=torch.nn.functional.scaled_dot_product_attention
    def wrap(q,k,v,*args,**kwargs):
        if selected:
            if args or active in captured: raise ValueError('Unexpected SDPA call signature or multiple layer-0 calls')
            captured[active]=(q,k,v,dict(kwargs))
        return original(q,k,v,*args,**kwargs)
    with torch.inference_mode(), patch.object(torch.nn.functional,'scaled_dot_product_attention',new=wrap):
        for active,start,end in [('initial_prefill',0,1792),('chunk_prefill',1792,2048),('decode',2048,2049)]:
            x=next_id if start==2048 else torch.tensor([ids[start:end]],dtype=torch.long,device='cuda')
            y=model(input_ids=x,attention_mask=torch.ones((1,end),dtype=torch.long,device='cuda'),past_key_values=cache,use_cache=True,logits_to_keep=1)
            next_id=y.logits[:,-1].argmax(dim=-1,keepdim=True)
    hook1.remove(); hook2.remove()
    mask=captured['chunk_prefill'][3]['attn_mask']
    assert mask is not None and tuple(mask.shape[-2:])==(256,2048)
    causal=torch.arange(2048,device='cuda')[None,:] <= (1792+torch.arange(256,device='cuda'))[:,None]
    visible=mask if mask.dtype==torch.bool else (mask==0)
    assert (visible==causal).all().item()
    return captured,dict(input_token_ids=ids,template=prefix,decode_input_token_id=int(x.item()),mask_verified_lower_right_causal=True)

def worker(backend):
    from torch.nn.attention import SDPBackend,sdpa_kernel
    from torch.profiler import profile,ProfilerActivity
    import transformers
    kernels=dict(math=SDPBackend.MATH,efficient=SDPBackend.EFFICIENT_ATTENTION,flash=SDPBackend.FLASH_ATTENTION,cudnn=SDPBackend.CUDNN_ATTENTION)
    opname=dict(math='_scaled_dot_product_attention_math',efficient='_scaled_dot_product_efficient_attention',flash='_scaled_dot_product_flash_attention',cudnn='_scaled_dot_product_cudnn_attention')
    began=now()
    cases, inputs=capture()
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    report=dict(start=began,backend=backend,model=str(model_dir),environment=dict(torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),transformers=transformers.__version__,device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),force_gqa=os.environ.get('TRANSFORMERS_SDPA_FORCE_GQA')),
                atol=ATOL,rtol=RTOL,prompt=inputs,results={})
    fn=torch.nn.functional.scaled_dot_product_attention
    for case,(q,k,v,kwargs) in cases.items():
        mask=kwargs.get('attn_mask')
        row=report['results'][case]=dict(call=dict(q=summary_shape(q),k=summary_shape(k),v=summary_shape(v),mask=summary_shape(mask),
            kwargs={key:val for key,val in kwargs.items() if key!='attn_mask'},q_sha256=sha(q),k_sha256=sha(k),v_sha256=sha(v),mask_sha256=sha(mask) if mask is not None else None))
        with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
            ref=fn(q,k,v,**kwargs); torch.cuda.synchronize()
            row['reference_sha256']=sha(ref)
        stage='warmup'
        try:
            with warnings.catch_warnings(record=True) as warns, torch.inference_mode(), sdpa_kernel(kernels[backend]):
                warnings.simplefilter('always')
                row['enabled_backends']={n:bool(getattr(torch.backends.cuda,name)()) for n,name in [('math','math_sdp_enabled'),('flash','flash_sdp_enabled'),('efficient','mem_efficient_sdp_enabled'),('cudnn','cudnn_sdp_enabled')]}
                assert sum(row['enabled_backends'].values())==1 and row['enabled_backends'][backend]
                for _ in range(3):
                    temp=fn(q,k,v,**kwargs); torch.cuda.synchronize(); del temp
                stage='verify_dispatch'
                with profile(activities=[ProfilerActivity.CPU]) as trace:
                    temp=fn(q,k,v,**kwargs); torch.cuda.synchronize()
                del temp
                dispatch=[entry.key for entry in trace.key_averages() if 'scaled_dot_product' in entry.key]
                row['operator_names']=dispatch
                if not any(opname[backend] in name for name in dispatch):
                    raise ValueError('backend not verified: '+repr(dispatch))
                del trace
                stage='measure'
                runs=[]
                for _ in range(5):
                    torch.cuda.synchronize(); before=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
                    started=time.perf_counter_ns()
                    y=fn(q,k,v,**kwargs); torch.cuda.synchronize()
                    elapsed=time.perf_counter_ns()-started
                    peak=torch.cuda.max_memory_allocated(); after=torch.cuda.memory_allocated()
                    output_bytes=y.untyped_storage().nbytes()
                    runs.append(dict(before_bytes=before,peak_bytes=peak,after_bytes=after,
                        output_storage_bytes=output_bytes,transient_above_live_output_bytes=peak-before-output_bytes,
                        synchronized_call_ns=elapsed,persistent_delta_excluding_output_bytes=after-before-output_bytes))
                    if len(runs)==5:
                        est=y.float(); target=ref.float()
                        delta=(est-target).abs()
                        finite=bool(torch.isfinite(est).all() and torch.isfinite(target).all())
                        bad=int((delta>ATOL+RTOL*target.abs()).sum().item())
                        row['agreement']=dict(all_finite=finite,violations=bad,elements=y.numel(),
                            max_abs=delta.max().item(),mean_abs=delta.mean().item(),relative_l2=torch.linalg.vector_norm(est-target).item()/max(torch.linalg.vector_norm(target).item(),1e-30),passed=finite and bad==0,bitwise_equal=torch.equal(y,ref))
                        del est,target,delta
                    del y
                row['runs']=runs
                row['status']='supported_pass' if row['agreement']['passed'] else 'supported_numeric_failure'
            row['warnings']=[str(w.message) for w in warns]
        except Exception as err:
            msg=str(err)
            incompatible=stage=='warmup' and any(p in msg.lower() for p in ('no available kernel','no viable backend','no suitable kernel','no execution plans','no execution plan','not supported','does not support'))
            row.update(status='unsupported_for_call' if incompatible else 'execution_failure',stage=stage,error_type=type(err).__name__,error=msg,warnings=[str(w.message) for w in warns])
        del ref
        save(f'raw-{backend}.json',report)
    report['end']=now()
    save(f'raw-{backend}.json',report)

def summary():
    compact={}
    rc={}
    fingerprints={}
    for b in BACKENDS:
        p=subprocess.run([sys.executable,__file__,'--backend',b],stdout=(root/f'{b}.log').open('w'),stderr=subprocess.STDOUT)
        rc[b]=p.returncode
        path=root/f'raw-{b}.json'
        if not path.exists() or p.returncode:
            compact[b]={'worker_exit_code':p.returncode,'log':b+'.log'}; continue
        dat=json.loads(path.read_text()); compact[b]={}
        for c,r in dat['results'].items():
            signature={key:r['call'][key] for key in ('q_sha256','k_sha256','v_sha256','mask_sha256')}
            signature['reference_sha256']=r['reference_sha256']
            fingerprints.setdefault(c,{})[b]=signature
            info=dict(status=r['status'],q=r['call']['q']['shape'],k=r['call']['k']['shape'],mask=(r['call']['mask'] or {}).get('shape'),enable_gqa=r['call']['kwargs'].get('enable_gqa',False),is_causal=r['call']['kwargs']['is_causal'],error=r.get('error'))
            if 'runs' in r:
                mem=[t['transient_above_live_output_bytes'] for t in r['runs']]
                info.update(temporary_min_median_max_bytes=[min(mem),statistics.median(mem),max(mem)],agreement=r['agreement'])
            compact[b][c]=info
    checks={c:len(r)==len(BACKENDS) and len({tuple(s.items()) for s in r.values()})==1 for c,r in fingerprints.items()}
    save('summary.json',dict(ended=now(),worker_returncodes=rc,identical_input_and_reference_hashes_by_case=checks,passes=compact,
        method="Four isolated workers capture real layer-0 BF16 Q/K/V at Torch SDPA entry from the same Qwen3-0.6B checkpoint and tokenized input; uses original mask, stride, is_causal and GQA and verifies lower-right causal masking in the 256-token prefill continuation. Initial prefill 1792 tokens, chunk prefill 256 with history 1792, greedy decode 1 with history 2048. Per shape, same-device forced PyTorch SDPA MATH output is the reference. Criteria fixed before runs: all finite; each abs error <= 1/256 + (1/64)*abs(math). Backend exclusively enabled, actual aten CPU dispatch event verified. Three warmups and one unmeasured profiled call, then five synchronized non-profiled calls. Temporary allocated bytes = torch peak_allocated - baseline_allocated - live output storage bytes; baseline includes captured Q/K/V, mask, math reference. This is incremental allocator-visible scratch for the isolated operator only. Driver/private/library memory and upstream QKV/mask materialization are excluded."))
    for b,items in compact.items():
        print(b,[(k,r.get('status'),r.get('temporary_min_median_max_bytes')) for k,r in items.items() if isinstance(r,dict)],flush=True)
    if any(rc.values()) or not all(checks.values()): raise SystemExit(1)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--backend',choices=BACKENDS); a=ap.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; os.environ['TOKENIZERS_PARALLELISM']='false'
    if a.backend:
        import torch
        worker(a.backend)
    else:
        summary()
