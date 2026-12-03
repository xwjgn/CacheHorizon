"""Can this exact CUDA efficient-SDPA backend skip head replication on masked prefill?"""
import json
from pathlib import Path
import warnings
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa

@torch.inference_mode()
def main():
    device="cuda"
    torch.manual_seed(29)
    reports=[]
    for qlen, history in ((128,256),(2048,4096)):
        length=history+qlen
        q=torch.randn(1,32,qlen,128,device=device,dtype=torch.bfloat16)
        k,v=(torch.randn(1,8,length,128,device=device,dtype=torch.bfloat16) for _ in range(2))
        accepted=torch.arange(length,device=device)[None,:]<=torch.arange(history,length,device=device)[:,None]
        mask=torch.zeros((1,1,qlen,length),device=device,dtype=q.dtype).masked_fill_(~accepted,float("-inf"))
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            baseline=sdpa(q,k.repeat_interleave(4,1),v.repeat_interleave(4,1),attn_mask=mask)
            if not torch.isfinite(baseline).all():
                raise ValueError("invalid expanded-head reference")
            row={"query_tokens":qlen,"history_tokens":history,"query_heads":32,"kv_heads":8,
                 "head_dim":128,"dtype":"bfloat16","mask":"explicit bottom-right additive causal mask",
                 "backend":"EFFICIENT_ATTENTION only","expanded_reference":"ok"}
            with warnings.catch_warnings(record=True) as records:
                warnings.simplefilter("always")
                try:
                    out=sdpa(q,k,v,attn_mask=mask,enable_gqa=True)
                    torch.cuda.synchronize()
                except RuntimeError as e:
                    row.update(direct_status="kernel_error",error=str(e))
                else:
                    row.update(direct_status="ok",finite=bool(torch.isfinite(out).all()),
                               bit_exact=torch.equal(out,baseline),max_abs=float((out.float()-baseline.float()).abs().max()))
                row["warnings"]=[str(w.message) for w in records]
        reports.append(row)
    path=Path(__file__).resolve().parent/"masked-gqa-probe.json"
    path.write_text(json.dumps({"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"shapes":reports},indent=2)+"\n")
    for row in reports:
        print(row["query_tokens"],row["direct_status"],str(row.get("error",""))[:180],row.get("bit_exact"))
if __name__=="__main__":
    main()
