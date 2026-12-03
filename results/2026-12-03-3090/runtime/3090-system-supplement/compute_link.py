"""CUDA event transfer rates during specified BF16 matrix multiplies; lock-protected."""
from pathlib import Path
import json,statistics,torch
out=Path(__file__).resolve().parent
size=16*2**20;copies=32; repetitions=5
src=torch.full((size,),11,dtype=torch.uint8,pin_memory=True);dst=torch.empty_like(src,pin_memory=True)
gs=torch.full((size,),7,device='cuda',dtype=torch.uint8);gd=torch.empty_like(gs)
a=torch.ones((2048,2048),device='cuda',dtype=torch.bfloat16);b=torch.ones_like(a);product=torch.empty_like(a)
h,d,c=[torch.cuda.Stream() for _ in range(3)]
with torch.cuda.stream(c): torch.mm(a,b,out=product)
torch.cuda.synchronize()
def timed(direction,overlap):
    go=torch.cuda.Event(enable_timing=True);ends=[]; begin_end=[]
    go.record()
    if overlap:
        with torch.cuda.stream(c):
            c.wait_event(go)
            compute_start=torch.cuda.Event(enable_timing=True); compute_start.record()
            for i in range(600): torch.mm(a,b,out=product)
            compute_end=torch.cuda.Event(enable_timing=True);compute_end.record()
    for enabled,stream,target,source in [(direction!='D2H',h,gd,src),(direction!='H2D',d,dst,gs)]:
        if not enabled: continue
        with torch.cuda.stream(stream):
            stream.wait_event(go)
            times=[torch.cuda.Event(enable_timing=True) for _ in range(copies+1)]
            times[0].record()
            for i in range(copies):
                target.copy_(source,non_blocking=True); times[i+1].record()
            begin_end.append(times); ends.append(times[-1])
    torch.cuda.synchronize()
    start=min(go.elapsed_time(ts[0]) for ts in begin_end); stop=max(go.elapsed_time(ts[-1]) for ts in begin_end)
    times=[ts[i].elapsed_time(ts[i+1]) for ts in begin_end for i in range(copies)]
    result=dict(direction=direction,compute=overlap,gbps=copies*size*len(ends)/(stop-start)/1e6,copy_p95_ms=sorted(times)[(95*len(times)+99)//100-1])
    if overlap:
        g0=go.elapsed_time(compute_start);g1=go.elapsed_time(compute_end)
        result['overlap_fraction']=max(0,min(g1,stop)-max(g0,start))/(stop-start)
        assert result['overlap_fraction']>0, result
    if direction!='D2H': assert gd[0].item()==11
    if direction!='H2D': assert dst[0].item()==7
    return result
allrows=[]
for mode in ('H2D','D2H','duplex'):
 for overlap in (False,True):
    timed(mode,overlap)
    allrows.extend(timed(mode,overlap) for _ in range(repetitions))
(out/'compute-link.json').write_text(json.dumps(dict(copy_bytes=size,copies=copies,repetitions=repetitions,math='600 BF16 2048x2048 GEMMs',torch=torch.__version__,device=torch.cuda.get_device_name(),method='copy span counted from first to last event across active streams; duplex byte count includes both directions; overlap_fraction measured from CUDA events',runs=allrows),indent=2)+'\n')
for mode in ('H2D','D2H','duplex'):
 print(mode,[(flag,round(statistics.median(r['gbps'] for r in allrows if r['direction']==mode and r['compute']==flag),2)) for flag in (False,True)])
