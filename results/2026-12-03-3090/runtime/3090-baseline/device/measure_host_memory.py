import ctypes,datetime as dt,hashlib,json,os,statistics,time
from pathlib import Path
from zoneinfo import ZoneInfo
root=Path('/root/rivermind-data/CacheHorizon/runtime/3090-baseline/device')
def now():
    return dt.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='milliseconds')
def cpus(value):
    result=set()
    for field in value.strip().split(','):
        ab=list(map(int,field.split('-')))
        result.update(range(ab[0],ab[-1]+1))
    return result
allowed=os.sched_getaffinity(0)
node=int(Path('/sys/bus/pci/devices/0000:61:00.0/numa_node').read_text())
near=cpus(Path(f'/sys/devices/system/node/node{node}/cpulist').read_text()) if node>=0 else set()
chosen=min((allowed & near) or allowed)
os.sched_setaffinity(0,{chosen})
cg=Path('/sys/fs/cgroup'); limit=(cg/'memory.max').read_text().strip()
headroom=None if limit=='max' else int(limit)-int((cg/'memory.current').read_text())
size=256<<20
if headroom is not None and headroom < size*4: raise SystemExit('Insufficient cgroup headroom for host memcpy trial')
start=now()
Buf=ctypes.c_char * size
src,dst=Buf(),Buf()
ctypes.memset(src,71,size); ctypes.memset(dst,11,size)
ctypes.memmove(dst,src,size)
runs=[]
for _ in range(5):
    t=time.perf_counter()
    for j in range(8): ctypes.memmove(dst,src,size)
    seconds=time.perf_counter()-t
    runs.append(dict(seconds=seconds,decimal_GBps=size*8/seconds/1e9))
assert dst[0]==dst[-1]==b'G'
vals=[x['decimal_GBps'] for x in runs]
ans=dict(start=start,end=now(),effective_cpu=chosen,chosen_from_gpu_numa_node=chosen in near,gpu_numa_node=node,buffer_bytes=size,repeats_per_trial=8,cgroup_headroom_before_bytes=headroom,runs=runs,
   decimal_GBps=dict(min=min(vals),median=statistics.median(vals),max=max(vals)),method='One userspace thread pinned to one permitted CPU of GPU NUMA node when available. Two 256 MiB anonymous host buffers, first touched and one copy warmed before measurement; five timed trials of eight glibc memmove calls. Counts destination payload, not summed read+write traffic, total machine DRAM bandwidth or memory allocation from a CUDA pinned pool.')
(root/'host-memcpy.json').write_text(json.dumps(ans,indent=2)+'\n')
print('CPU copy:',ans['decimal_GBps'],chosen,node)
inv=json.loads((root/'inventory.json').read_text()); summ=json.loads((root/'summary.json').read_text()); pin=json.loads((root/'pinned.json').read_text()); pcie=json.loads((root/'pcie-load.json').read_text())
print('GPU',inv['gpu_idle'])
print('versions',inv['versions'])
print('idle and end memory',inv['memory'],summ['host_end_memory'])
print('link',len([s for s in pcie['samples'] if s['phase']=='duplex']),pcie['duplex_decimal_GBps'])
for name in ('before','project_arena','after_arena_release','pytorch_arena','after_pytorch_release'):
    row=pin[name]; row=row.get('observation',row); stats=row['pytorch_host_allocator_stats'] or {}
    print(name, row['memory']['self_status_bytes'],{k:v for k,v in stats.items() if k.endswith('bytes.current')},row.get('device_free_total_bytes'))
