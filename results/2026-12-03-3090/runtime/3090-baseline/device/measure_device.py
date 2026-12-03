import csv
import datetime as dt
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from zoneinfo import ZoneInfo

repo = Path('/root/rivermind-data/CacheHorizon/repo')
out = Path('/root/rivermind-data/CacheHorizon/runtime/3090-baseline/device')
hf = '/opt/cachehorizon/envs/hf/bin/python'
vllm = '/opt/cachehorizon/envs/vllm/bin/python'
pci = Path('/sys/bus/pci/devices/0000:61:00.0')
cg = Path('/sys/fs/cgroup')
def now():
    return dt.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='milliseconds')
def write(name, obj):
    (out/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def read(path):
    return Path(path).read_text().strip()
def cmd(*args):
    return subprocess.check_output(args,text=True).strip()
def smi(fields):
    return cmd('nvidia-smi','--query-gpu='+','.join(fields),'--format=csv,noheader,nounits')
def process_gpu():
    return cmd('nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits')
def lines(path, keys):
    return {row.split(':')[0]:int(row.split()[1])*1024 for row in Path(path).read_text().splitlines() if row.split(':')[0] in keys}
def memory():
    stat = dict(i.split() for i in read(cg/'memory.stat').splitlines())
    current=int(read(cg/'memory.current'))
    limit=read(cg/'memory.max')
    return dict(time=now(),host_meminfo_bytes=lines('/proc/meminfo',{'MemTotal','MemAvailable','Mlocked','Unevictable'}),self_status_bytes=lines('/proc/self/status',{'VmLck','VmPin','VmRSS'}),rlimit_memlock_soft_hard_bytes=resource.getrlimit(resource.RLIMIT_MEMLOCK),cgroupv2=dict(current_bytes=current,max_bytes=limit if limit=='max' else int(limit),headroom_to_limit_bytes=None if limit=='max' else int(limit)-current,high=read(cg/'memory.high'),swap_current=read(cg/'memory.swap.current'),swap_max=read(cg/'memory.swap.max'),stat_bytes={k:int(stat[k]) for k in ('anon','file','inactive_file','active_file','unevictable')}))
def file_hash(name):
    return hashlib.sha256((repo/name).read_bytes()).hexdigest()

initial=process_gpu()
if initial:
    raise SystemExit('GPU already has a visible compute process: '+initial)
fields=['name','uuid','pci.bus_id','driver_version','pcie.link.gen.current','pcie.link.width.current','pcie.link.gen.max','pcie.link.width.max','memory.total','memory.used','temperature.gpu','power.draw','pstate','utilization.gpu']
idle = dict(zip(fields,next(csv.reader([smi(fields)],skipinitialspace=True))))
versions_code='import importlib.metadata as m,json,platform; print(json.dumps(dict(python=platform.python_version(),packages={x:m.version(x) for x in ("torch","transformers","vllm") if any(True for _ in m.distributions(name=x))})))'
versions={name:json.loads(cmd(exe,'-c',versions_code)) for name,exe in [('mode_a',vllm),('mode_b',hf)]}
idle_host=memory()
inventory=dict(time=now(),hostname=platform.node(),kernel=platform.release(),gpu_idle=idle,visible_gpu_processes=initial,versions=versions,
    lscpu=cmd('lscpu'),cpuset=read(cg/'cpuset.cpus.effective'),cpu_quota=read(cg/'cpu.max'),numa_nodes=read('/sys/devices/system/node/online'),gpu_numa=read(pci/'numa_node'),pci_current_speed=read(pci/'current_link_speed'),pci_max_speed=read(pci/'max_link_speed'),pci_max_width=read(pci/'max_link_width'),memory=idle_host,
    repo_revision=cmd('git','rev-parse','HEAD'),source_sha256={n:file_hash(n) for n in ('scripts/b3_bench.py','src/proj21_hf/bench.py','src/proj21_storage/cpu_pool.py')})
write('inventory.json',inventory)
cmd_env=json.loads(cmd(hf,'scripts/b3_bench.py','env'))
write('project-env.json',cmd_env)
import torch
from proj21_storage.cpu_pool import HostArena
torch.cuda.init()
def pinned_observation():
    host_stat=getattr(torch.cuda,'host_memory_stats',None) or getattr(torch.cuda.memory,'host_memory_stats',None)
    stats=host_stat() if host_stat else None
    return dict(memory=memory(),pytorch_host_allocator_stats=stats,device_free_total_bytes=torch.cuda.mem_get_info())
before=pinned_observation()
requested=64*(1<<20)+1
a=HostArena(requested,'pinned')
registered=dict(observation=pinned_observation(),requested_bytes=requested,os_page_bytes=os.sysconf('SC_PAGESIZE'),locked_bytes_reported=a.locked_bytes,pin_method=a.pin_method,tensor_is_pinned=a.tensor.is_pinned(),tensor_data_ptr_equals_storage=(a.tensor.data_ptr()==a.tensor.untyped_storage().data_ptr()))
assert registered['pin_method']=='register' and registered['tensor_is_pinned']
del a
gc.collect()
after=pinned_observation()
p=torch.empty(64*(1<<20),dtype=torch.uint8,pin_memory=True)
pytorch=dict(requested_bytes=p.numel(),tensor_is_pinned=p.is_pinned(),observation=pinned_observation())
del p
gc.collect()
write('pinned.json',dict(before=before,project_arena=registered,after_arena_release=after,pytorch_arena=pytorch,after_pytorch_release=pinned_observation(),note='PyTorch counters cover its caching allocator only. VmLck and VmPin are Linux process accounting, not an independent count of pages locked by CUDA. For the project arena, record success of cudaHostRegister plus Tensor.is_pinned and the page-rounded size passed to CUDA; cgroup headroom is limit minus charge, not guaranteed allocatable memory. Host-wide MemAvailable/Mlocked can change with other tenants.'))
runs=[]
for trial in range(1,6):
    filename=f'link-{trial}.json'
    start=now()
    subprocess.run([hf,'scripts/b3_bench.py','link','--output',str(out/filename)],cwd=repo,stdout=subprocess.DEVNULL,check=True)
    runs.append(dict(trial=trial,start=start,end=now(),file=filename,rows=json.loads(read(out/filename))['link']))

# Read the negotiated physical link while DMA copies on independent streams are actively running.
samples=[]
stopped=threading.Event()
active=threading.Event()
def sample():
    while not stopped.is_set():
        label=active.is_set()
        samples.append(dict(time=now(),phase='duplex' if label else 'outside',speed=read(pci/'current_link_speed'),width=int(read(pci/'current_link_width'))))
        stopped.wait(0.025)
thread=threading.Thread(target=sample)
n=64<<20
host=torch.empty(n,dtype=torch.uint8,pin_memory=True); back=torch.empty_like(host,pin_memory=True)
gpu=torch.empty(n,dtype=torch.uint8,device='cuda'); gpu2=torch.empty_like(gpu)
h,d=torch.cuda.Stream(),torch.cuda.Stream()
host.fill_(7); gpu2.fill_(37); torch.cuda.synchronize()
thread.start()
time.sleep(.1)
active.set()
start=now(); clock=time.perf_counter(); pairs=0
while time.perf_counter()-clock < 2:
    for _ in range(8):
        with torch.cuda.stream(h): gpu.copy_(host,non_blocking=True)
        with torch.cuda.stream(d): back.copy_(gpu2,non_blocking=True)
    torch.cuda.synchronize()
    pairs+=8
end_elapsed=time.perf_counter()-clock; end=now()
active.clear(); stopped.set(); thread.join()
assert int(gpu[0])==7 and int(back[0])==37
loaded={f"{s['speed']} x{s['width']}" for s in samples if s['phase']=='duplex'}
write('pcie-load.json',dict(start=start,end=end,pairs=pairs,seconds=end_elapsed,bytes_per_direction_each_pair=n,duplex_decimal_GBps=2*pairs*n/end_elapsed/1e9,loaded_link_states=sorted(loaded),samples=samples,method='64 MiB per direction per pair, two separate CUDA copy streams and buffers, eight pairs per synchronize, repeated for at least 2 s. Direct sysfs link negotiation sampled at ~25 ms. PCIe speed is GT/s per lane.'))
summ=[]
for i in range(len(runs[0]['rows'])):
    group={'bytes':runs[0]['rows'][i]['bytes']}
    for col in ('h2d_bytes_per_s','d2h_bytes_per_s','duplex_bytes_per_s'):
        vals=[r['rows'][i][col]/1e9 for r in runs]
        group[col.replace('bytes_per_s','decimal_GBps')]=dict(min=min(vals),median=statistics.median(vals),max=max(vals),all_runs=vals)
    summ.append(group)
method='Five separate processes each run the unchanged project command scripts/b3_bench.py link in environment B. Sizes 64 KiB, 1, 16, 64 MiB. Each size uses two pinned host buffers, two device buffers, and separate H2D/D2H streams. Per upstream implementation H2D warms for 20 copies; each timed phase issues 20 copies (20 pairs for duplex), synchronizing before and after the whole batch and timing host wall time. Duplex counts both directions (2 x bytes per pair) and is not a per-direction number. Five raw rows per size; all bandwidths in decimal GB/s. The independent sustained-duplex PCIe sampler is separate from the five link runs.'
write('summary.json',dict(start=inventory['time'],end=now(),method=method,runs=runs,bandwidth=summ,loaded_link_states=sorted(loaded),gpu_idle=idle,host_baseline_memory=idle_host,host_end_memory=memory(),project_locked_bytes=registered['locked_bytes_reported'],gpu_sm=cmd_env['capability'],output_dir=str(out)))
print('complete',now(),'loaded link',sorted(loaded),flush=True)
print('bandwidth',json.dumps(summ),flush=True)
print('pin',registered['locked_bytes_reported'],'vmlck',before['memory']['self_status_bytes'],registered['observation']['memory']['self_status_bytes'],'host stat fields',[k for k in (pytorch['observation']['pytorch_host_allocator_stats'] or {}) if 'bytes' in k and k.endswith('.current')],flush=True)
