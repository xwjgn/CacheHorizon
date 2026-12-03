"""File-scoped eviction plus real ext4 write/read; no global cache evictions."""
import ctypes,hashlib,json,mmap,os,statistics,tempfile,threading,time
from pathlib import Path
from unittest.mock import patch
from proj21_storage.aio import AsyncSsdBackend
from proj21_core.tiers import IoStatus
root=Path('/root/rivermind-data/CacheHorizon/runtime/3090-tiering')
def io():
    p={k:int(v) for k,v in (line.split(':') for line in Path('/proc/self/io').read_text().splitlines())}
    st=os.stat(root).st_dev
    dev=f'{os.major(st)}:{os.minor(st)}'
    cg={}
    for line in Path('/sys/fs/cgroup/io.stat').read_text().splitlines():
        if line.split()[0]==dev:
            cg={k:int(v) for k,v in (item.split('=') for item in line.split()[1:] if '=' in item)}
    sys=Path('/sys/dev/block')/dev/'stat'
    fields=sys.read_text().split() if sys.is_file() else None
    return dict(process=p,dev=dev,cgroup_device=cg,device_stat=None if fields is None else dict(rbytes=int(fields[2])*512,wbytes=int(fields[6])*512,rios=int(fields[0]),wios=int(fields[4])))
def dif(a,b):
    return {k:None if not a[k] or not b[k] else {key:b[k].get(key,0)-val for key,val in a[k].items()} for k in ('process','cgroup_device','device_stat')}
def resident(f,n):
    libc=ctypes.CDLL(None,use_errno=True)
    with mmap.mmap(f,n,access=mmap.ACCESS_COPY) as mapping:
        addr=ctypes.addressof(ctypes.c_char.from_buffer(mapping));pages=(n+mmap.PAGESIZE-1)//mmap.PAGESIZE
        v=(ctypes.c_ubyte*pages)()
        if libc.mincore(ctypes.c_void_p(addr),ctypes.c_size_t(n),ctypes.byref(v)):
            raise OSError(ctypes.get_errno(),'mincore')
        return sum(x&1 for x in v)
n=16<<20
with tempfile.TemporaryDirectory(dir=root,prefix='direct-observation-') as folder:
    f=Path(folder)/'calibration.bin'
    b=AsyncSsdBackend.create(f,n,workers=1,max_inflight_bytes=n)
    reservation=b.reserve(n)
    payload=hashlib.shake_256(b'CacheHorizon cold verified extent v1').digest(n)
    result=bytearray(n); gate=threading.Event(); release=threading.Event()
    write=b.store.file.write_at
    def blocked(offset,data):
        gate.set()
        if not release.wait(10): raise TimeoutError("probe gate timed out")
        write(offset,data)
    with patch.object(b.store.file,'write_at',new=blocked):
        before=io(); t=time.perf_counter_ns(); op=b.submit_write(reservation,payload);submit_ns=time.perf_counter_ns()-t
        assert gate.wait(2); poll_ns=[]
        for i in range(500):
            t=time.perf_counter_ns(); done=b.poll_completions();poll_ns.append(time.perf_counter_ns()-t)
            assert not done
        release.set(); b.wait(op); [c]=b.poll_completions(); assert c.status is IoStatus.DONE
    with f.open('rb',buffering=0) as probe:
        os.fdatasync(probe.fileno());after_write=io();cached=resident(probe.fileno(),n)
        os.posix_fadvise(probe.fileno(),0,n,os.POSIX_FADV_DONTNEED)
        after_evict=resident(probe.fileno(),n); before_read=io()
        read_op=b.submit_read(reservation,result); b.wait(read_op); [c]=b.poll_completions()
        assert c.status is IoStatus.DONE and result==payload
        after_read=io()
        after_refill=resident(probe.fileno(),n)
    b.release(reservation);b.close()
got=dif(before_read,after_read)
out=dict(size_bytes=n,same_digest=hashlib.sha256(result).hexdigest(),same_bytes=result==payload,
         source='dedicated disposable extent file on same ext4 data mount as model; 16 MiB independent of inference, buffered I/O followed by file-scoped sync/DONTNEED, no global cache drop; dm/cgroup are logical device counters, physical medium not directly identified',
         pages=n//mmap.PAGESIZE,page_bytes=mmap.PAGESIZE,pages_after_fdatasync=cached,pages_after_file_dontneed=after_evict,pages_after_read=after_refill,
         write=dif(before,after_write),read=got,observations=dict(before_write=before,after_fdatasync=after_write,before_read=before_read,after_read=after_read),submit_wall_ns=submit_ns,
         poll_while_worker_gated=dict(samples=len(poll_ns),median_ns=statistics.median(poll_ns),max_ns=max(poll_ns),all_returned_without_completion=True),
         cold_read_confirmed=(after_evict==0 and after_refill==n//mmap.PAGESIZE and got['process']['read_bytes']>=n))
(root/'cold-io.json').write_text(json.dumps(out,indent=2)+'\n')
print('cold',out['cold_read_confirmed'],'pages',cached,after_evict,after_refill,'read',got,'poll',out['poll_while_worker_gated'])
