"""Measure QD1/QD4/QD8 bounded mixed 64-KiB O_DIRECT file reads and writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, mmap, os, random, statistics, tempfile, time
out=Path(__file__).resolve().parent
size=65536; count=8192; cases=[]; seed=30901203
with tempfile.TemporaryDirectory(prefix=".qdepth-",dir=out) as folder:
    filename=Path(folder)/"extent.bin"
    fd=os.open(filename,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_DIRECT,0o600)
    bank=mmap.mmap(-1,4*2**20);bank[:]=random.Random(seed).randbytes(len(bank))
    try:
        for pos in range(0,size*count,len(bank)):
            assert os.pwritev(fd,[bank],pos)==len(bank)
        os.fdatasync(fd)
        for qd in (1,4,8):
            for repeat in range(3):
                rng=random.Random(seed+repeat)
                order=rng.sample(range(count),4096)
                writes=set(rng.sample(order,1229))
                starts=time.perf_counter()
                def segment(worker):
                    samples={'read':[],'write':[]}
                    with mmap.mmap(-1,size) as buf:
                        buf[:]=bank[worker*size:(worker+1)*size]
                        for block in order[worker::qd]:
                            write=block in writes
                            if write: buf[:]=bank[worker*size:(worker+1)*size]
                            t=time.perf_counter_ns()
                            n=(os.pwritev if write else os.preadv)(fd,[buf],block*size)
                            samples['write' if write else 'read'].append((time.perf_counter_ns()-t)/1e3)
                            assert n==size
                    return samples
                with ThreadPoolExecutor(qd) as workers: samples=list(workers.map(segment,range(qd)))
                os.fdatasync(fd);wall=time.perf_counter()-starts
                record=dict(depth=qd,repetition=repeat,total_mib_s=len(order)*size/2**20/wall,total_iops=len(order)/wall)
                for kind in ('read','write'):
                    vals=sorted(t for part in samples for t in part[kind]);record[kind]={'count':len(vals),'p50_us':statistics.median(vals),'p95_us':vals[(95*len(vals)+99)//100-1],'p99_us':vals[(99*len(vals)+99)//100-1]}
                with mmap.mmap(-1,size) as verify:
                    for block in sorted(writes)[:8]:
                        worker=order.index(block)%qd
                        assert os.preadv(fd,[verify],block*size)==size and verify[:]==bank[worker*size:(worker+1)*size]
                cases.append(record)
    finally: bank.close();os.close(fd)
result=dict(block_bytes=size,volume_bytes=size*count,seed=seed,write_count=1229,io_count=4096,method='One blocking direct-I/O issuer per worker; QD is maximum concurrent syscalls. Wall interval includes thread setup and terminal fdatasync. Each run verifies eight written blocks.',file_removed=not filename.exists(),cases=cases)
(out/'mixed-volume.json').write_text(json.dumps(result,indent=2)+'\n')
for qd in (1,4,8):
 print('mixed max QD',qd,'median MiB/s',round(statistics.median(c['total_mib_s'] for c in cases if c['depth']==qd),1))
