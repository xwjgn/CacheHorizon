"""Measure QD1 direct I/O on a new, disposable file on the project volume (Linux)."""
import datetime, json, math, mmap, os, random, statistics, subprocess, tempfile, time
from pathlib import Path

OUT = Path(__file__).resolve().parent
MIB = 2**20
FILE_BYTES = 1024 * MIB
SEED = 20261202
def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def text_file(path):
    f = Path(path)
    return f.read_text().strip() if f.exists() else None
def pct(samples, fraction):
    ordered = sorted(samples)
    return ordered[math.ceil(len(ordered) * fraction) - 1]
def run_io(fd, payload, offsets, size, write, repeat, name):
    operation = os.pwritev if write else os.preadv
    samples = []
    start = time.perf_counter_ns()
    for offset in offsets:
        buf = payload[(offset // size + repeat) % len(payload)][:size]
        tick = time.perf_counter_ns()
        done = operation(fd, [buf], offset)
        samples.append((time.perf_counter_ns() - tick) / 1000)
        if done != size: raise IOError(f'short I/O at {offset}: {done}/{size}')
    elapsed = (time.perf_counter_ns() - start) / 1e9
    sync_start = time.perf_counter()
    if write: os.fdatasync(fd)
    flush = (time.perf_counter()-sync_start) if write else 0.0
    count = len(samples)
    return dict(case=name, repetition=repeat, ios=count, block_bytes=size, bytes=count*size, seconds=elapsed,
                mib_s=count*size/MIB/elapsed, iops=count/elapsed, end_fdatasync_s=flush,
                mib_s_including_fdatasync=count*size/MIB/(elapsed+flush),
                io_latency_us=dict(p50=pct(samples,.5),p95=pct(samples,.95),p99=pct(samples,.99)))
def main():
    n = os.stat(OUT).st_dev
    majmin=f'{os.major(n)}:{os.minor(n)}'; node=Path('/sys/dev/block')/majmin
    devices=[]
    def descend(path):
        slaves=list((path/'slaves').glob('*'))
        if slaves:
            for sub in slaves: descend(sub.resolve())
        else:
            devices.append(dict(name=path.name,model=text_file(path/'device/model'),rotational=text_file(path/'queue/rotational'),sysfs_path=str(path.resolve())))
    descend(node.resolve())
    meta=dict(start_utc=utc(), filesystem=subprocess.check_output(['findmnt','-n','-T',str(OUT),'-o','FSTYPE,SOURCE,TARGET'],text=True).strip(),
              majmin=majmin,backing_devices=devices,queue_depth=1,file_bytes=FILE_BYTES,direct=True,
              seed=SEED,repetitions=3,cgroup_io_max=text_file('/sys/fs/cgroup/io.max'),
              method='Linux O_DIRECT, single blocking preadv/pwritev; 1 GiB sequential, 4096 random 4 KiB ops and 2048 random 64 KiB ops; fdatasync once per write case; nearest-rank operation latency',
              workload='32 precomputed pseudorandom 1MiB payloads, reused; dedicated allocated file; no raw block-device writes')
    rows=[]
    rng=random.Random(SEED)
    with tempfile.TemporaryDirectory(prefix='.volume-io-',dir=OUT) as temp:
        filename=Path(temp)/'bench.bin'
        fd=os.open(filename,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_DIRECT,0o600)
        try:
            os.posix_fallocate(fd,0,FILE_BYTES)
            with mmap.mmap(-1, 32*MIB) as bank, mmap.mmap(-1,MIB) as rb:
                bank[:]=rng.randbytes(32*MIB)
                writes=[memoryview(bank)[i*MIB:(i+1)*MIB] for i in range(32)]
                reads=[memoryview(rb)]
                try:
                    for rep in range(1,4):
                        for label,size,count in [('seq1m',MIB,FILE_BYTES//MIB),('rand64k',65536,2048),('rand4k',4096,4096)]:
                            offsets=range(0,FILE_BYTES,size) if label.startswith('seq') else [i*size for i in rng.sample(range(FILE_BYTES//size),count)]
                            rows.append(run_io(fd,writes,offsets,size,True,rep,label+'_write'))
                            for offset in [offsets[0],offsets[len(offsets)//2],offsets[-1]]:
                                assert os.preadv(fd,[reads[0][:size]],offset)==size
                                assert reads[0][:size]==writes[(offset//size+rep)%len(writes)][:size]
                            rows.append(run_io(fd,reads,offsets,size,False,rep,label+'_read'))
                finally:
                    for v in writes+reads: v.release()
        finally: os.close(fd)
    meta.update(end_utc=utc(),test_file_removed=not filename.exists())
    summaries={}
    for case in dict.fromkeys(row['case'] for row in rows):
        runs=[r for r in rows if r['case']==case]
        summaries[case] = {k:statistics.median(r[k] for r in runs) for k in ('mib_s','iops','mib_s_including_fdatasync')}
        summaries[case]['p95_us_median']=statistics.median(r['io_latency_us']['p95'] for r in runs)
    result=dict(metadata=meta, runs=rows, medians=summaries)
    (OUT/'volume.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'devices':devices,'rates':summaries,'removed':not filename.exists()}))
if __name__=='__main__': main()
