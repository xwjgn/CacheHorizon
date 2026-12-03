"""Summarize only named official cases; probe-development diagnostics are excluded."""
from pathlib import Path
import datetime as dt,hashlib,json,subprocess
root=Path('/root/rivermind-data/CacheHorizon/runtime/3090-tiering')
repo=Path('/root/rivermind-data/CacheHorizon/repo')
def read(path): return json.loads(path.read_text())
files=['native-B2-32','native-B2-128','two-B2-32']+[f'{m}-{l}-128' for l in ('B1','B2','B3') for m in ('two','three')]+['three-bg-B2-128','three-bg-cold-B2-128','three-meter-B3-128']
rows=[]
for c in files:
    d=read(root/(c+'.json'))
    r=dict(case=c,generation=d['outcome'],peak_gpu_bytes=d['gpu_peak_allocated_bytes'],witness_pass=d.get('witness_pass'),cpu_capacity=d.get('allocation_config',{}).get('cpu_pool_capacity_bytes'),cpu_peak=d.get('cpu_physical_reservations',{}).get('peak'),cpu_after_release=d.get('cpu_after_release_bytes'),native_comparison=d.get('native_comparison'),file_stats=d.get('file_stats'),file_traffic_from_cache={k:v for k,v in d.get('cache_stats',{}).items() if k in ('stages','spills','stage_bytes','spill_bytes','promotion_bytes')},kernel_process_io=d['process_io_during_generation'],mount_device_io=d['mount_io_during_generation'],process_flush_io=d.get('process_io_after_sync_delta'),mount_flush_io=d.get('mount_io_after_sync_delta'))
    if r['witness_pass'] is not None:
        assert r['witness_pass']
        w=d['witness']; r['witness_identity']={k:w['cpu_before'][k] for k in ('layer','index','generation','namespace','start','end','sha256')};r['witness_offset']=w['spill_published']['offset']
    if 'demand_meter' in d: r['demand_phases']=d['demand_meter']['phases']
    if 'single_extent_cold' in d.get('witness',{}): r['single_extent_cold']=d['witness']['single_extent_cold']
    if c.startswith('three'):
        assert r['native_comparison']['all_logits_bitwise_equal'] and r['cpu_peak']<=r['cpu_capacity'] and r['cpu_after_release']==0
    if c.startswith('two') and c.endswith('128'): assert r['generation']=='cpu_capacity_exhausted'
    rows.append(r)
sources=['src/proj21_storage/aio.py','src/proj21_storage/ssd_backend.py','src/proj21_hf/cache.py','src/proj21_hf/transfer.py','src/proj21_hf/tiering.py','tests/unit/test_ssd_aio.py','tests/integration/hf/test_tiering.py','src/proj21_hf/demand.py','tests/unit/test_demand_meter.py']
audit=dict(at=dt.datetime.now().astimezone().isoformat(),base_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),actual_source_sha256={f:hashlib.sha256((repo/f).read_bytes()).hexdigest() for f in sources})
audit['actual_experiment_sha256']={f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ('verify_three_tiers.py','verify_cold_io.py','run.sh')}
audit['guide']='../../repo/docs/3090_TIERING.md'
audit['cases']=rows
audit['cold_io']=read(root/'cold-io.json')
audit['claims']={
    'scope':'Single RTX3090, real Qwen3-0.6B c1899de..., BF16, repository pinned efficient SDPA. One request, 128 input plus 6 generated, block=16, prefill chunk=32. Identical per-process CUDA allocator limit 4 GiB and per-mode paired slot/resident settings. Both two/three tier have a physically bounded pinned CPU pool of 10 MiB. 48 MiB ext4 file for three tier only. No inference speedup/long-context claim.',
    'routing':'B1 one slot and synchronous incremental GPU writeback; B2 two streaming GPU slots with async CUDA transfer/prefetch; B3 also pins layer 14 on GPU. Optional HotnessTiering chooses CPU versus file for streaming blocks, including transient stage space; B3 resident layer stays on device. The current measured B cases use bounded CPU and a FIFO file backend by default. Dedicated three-bg B2 repeats with two background file workers and 128KiB active byte dispatch budget; caller can submit ranked operations, B defaults FIFO within eligible operations. Demand/source completion remains different from asynchronous dispatch.',
    'witness':'The CPU-before hash of a sealed block, payload passed to the successful file write, payload returned by the file read at the same offset, staged CPU replica and K/V used by Qwen attention match. The optional prefetch GPU copy may outlive spill publication; just before demand staging of the same block, the allocator has SSD only with both CPU and GPU physical replica counts zero.',
    'io':'The kernel may satisfy regular generation from the filesystem page cache: file transfers count logical payload. Process /proc/self/io, cgroup.io.stat and ext4 dm device stats include independent kernel accounting; file sync after inference is recorded separately. Independent cold-io.json evicts only its dedicated file pages and verifies actual device-layer reads. Cloud physical media and per-tenant exclusive raw device tier are unverified.',
    'faults':'CPU-only ColdBlocksOnSsd (8 existing tests), threaded backend and HF suite (16 tests) logged. Includes injected spill errors/stage EOF, cancellation for queued work, overlapping workers with bounded dispatch, close waiting for active I/O, and actual block reclaim after release. No host-global cache drop.'}
(root/'summary.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
for r in rows:
 if r['file_stats']:
  print(r['case'],r['file_stats'],r['kernel_process_io']['read_bytes'],r['kernel_process_io']['write_bytes'],r['mount_device_io'],r['process_flush_io']['write_bytes'])
