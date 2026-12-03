"""Observe one real Qwen cache block through a bounded CPU pool and file-backed tier.

Run one process per case, under the shared GPU flock; files stay in this experiment directory.
"""
import argparse
import ctypes
import mmap
import contextlib
import dataclasses
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from proj21_core.telemetry import Telemetry
from proj21_core.tiers import Tier
from proj21_hf.bench import Point, _sdpa_kernel
from proj21_hf.cache import TieredCache, TieredCacheError, build_allocator
from proj21_hf.tiering import HotnessTiering, TieringConfig

OUT=Path('/root/rivermind-data/CacheHorizon/runtime/3090-tiering')
REPO=Path('/root/rivermind-data/CacheHorizon/repo')
MODEL=Path('/root/rivermind-data/CacheHorizon/models/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca')
MiB=1<<20
CPU=10*MiB; BLOCK=16; CHUNK=32; NEW=6; GPU=4<<30
def stamp(): return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec='milliseconds')
def sha(buf): return hashlib.sha256(buf).hexdigest()
def tensor_bytes(t): return t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
def save(path, obj): path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def io_snapshot():
    def read(p):
        try: return Path(p).read_text().strip()
        except OSError: return None
    dev=os.stat(OUT).st_dev; major=os.major(dev); minor=os.minor(dev)
    proc={k:int(v) for k,v in (line.split(':') for line in read('/proc/self/io').splitlines())}
    cgroup=read('/sys/fs/cgroup/io.stat')
    disk=read(f'/sys/dev/block/{major}:{minor}/stat')
    block=None if disk is None else dict(read_ios=int(disk.split()[0]),read_512b_sectors=int(disk.split()[2]),write_ios=int(disk.split()[4]),written_512b_sectors=int(disk.split()[6]))
    return dict(at=stamp(),process_io=proc,mount_majmin=f'{major}:{minor}',mount_device_stat=block,cgroup_iostat=cgroup)
def delta(a,b,k):
    return None if a[k] is None or b[k] is None else {n:b[k][n]-x for n,x in a[k].items()}
def replicas(a,h):
    return [dict(tier=r.tier.value,version=r.version,state=r.state.value,location=str(r.location)) for r in a.replicas(h)]
def run(mode,level,length):
    case=f'{mode}-{level}-{length}'
    refbase=OUT/f'native-{length}.pt'
    torch.cuda.set_per_process_memory_fraction(GPU/torch.cuda.get_device_properties(0).total_memory,0)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    text='CacheHorizon records when a real block leaves the CPU memory pool and when file-backed keys and values are read for attention. '
    unit=tok.encode(text,add_special_tokens=False)
    ids=torch.tensor([(unit*((length+len(unit)-1)//len(unit)))[:length]],device='cuda')
    point=Point(method='native',model='qwen3-0.6b',prompt=length,new=NEW,attn='sdpa',sdpa_backend='efficient',checkpoint=str(MODEL),revision=MODEL.name)
    result=dict(case=case,started=stamp(),model=str(MODEL),seed_text=text,input_sha256=sha(tensor_bytes(ids)),prompt=length,new=NEW,chunk=CHUNK,block_tokens=BLOCK,dtype='bf16',backend='repo _sdpa_kernel efficient',gpu_total_allocator_limit_bytes=GPU)
    ssd=mode in ('three','three-bg','three-bg-cold','three-meter','three-bg-span')
    bg=mode in ('three-bg','three-bg-cold','three-meter','three-bg-span')
    with tempfile.TemporaryDirectory(prefix='work-'+case+'-',dir=OUT) as work, contextlib.ExitStack() as ctx:
        w=Path(work)
        telemetry=Telemetry('benchmark')
        witness={}; hnd={}; disk_writes={};disk_reads={}
        cpu_use={'live':0,'peak':0,'failed_reservations':0}
        if mode=='native':
            cache=DynamicCache(config=model.config)
        else:
            slots=1 if level=='B1' else 2
            res=(model.config.num_hidden_layers//2,) if level=='B3' else ()
            layout=dict(cpu_bytes=CPU,slot_bytes=slots*2*MiB,slots=slots,resident_bytes=len(res)*2*MiB,asynchronous=slots==2,device='cuda',slab_bytes=65536)
            alloc=build_allocator(**layout,coalesce_h2d=mode=='three-bg-span',ssd_workers=2 if bg else 0,ssd_max_inflight_bytes=2*65536 if bg else None,ssd_path=w/'kv.bin' if ssd else None,ssd_bytes=48*MiB if ssd else 0)
            tiering=HotnessTiering(TieringConfig(cpu_limit=CPU,slack_rows=1,interval=None),telemetry=telemetry)
            from proj21_hf.demand import DemandMeter
            meter=DemandMeter(length) if mode=='three-meter' else None
            cache=TieredCache(model.config.num_hidden_layers,alloc,level=level,block_tokens=BLOCK,tiering=tiering,resident=res,model=str(MODEL.parent.name),weights_revision=MODEL.name,tokenizer=MODEL.name,demand_meter=meter)
            cpu=alloc.backend(Tier.CPU)
            result['allocation_config']=dict(**layout,ssd_workers=2 if bg else 0,ssd_active_byte_budget=2*65536 if bg else None,policy_cpu_limit_bytes=CPU,resident_layers=list(res),cpu_pool_capacity_bytes=cpu.usage().capacity_bytes,host_arena_locked_bytes=cpu.pool.arena.locked_bytes,host_arena_is_pinned=cpu.pool.arena.pinned,ssd_capacity_bytes=48*MiB if ssd else 0)
            reserve,release=cpu.reserve,cpu.release
            def record_reserve(n):
                r=reserve(n)
                if r is None: cpu_use['failed_reservations']+=1
                else:
                    cpu_use['live']+=r.nbytes
                    cpu_use['peak']=max(cpu_use['peak'],cpu_use['live'])
                return r
            def record_release(r):
                release(r);cpu_use['live']-=r.nbytes
            ctx.enter_context(patch.object(cpu,'reserve',new=record_reserve));ctx.enter_context(patch.object(cpu,'release',new=record_release))
            if ssd:
                file=alloc.backend(Tier.SSD).store.file
                original_write,original_read=file.write_at,file.readinto_at
                def record_write(offset,data):
                    original_write(offset,data)
                    if hnd and 'attention_read' not in witness and len(disk_writes)<1024:
                        disk_writes.setdefault((offset,sha(data)),dict(time=time.monotonic_ns(),offset=offset,nbytes=len(data),sha256=sha(data)))
                def record_read(offset,buffer):
                    exact=(mode=='three-bg-cold' and 'before_file_read' in witness
                           and offset==witness['spill_published']['offset'] and 'single_extent_cold' not in witness)
                    if exact:
                        fd=file._fd; n=len(buffer)
                        def resident_pages():
                            with mmap.mmap(fd,n,access=mmap.ACCESS_COPY,offset=offset) as mapping:
                                addr=ctypes.addressof(ctypes.c_char.from_buffer(mapping))
                                pages=(n+mmap.PAGESIZE-1)//mmap.PAGESIZE
                                vec=(ctypes.c_ubyte*pages)()
                                if ctypes.CDLL(None,use_errno=True).mincore(ctypes.c_void_p(addr),ctypes.c_size_t(n),ctypes.byref(vec)):
                                    raise OSError(ctypes.get_errno(),'mincore')
                                return sum(b&1 for b in vec)
                        def thread_io():
                            return {k:int(v) for k,v in (s.split(':') for s in Path('/proc/thread-self/io').read_text().splitlines())}
                        os.fdatasync(fd)
                        cached=resident_pages()
                        os.posix_fadvise(fd,offset,n,os.POSIX_FADV_DONTNEED)
                        evicted=resident_pages()
                        io0=thread_io()
                    original_read(offset,buffer)
                    if exact:
                        io1=thread_io()
                        witness['single_extent_cold']=dict(offset=offset,nbytes=n,expected_pages=(n+mmap.PAGESIZE-1)//mmap.PAGESIZE,
                            pages_before=cached,pages_after_dontneed=evicted,pages_after_pread=resident_pages(),
                            reader_thread_kernel_read_bytes=io1['read_bytes']-io0['read_bytes'],
                            method='Controlled one-time fdatasync followed by extent-only DONTNEED immediately before the actual inference read. The delayed probe is functional evidence, not performance timing.')

                    if hnd and 'attention_read' not in witness and len(disk_reads)<1024:
                        disk_reads.setdefault((offset,sha(buffer)),dict(time=time.monotonic_ns(),offset=offset,nbytes=len(buffer),sha256=sha(buffer)))
                ctx.enter_context(patch.object(file,'write_at',new=record_write));ctx.enter_context(patch.object(file,'readinto_at',new=record_read))
                migrate,record=cache.engine.migrate,cache.engine._record
                def track_move(layer,h,src,dst):
                    if src==Tier.CPU and dst==Tier.SSD and not hnd:
                        info=alloc.info(h)
                        if info.valid_tokens==BLOCK:
                            hnd['h']=h; hnd['layer']=layer; hnd['start']=info.token_start;hnd['end']=info.token_end
                            witness['cpu_before']=dict(time=time.monotonic_ns(),namespace=h.namespace,index=h.index,generation=h.generation,layer=layer,start=info.token_start,end=info.token_end,sha256=sha(alloc.view(h,tier=Tier.CPU,token_start=info.token_start,token_end=info.token_end)),replicas=replicas(alloc,h))
                    return migrate(layer,h,src,dst)
                def track_record(p,t,d):
                    record(p,t,d)
                    if hnd.get('h')!=p.handle or t.state.name!='PUBLISHED': return
                    h=p.handle
                    if p.kind=='spill' and 'spill_published' not in witness:
                        ext=alloc.current(h,Tier.SSD)[0]
                        witness['spill_published']=dict(time=time.monotonic_ns(),tid=t.tid,nbytes=t.nbytes,offset=int(ext.location.location),replicas=replicas(alloc,h),cpu_replica_count=len(alloc.replicas(h,Tier.CPU)),current_tiers=[r.tier.value for r in alloc.current(h)])
                    if p.kind=='stage' and 'spill_published' in witness and 'cpu_staged' not in witness:
                        witness['cpu_staged']=dict(time=time.monotonic_ns(),tid=t.tid,sha256=sha(alloc.view(h,tier=Tier.CPU,token_start=hnd['start'],token_end=hnd['end'])),replicas=replicas(alloc,h))
                    if p.kind=='load' and d is not None and 'cpu_staged' in witness and 'gpu_load_demand' not in witness:
                        witness['gpu_load_demand']=dict(time=time.monotonic_ns(),tid=t.tid,nbytes=t.nbytes,current_tiers=[r.tier.value for r in alloc.current(h)])
                ctx.enter_context(patch.object(cache.engine,'migrate',new=track_move));ctx.enter_context(patch.object(cache.engine,'_record',new=track_record))
                submit_migration=alloc.submit_migration
                def stage_without_cpu(h,*args,**kwargs):
                    if h==hnd.get('h') and kwargs.get('source')==Tier.SSD and kwargs.get('to')==Tier.CPU and 'before_file_read' not in witness:
                        witness['before_file_read']=dict(time=time.monotonic_ns(),cpu_replica_count=len(alloc.replicas(h,Tier.CPU)),gpu_replica_count=len(alloc.replicas(h,Tier.GPU)),current_tiers=[r.tier.value for r in alloc.current(h)],replicas=replicas(alloc,h))
                    return submit_migration(h,*args,**kwargs)
                ctx.enter_context(patch.object(alloc,'submit_migration',new=stage_without_cpu))
                orig=ALL_ATTENTION_FUNCTIONS['sdpa']; get=ALL_ATTENTION_FUNCTIONS.get_interface
                def attended(module,q,k,v,mask,*args,**kw):
                    y=orig(module,q,k,v,mask,*args,**kw)
                    if module.layer_idx==hnd.get('layer') and 'gpu_load_demand' in witness and 'attention_read' not in witness:
                        lo,hi=hnd['start'],hnd['end']
                        packed=torch.stack((k[:,:,lo:hi],v[:,:,lo:hi])).permute(3,0,1,2,4)
                        witness['attention_read']=dict(time=time.monotonic_ns(),sha256=sha(tensor_bytes(packed)),q_tokens=q.shape[-2],key_tokens=k.shape[-2],kv_heads=k.shape[1])
                    return y
                def dispatch(*args,**kwargs):
                    f=get(*args,**kwargs)
                    return attended if f==orig else f
                ctx.enter_context(patch.object(ALL_ATTENTION_FUNCTIONS,'get_interface',new=dispatch))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(); begin=io_snapshot()
        try:
            with torch.inference_mode(),_sdpa_kernel(point):
                output=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),cache=cache,prefill_chunk_size=CHUNK,disable_compile=True,do_sample=False,num_beams=1,max_new_tokens=NEW,eos_token_id=None,pad_token_id=0,return_dict_in_generate=True,output_logits=True)
            torch.cuda.synchronize()
            if mode!='native': cache.flush()
            result['outcome']='ok'
            new=output.sequences[0,length:].tolist()
            assert len(new)==NEW and len(output.logits)==NEW
            logits=torch.stack([r.detach().cpu() for r in output.logits])
            if mode=='native':
                torch.save(dict(tokens=new,logits=logits),refbase)
            else:
                ref=torch.load(refbase,weights_only=True)
                result['native_comparison']=dict(tokens_match=new==ref['tokens'],all_logits_bitwise_equal=torch.equal(logits,ref['logits']),per_step_logits_equal=[torch.equal(x,y) for x,y in zip(logits,ref['logits'])],max_abs=(logits-ref['logits']).abs().max().item(),num_values=logits.numel(),reference=str(refbase))
            result.update(generated_ids=new,logits_sha256=sha(tensor_bytes(logits)))
        except TieredCacheError as e:
            result.update(outcome='cpu_capacity_exhausted' if 'CPU master tier is full' in str(e) else 'tiered_cache_error',error=str(e))
        finally:
            completed=io_snapshot()
            result['gpu_peak_allocated_bytes']=torch.cuda.max_memory_allocated()
            result['io_before']=begin;result['io_after_generation']=completed
            result['process_io_during_generation']=delta(begin,completed,'process_io');result['mount_io_during_generation']=delta(begin,completed,'mount_device_stat')
            if mode!='native':
                result['gpu_slot_counters']=cache.slots.counters()
                result['cache_stats']=dataclasses.asdict(cache.stats());result['policy']=dict(tiering.counts);result['telemetry']=telemetry.counters()
                result['cpu_physical_reservations']=dict(cpu_use); result['cpu_at_finish_backend_bytes']=cpu.usage().allocated_bytes
                if ssd:
                    result['file_stats']=dataclasses.asdict(file.stats());result['file_path']=str(file.path)
                    file.sync(); synced=io_snapshot();result['after_explicit_file_sync']=synced;result['process_io_after_sync_delta']=delta(completed,synced,'process_io');result['mount_io_after_sync_delta']=delta(completed,synced,'mount_device_stat')
                    if 'spill_published' in witness:
                        key=(witness['spill_published']['offset'],witness['cpu_before']['sha256'])
                        witness['file_write']=disk_writes.get(key); witness['file_read']=disk_reads.get(key)
                    result['witness']=witness
                    digest=witness.get('cpu_before',{}).get('sha256')
                    result['witness_pass']=bool(digest and all((witness.get(n) or {}).get('sha256')==digest for n in ('file_write','file_read','cpu_staged','attention_read')) and witness.get('spill_published',{}).get('cpu_replica_count')==0 and witness.get('before_file_read',{}).get('current_tiers')==[Tier.SSD.value] and witness['before_file_read']['gpu_replica_count']==witness['before_file_read']['cpu_replica_count']==0 and 'gpu_load_demand' in witness)
                    if result['witness_pass']:
                        seq=('cpu_before','file_write','spill_published','before_file_read','file_read','cpu_staged','gpu_load_demand','attention_read')
                        times=[witness[n]['time'] for n in seq]
                        result['witness_pass']=all(a < b for a,b in zip(times,times[1:]))
                if meter is not None:
                    result['demand_meter']=dict(aborted=meter.aborted,phases=meter.summary(),rows=meter.rows)
                cache.release();alloc.check_invariants()
                result['cpu_after_release_bytes']=cpu.usage().allocated_bytes
                if ssd: alloc.backend(Tier.SSD).close()
        result['ended']=stamp()
        result['mount']=subprocess.check_output(['findmnt','-no','SOURCE,FSTYPE,MAJ:MIN,OPTIONS','-T',str(OUT)],text=True).strip()
        save(OUT/(case+'.json'),result)
    print(case,result['outcome'],result.get('native_comparison'),result.get('witness_pass'),result.get('cpu_physical_reservations'),flush=True)
    if mode=='native': return
    if mode=='two' and length==128: assert result['outcome']=='cpu_capacity_exhausted',result['outcome']
    else:
        assert result['outcome']=='ok' and result['native_comparison']['all_logits_bitwise_equal'] and result['native_comparison']['tokens_match']
        if ssd: assert result['witness_pass'],result['witness']
        if mode=='three-bg-cold':
            cold=result['witness']['single_extent_cold']
            assert cold['pages_after_dontneed']==0 and cold['pages_after_pread']==cold['expected_pages']
            assert cold['reader_thread_kernel_read_bytes']>=cold['nbytes']
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['native','two','three','three-bg','three-bg-cold','three-meter','three-bg-span']);ap.add_argument('level',choices=['B1','B2','B3']);ap.add_argument('length',type=int)
    ns=ap.parse_args();run(ns.mode,ns.level,ns.length)
