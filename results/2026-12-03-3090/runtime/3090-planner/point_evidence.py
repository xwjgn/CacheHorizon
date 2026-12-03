"""Fail-closed evidence checks for the pinned RTX 3090 4B planner study.

A returned 'ok' certifies the configured PyTorch allocator budget. Additional
whole-card samples must be evaluated separately; a sampled excess invalidates
a hard-card-budget claim. CUDA and the model are never initialized here.
"""
from array import array
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path('/root/rivermind-data/CacheHorizon')
FOUR = ROOT / 'runtime/3090-4b'
SNAP = FOUR / 'run-source'
SOURCE = 'runtime/3090-4b/run-source/SOURCE.json'
SOURCE_SHA = 'c0289fe6fbfec22bd17864482799a2da83b85bae769b11a5244a2eb7c6e089fc'
MODEL_SHA = '05b35c8b7cd651f03b5a1abeb952e2297bb0c894ed69a7e4617ea05518c9b752'
PROMPT_META_SHA = 'ef7000eafe771791c60da1110c439c95de09f6871ee429acc8b2047d7dfe6cae'
REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
MODEL = ROOT / 'models/Qwen3-4B-Instruct-2507' / REV
PROMPT = FOUR / 'prompt-source.txt'
ENV = {'gpu':'NVIDIA GeForce RTX 3090','capability':'8.6','cuda_available':True,
       'torch':'2.9.1+cu128','transformers':'5.24.1','cuda':'12.8','python':'3.12.16'}
sys.path.insert(0, str(SNAP/'src'))
from proj21_hf.bench import Point, resident_layers
from proj21_hf.residency import Geometry, traffic_of


class EvidenceError(ValueError):
    """A row cannot be used as evidence for this measurement contract."""


def require(condition, reason):
    if not condition:
        raise EvidenceError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest():
    require(digest(ROOT/SOURCE) == SOURCE_SHA, 'frozen SOURCE.json changed')
    for rel, expected in json.loads((ROOT/SOURCE).read_text())['files'].items():
        require(digest(SNAP/rel) == expected, f'frozen source file changed: {rel}')
    return SOURCE_SHA


@lru_cache(maxsize=4)
def _ids(identities):
    from tokenizers import Tokenizer
    require(digest(FOUR/'checkpoint-manifest.json') == MODEL_SHA, 'checkpoint manifest changed')
    manifest = json.loads((FOUR/'checkpoint-manifest.json').read_text())
    require(manifest['revision'] == manifest['tokenizer_revision'] == REV, 'checkpoint/tokenizer revision')
    for f in manifest['files']:
        local = MODEL/f['path']
        require(local.stat().st_size == f['size'], f"checkpoint file size: {f['path']}")
        if f['path'] == 'tokenizer.json':
            require(digest(local) == f['verified_sha256'], 'tokenizer file digest')
    require(digest(FOUR/'prompt-source.json') == PROMPT_META_SHA, 'corpus manifest changed')
    require(digest(PROMPT) == json.loads((FOUR/'prompt-source.json').read_text())['sha256'], 'frozen corpus digest')
    ids = array('q',Tokenizer.from_file(str(MODEL/'tokenizer.json')).encode(
        PROMPT.read_text(encoding='utf-8'),add_special_tokens=False).ids)
    if sys.byteorder != 'little':
        ids.byteswap()
    return ids


def input_digest(length):
    paths = (FOUR/'checkpoint-manifest.json', FOUR/'prompt-source.json', PROMPT, MODEL/'tokenizer.json')
    ids = _ids(tuple((p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns) for p in paths))
    require(len(ids) >= length, 'frozen corpus is too short')
    return hashlib.sha256(ids[:length].tobytes()).hexdigest()


def _finite(value):
    return type(value) in (float,int) and math.isfinite(value) and value >= 0


def _close(left,right):
    return math.isclose(left,right,rel_tol=1e-6,abs_tol=1e-7)


def _check_transfers(run, point):
    layout = run['layout']
    forwards = layout['forwards']
    pre = layout['prefill_forwards']
    require(isinstance(pre,int) and 0 < pre <= len(forwards), 'invalid prefill boundary')
    require(all(type(v) is int and v>0 for v in forwards) and sum(forwards[:pre])==point.prompt
            and forwards[pre:]==[1]*(point.new-1), 'wrong prefill/decode schedule')
    if point.method not in ('B2','B3'):
        return
    resident = tuple(resident_layers(point.resident,36)) if point.method=='B3' else ()
    require(tuple(layout['resident']) == resident and layout['streaming_layers']==36-len(resident),
            'wrong resident set or streaming layers')
    geo = Geometry(layers=36, bytes_per_token=4096, block_tokens=point.block_tokens)
    require(layout['bytes_per_token']==geo.bytes_per_token and layout['block_bytes']==geo.block_bytes,
            'wrong 4B KV geometry')
    expected = asdict(traffic_of(geo,forwards,pre,len(resident)))
    require(layout['traffic']==expected, 'scheduled traffic prediction disagrees with frozen geometry')
    stats = run['stats_total']
    counters = run['counters_total']
    h2d = expected['h2d_prefill']+expected['h2d_decode']
    d2h = expected['d2h_prefill']+expected['d2h_decode']
    require(stats['load_bytes']==h2d and stats['writeback_bytes']==d2h,'logical traffic mismatch')
    require(stats['wasted_prefetch_bytes']>=0 and counters['bytes_h2d']==h2d+stats['wasted_prefetch_bytes']
            and counters['bytes_d2h']==d2h, 'physical traffic mismatch')
    for field in ('load_bytes','writeback_bytes'):
        require(run['stats_prefill'][field]+run['stats_decode'][field]==stats[field],
                f'phase totals disagree for {field}')


def _oom_cause(message, budget, initial_free):
    def parse(pattern):
        m = re.search(pattern,message,re.I)
        if m is None:return None
        return float(m[1])*{'kib':2**10,'mib':2**20,'gib':2**30}[m[2].lower()]
    amount = r'([0-9]+(?:\.[0-9]+)?)\s*(KiB|MiB|GiB)'
    requested=parse(r'Tried to allocate '+amount)
    physical=parse(r'of which '+amount+r' is free')
    allowed=parse(amount+r' allowed')
    if not isinstance(message,str) or 'CUDA out of memory' not in message:
        return False
    return (initial_free >= budget and requested is not None and physical is not None and requested<=physical
            and allowed is not None and abs(allowed-budget)<=max(16*2**20,budget*0.005))


def validate(row, config, *, require_frozen=True, allow_live_calibration=False):
    """Return status ok/oom/inconclusive or raise EvidenceError for a protocol violation.

    tokens_sha256 is a one-element list for stable successful repeats. Raw
    success with unstable repeats is inconclusive. Physical whole-card pass
    is only a sampled bound, never an assertion about unobserved instants.
    """
    try:
        return _validate(row,config,require_frozen,allow_live_calibration)
    except EvidenceError:
        raise
    except (KeyError,IndexError,TypeError,ValueError,OSError,OverflowError) as exc:
        raise EvidenceError(f'malformed or unverifiable evidence: {exc}') from exc


def _validate(row, config, require_frozen, allow_live):
    expected = Point(**config)
    require(row['point']==asdict(expected),'stored Point differs from complete expected Point')
    require(expected.model=='qwen3-4b-2507' and expected.revision==REV
            and expected.checkpoint==str(MODEL) and expected.prompt_file==str(PROMPT),
            'unexpected model or corpus path')
    require(expected.dtype=='bfloat16' and expected.device=='cuda' and expected.attn=='sdpa'
            and expected.sdpa_backend=='efficient','unexpected numerical execution conditions')
    require(all(row['env'].get(k)==v for k,v in ENV.items()),'wrong GPU/software environment')
    total=row['env']['gpu_total_bytes']; budget=expected.budget_bytes
    require(type(budget) is int and 0 < budget <= total and row['device_total_bytes']==total,'invalid memory budget')
    source=source_digest()
    tagged=row.get('runner_source')==SOURCE and row.get('runner_source_sha256')==source
    training=(expected.method in ('B3','B2') and expected.new==8 and expected.repeats==1 and
              expected.layer_events and budget==20*2**30 and
              (expected.prompt,expected.chunk) in ((4096,512),(4096,2048),(8192,512),(8192,2048),(8192,4096),
                                                  (12288,1024),(12288,4096)))
    if not tagged:
        require((not require_frozen or allow_live) and allow_live and training
                and row.get('runner_source_sha256') in (None,source)
                and row.get('runner_source') in (None,SOURCE), 'frozen runner attestation missing or wrong')
    basis='frozen' if tagged else 'historical_training_without_at_run_source_digest'
    result=dict(status='inconclusive', reason=None, source=basis, input_sha256=None, tokens_sha256=[],
                e2e=None, ttft=None, peak_reserved_bytes=None, peak_allocated_bytes=None,
                card_budget='not_sampled', card_peak_sampled_bytes=None)
    obs=row.get('observed') or {}
    card=obs.get('card_used_sampled_peak_mib')
    if card is not None:
        require(type(card) in (float,int) and card>0 and obs.get('card_samples',0)>0,'invalid card samples')
        result['card_peak_sampled_bytes']=card*2**20
        result['card_budget']='sampled_within' if card*2**20<=budget else 'sampled_over'
    if row.get('outcome') not in ('ok','oom'):
        result['reason']='execution_'+str(row.get('outcome'))
        return result
    prov=row.get('provenance') or {}
    if not prov and row['outcome']=='oom':
        result['reason']='oom_before_input_identity'
        return result
    original=input_digest(expected.prompt)
    require(prov.get('weights')=='checkpoint' and prov.get('model_revision')==prov.get('tokenizer_revision')==REV
            and prov.get('input_source')=='utf8_file' and prov.get('input_ids_sha256')==original,
            'input/tokenizer/weights provenance differs from independent frozen corpus encoding')
    result['input_sha256']=original
    initial=row['device_free_bytes_at_start']
    require(isinstance(initial,int) and 0<initial<=total, 'invalid free VRAM')
    if row['outcome']=='oom':
        if _oom_cause(row.get('error',''),budget,initial):
            result.update(status='oom',reason='cuda_allocator_oom_at_requested_budget')
        else:
            result['reason']='oom_with_unattributed_budget_or_device_pressure'
        return result
    runs=row['runs']
    require(len(runs)==expected.repeats and expected.repeats>0, 'missing successful repetitions')
    hashes=set()
    for run in runs:
        times=run['token_seconds']
        require(len(times)==expected.new and all(_finite(t) for t in times)
                and all(a <= b for a,b in zip(times,times[1:])), 'incomplete generation or invalid timings')
        require(_finite(run['e2e_seconds']) and run['e2e_seconds']>0 and _close(times[-1],run['e2e_seconds'])
                and _close(times[0],run['ttft_seconds']) and _close(times[-1]-times[0],run['decode_seconds']),
                'inconsistent wall-clock fields')
        if expected.new>1:
            require(_finite(run['tpot_seconds']) and _close(run['tpot_seconds'],run['decode_seconds']/(expected.new-1)),
                    'wrong decode length/timing')
        peak=run['peak_allocated_bytes']; reserve=run['peak_reserved_bytes']
        require(isinstance(peak,int) and isinstance(reserve,int) and 0<row['weights_bytes']<=peak<=reserve<=total,
                'invalid CUDA memory observations')
        require(reserve<=budget, 'observed CUDA allocator peak exceeds requested budget')
        require(re.fullmatch(r'[0-9a-f]{64}',run['tokens_sha256']) is not None,'missing output hash')
        hashes.add(run['tokens_sha256'])
        _check_transfers(run,expected)
    result.update(peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in runs),
                  peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in runs),tokens_sha256=sorted(hashes))
    if len(hashes)!=1:
        result['reason']='unstable_generated_tokens'
        return result
    result.update(status='ok', e2e=statistics.median(r['e2e_seconds'] for r in runs),
                  ttft=statistics.median(r['ttft_seconds'] for r in runs))
    return result
