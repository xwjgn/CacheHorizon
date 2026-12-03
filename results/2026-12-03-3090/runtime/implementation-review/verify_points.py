"""Audit archived runs on a frozen experimental tree. Preserves negative outcomes."""
from collections import defaultdict
import json
from pathlib import Path
import runpy
import argparse
from statistics import median

out = Path(__file__).resolve().parent
runtime = out.parent
repo = runtime.parent / 'repo'
compact = runpy.run_path(str(repo/'results/2026-12-02-b3-5060ti/tools/compact2.py'))

def audit(files, *, interim=False):
    groups = defaultdict(lambda: defaultdict(set))
    points = {}
    for path in sorted(set(files)):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            if interim and path.stat().st_size == 0:
                continue
            raise
        if 'point' not in data or 'outcome' not in data:
            continue
        p = data['point']
        key = str(path.relative_to(runtime))
        points[key] = {'outcome':data['outcome']}
        if data['outcome'] != 'ok':
            points[key]['error'] = data.get('error')
            continue
        r = data['runs']
        if len(r) != p['repeats'] or not r:
            raise ValueError(f'{key}: incomplete repetitions')
        identity = compact['input_identity'](data,p)
        if identity is None or identity[0] != 'checkpoint':
            raise ValueError(f'{key}: unverified model or input')
        env = data['env']
        conditions = (p['model'],p['prompt'],p['new'],p['chunk'] or p['prompt'],
                      p['dtype'],p['attn'],p['sdpa_backend'],env['gpu'],env['torch'],
                      env['transformers'],env['cuda'],p['seed'],*identity)
        name = p['method']
        if name not in ('native','offloaded'):
            name = f"{name}/{p['resident'] or '-'}/block{p['block_tokens']}"
            if p.get('coalesce_h2d'):
                name += '/physical-spans'
        points[key].update(repetitions=len(r),e2e_median_s=median(one['e2e_seconds'] for one in r),
                           input_ids_sha256=identity[-1],model_revision=identity[1])
        h2d=[]; d2h=[]; waste=[]
        for one in r:
            digest = one.get('tokens_sha256')
            if not isinstance(digest,str) or len(digest)!=64 or len(bytes.fromhex(digest))!=32:
                raise ValueError(f'{key}: missing token hash')
            groups[conditions][name].add(digest)
            if p['method'] not in ('B1','B2','B3'):
                continue
            stats=one['stats_total']; physical=one['counters_total']; flow=one['layout']['traffic']
            if stats['load_bytes']!=flow['h2d_prefill']+flow['h2d_decode'] or stats['writeback_bytes']!=flow['d2h_prefill']+flow['d2h_decode']:
                raise ValueError(f'{key}: logical traffic disagrees with the observed schedule')
            if physical['bytes_h2d']!=stats['load_bytes']+stats['wasted_prefetch_bytes'] or physical['bytes_d2h']!=stats['writeback_bytes']:
                raise ValueError(f'{key}: PCIe counters disagree with useful, wasted or flushed bytes')
            h2d.append(physical['bytes_h2d']); d2h.append(physical['bytes_d2h']);waste.append(stats['wasted_prefetch_bytes'])
        if h2d:
            points[key].update(h2d_bytes=h2d,d2h_bytes=d2h,wasted_prefetch_bytes=waste)
    status=[]
    for conditions, results in groups.items():
        # Display every conflicting hash and compare only identical computed inputs/schedules.
        status.append(dict(conditions=conditions, methods={k:sorted(v) for k,v in results.items()},
                           status=compact['token_status'](results)))
    return dict(points=points, comparisons=status,
                scope='GPU result files saved under this project. Hash comparisons preserve model revision, input, numeric path and chunk. OOM has no reference output. B0 full-write has separate traffic semantics.')

paths=list((runtime/'3090-4b/points').glob('*.json'))+list((runtime/'3090-4b/capacity-confirmation').glob('*.json'))
for folder in ('3090-4b/native-chunks','3090-4b/native-chunks-confirmation','3090-4b/working-set-retry','3090-4b/working-set-confirmation','3090-4b/capacity-layout','3090-4b/capacity-layout-confirmation','3090-ablation','3090-granularity','3090-planner','3090-planner/innovation','3090-planner/oracle-32k'):
    paths.extend((runtime/folder).glob('*.json'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--interim", action="store_true", help="skip empty files created by running jobs")
result=audit(paths, interim=parser.parse_args().interim)
path=out/'point-integrity.json'
tmp=path.with_suffix('.tmp')
tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(path)
from collections import Counter
print('Point outcomes:',dict(Counter(x['outcome'] for x in result['points'].values())))
print('Comparable token groups:',dict(Counter(x['status'] for x in result['comparisons'])))
