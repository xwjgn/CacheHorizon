"""Prespecified local oracle, with separate incomplete, divergent, and verified outcomes."""
from pathlib import Path
import hashlib
import json
import sys
import time

out = Path(__file__).resolve().parent
study = out.parent
runtime = study.parent
frozen = runtime/'3090-4b/run-source'
sys.path.insert(0,str(frozen/'src'))
sys.path.insert(0,str(study))
from proj21_hf.planner import Calibration, evaluation_points
from point_evidence import EvidenceError, validate, source_digest
from measure import measured


def dump(path,obj):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)


def main():
    rules=json.loads((out/'protocol.json').read_text())
    length, budget, new = rules['prompt'],rules['budget_gib']*2**30,rules['new']
    assert length==32768 and budget==16*2**30 and rules['chunks']==[512,1024,2048,4096] and rules['repeats']==3
    audit=dict(protocol='original protocol.json retained',source_sha256=source_digest(),
               budget='PyTorch allocator; card samples separate',
               references='native at the same chunk, using separate validation points when the holdout lacks the chunk; never part of the oracle',
               inconclusive='unusable records, incorrect source, or unstable output never establish a performance failure',
               regret='grid-only, same input and stable full output; partial grids give a lower bound, placements kept separate')
    dump(out/'audit-protocol.json',audit)
    while not (study/'holdout.jsonl').is_file():
        time.sleep(5)
    fit=Calibration.from_dict(json.loads((study/'fit.json').read_text()))
    common=json.loads((study/'protocol.json').read_text())['model']
    planned=evaluation_points(fit,length,new,budget,chunk_sizes=rules['chunks'])
    candidates=[p for p in planned if p['method']=='B3' and
                ('grid' in p['label'].split('+') or p['label'].startswith('placement-'))]
    excluded=[p for p in candidates if p['predicted_gpu_bytes']>budget]
    points=[p for p in candidates if p['predicted_gpu_bytes']<=budget]
    points.sort(key=lambda p:(0 if 'adaptive' in p['label'].split('+') else 3 if 'placement-' in p['label']
                             else 1 if not p['resident'] else 2,p['chunk'] or length,p['resident']))
    assert points and 'adaptive' in points[0]['label'].split('+')
    references={}
    seen=[]
    decision=None
    target=out/'outcome.json'

    def runner(method,chunk,resident):
        cfg=dict(common,method=method,prompt=length,new=new,budget_bytes=budget,chunk=chunk,
                 resident=resident,repeats=rules['repeats'])
        stem=f'eval-{length}-{rules["budget_gib"]}-{method}-{chunk}-'+hashlib.sha256(resident.encode()).hexdigest()[:7]
        path=study/(stem+'.json')
        if not path.is_file():
            path=out/(stem+'.json')
        try:
            row=measured(path,cfg,timeout=1800)
            ev=validate(row,cfg)
        except (EvidenceError,RuntimeError,ValueError,OSError) as ex:
            ev=dict(status='inconclusive',reason=str(ex),e2e=None,input_sha256=None,tokens_sha256=[])
        return dict(file=str(path.relative_to(runtime)),**ev)

    def report():
        adaptive=seen[0] if seen else {}
        comparable=[obj for obj in seen if 'grid' in obj['label'].split('+') and
                    obj['status']=='ok' and obj.get('same_output_as_adaptive') is True]
        valid=[obj for obj in comparable if obj['native_reference']=='reference_match']
        regret=adaptive['e2e']/min(obj['e2e'] for obj in comparable)-1 if comparable else None
        comparable_complete=(adaptive.get('status')=='ok' and len(seen)==len(points) and
                             all(obj['status']=='oom' or obj in comparable for obj in seen
                                 if 'grid' in obj['label'].split('+')))
        native_complete=(comparable_complete and len(valid)==len(comparable))
        dump(target,dict(protocol=rules,audit=audit,total_planned=len(points),
                         excluded_predicted_over_budget=excluded,completed=seen,
                         native_references=references,decision=decision or 'collecting',exhausted=len(seen)==len(points),
                         comparable_grid_complete=comparable_complete,fully_native_verified=native_complete,
                         token_matched_grid_regret_or_lower_bound=regret,
                         interpretation=('complete matching grid' if comparable_complete else 'lower bound on grid regret')
                         if regret is not None else 'no comparable successful adaptive run'))

    for point in points:
        chunk=point['chunk']
        ev=runner('B3',chunk,point['resident'])
        item=dict(label=point['label'],chunk=chunk,resident=point['resident'],
                  predicted_gpu_bytes=point['predicted_gpu_bytes'],**ev)
        seen.append(item)
        if len(seen)==1 and ev['status']!='ok':
            decision='verified_adaptive_allocator_oom' if ev['status']=='oom' else 'inconclusive_adaptive'
            report()
            break
        if ev['status']=='ok':
            assert ev['input_sha256'] == seen[0]['input_sha256']
            item['same_output_as_adaptive']=ev['tokens_sha256']==seen[0]['tokens_sha256']
            refkey=str(chunk)
            if refkey not in references:
                references[refkey]=runner('native',chunk,'')
            ref=references[refkey]
            if ref['status']=='ok':
                assert ev['input_sha256']==ref['input_sha256']
                item['native_reference']='reference_match' if ev['tokens_sha256']==ref['tokens_sha256'] else 'reference_mismatch'
            else:
                item['native_reference']='reference_missing'
            if ('grid' in item['label'].split('+') and item['same_output_as_adaptive']
                    and item['native_reference']=='reference_match' and seen[0]['native_reference']=='reference_match'
                    and seen[0]['e2e']/ev['e2e']>1.25):
                decision='verified_regret_exceeds_25pct_lower_bound'
                report()
                break
        report()
    if decision is None:
        decision='finished_local_grid'
        report()
    print('oracle audit',decision,len(seen),'/',len(points),flush=True)


if __name__=='__main__':
    main()
