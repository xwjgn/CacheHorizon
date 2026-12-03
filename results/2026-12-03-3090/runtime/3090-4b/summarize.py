"""Summarize completed fixed-workload rows; OOM contributes no timing."""
from pathlib import Path
from statistics import median
import json
out=Path(__file__).resolve().parent
rows={}
for path in sorted((out/'points').glob('*.json')) if (out/'points').exists() else []:
    d=json.loads(path.read_text()); p=d['point']; trials=d['runs']; k=p['prompt']//1024; key=f'{k}k-{p["method"]}'
    v={'method':p['method'],'k_tokens':k,'outcome':d['outcome'],'repeats':len(trials),'error':d.get('error'),'prompt_ids_sha256':(d.get('provenance') or {}).get('input_ids_sha256'),'card_sampled_peak_mib':d['observed']['card_used_sampled_peak_mib']}
    if trials:
        for field in ('ttft_seconds','tpot_seconds','decode_tokens_per_s','e2e_seconds','peak_allocated_bytes','peak_reserved_bytes'):
            vals=[run[field] for run in trials]; v[field]=dict(median=median(vals),min=min(vals),max=max(vals))
        v['token_hashes']=sorted({t['tokens_sha256'] for t in trials})
        v['actual_new_tokens']=[len(t['token_seconds']) for t in trials]
    rows[key]=v
checks={}
for k in sorted({r["k_tokens"] for r in rows.values()}):
    group=[v for v in rows.values() if v['k_tokens']==k and v['outcome']=='ok']
    if not group:continue
    native=next((v for v in group if v['method']=='native'),None)
    hashes={h for v in group for h in v['token_hashes']}
    checks[k]={"successful_methods":[v['method'] for v in group],
               "same_prompt_hash":len({v['prompt_ids_sha256'] for v in group})==1 and all(v['prompt_ids_sha256'] for v in group),
               "full_output_sha256_status":("reference_match" if native and len(group)>1 else "reference_only" if native else "variants_agree" if len(group)>1 else "reference_missing") if len(hashes)==1 else ("reference_mismatch" if native else "variants_disagree")}
summary={'rows':rows,'per_length_checks':checks};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for k in sorted({r["k_tokens"] for r in rows.values()}):
    for m in ('native','offloaded','B2','B3'):
        v=rows.get(f'{k}k-{m}')
        if v: print(k,m,v['outcome'],v['repeats'],*[round(v[x]['median'],3) for x in ('ttft_seconds','tpot_seconds','e2e_seconds')] if 'ttft_seconds' in v else [])
