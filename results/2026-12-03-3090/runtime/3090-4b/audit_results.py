"""Independent CPU-only audit of final reports and per-point raw evidence."""
from pathlib import Path
import hashlib,json
out=Path(__file__).resolve().parent; tree=json.loads((out/'run-source/SOURCE.json').read_text()); read=lambda p:json.loads(p.read_text())
for rel,expected in tree['files'].items(): assert hashlib.sha256((out/'run-source'/rel).read_bytes()).hexdigest()==expected
assert hashlib.sha256(json.dumps(tree['files'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==tree['tree_sha256']
cp=read(out/'checkpoint-manifest.json');assert len(cp['files'])==11 and sum(i['size'] for i in cp['files'] if i['path'].endswith('safetensors'))==8044982000
assert hashlib.sha256((out/'prompt-source.txt').read_bytes()).hexdigest()==read(out/'prompt-source.json')['sha256']
rows={}
for folder in ('points','native-chunks','native-chunks-confirmation','capacity-confirmation','working-set-retry','capacity-layout','capacity-layout-confirmation','working-set-confirmation'):
 for p in (out/folder).glob('*.json'):
    row=read(p); config=row['point'];assert config['model']=='qwen3-4b-2507' and config['revision']==cp['revision'] and config['dtype']=='bfloat16' and config['sdpa_backend']=='efficient';assert config['new']==32 and config['budget_bytes']==20*2**30
    assert row.get('runner_source',tree['tree_sha256'])==tree['tree_sha256']
    if row['outcome']=='ok':
        assert row['provenance']['weights']=='checkpoint' and row['provenance']['model_revision']==cp['revision']
        assert len(row['runs'])==config['repeats'] and all(len(r['token_seconds'])==32 and len(r['tokens_sha256'])==64 for r in row['runs'])
    rows[(folder,p.name)]=row
for k in (32,64):
    common=[v for (f,name),v in rows.items() if f=='points' and v['point']['prompt']==k*1024 and v['outcome']=='ok']
    assert len(common)==(4 if k==32 else 3)
    assert len({r['provenance']['input_ids_sha256'] for r in common})==1
    assert len({t['tokens_sha256'] for row in common for t in row['runs']})==1
br=read(out/'native-sensitivity.json');assert br['confirmed'] and br['highest_observed_k']==60 and {d['outcome'] for d in br['tried']['64'].values()}=={'oom'} and len(br['tried']['64'])==8
for pair in [('points/56k-native','capacity-confirmation/56k-native'),('native-chunks/60k-native-c512','native-chunks-confirmation/60k-native-c512'),('points/96k-offloaded','capacity-confirmation/96k-offloaded'),('points/128k-B3','capacity-confirmation/128k-B3'),('capacity-layout/192k-B3-c2048-r3','capacity-layout-confirmation/192k-B3-c2048-r3')]:
    a,b=[read(out/(stem+'.json')) for stem in pair];assert a['outcome']==b['outcome']=='ok';assert a['provenance']['input_ids_sha256']==b['provenance']['input_ids_sha256'] and a['runs'][0]['tokens_sha256']==b['runs'][0]['tokens_sha256']
g=read(out/'working-set-retry/128k-offloaded.json');assert g['outcome']=='host_working_set_guard'; d=g['observed']['memory_diagnostic'];assert all(d['events_before'][key]==d['events_after'][key] for key in ('oom','oom_kill'))
report=(out.parent.parent/'repo/docs/3090_CONTEXT.md').read_text()
for text in ('192/60=3.20','host_working_set_guard','原生预填充分块敏感性',tree['tree_sha256'],'387.77','60K','variants_agree'):assert text in report,text
print('PASS',len(rows),'work/confirmation rows + short-path report, grid bracket, source hashes and output hashes.')
