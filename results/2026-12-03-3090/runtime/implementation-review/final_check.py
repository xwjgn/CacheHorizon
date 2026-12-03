"""Run read-only release checks on the verified sources and completed server evidence."""
from pathlib import Path
import hashlib,json,re
here=Path(__file__).resolve().parent
runtime=here.parent
repo=runtime.parent/'repo'
def read(path):return json.loads(path.read_text())
tested=read(here/'tested-source.json')
for k,digest in tested.items():
    assert hashlib.sha256((repo/k).read_bytes()).hexdigest()==digest, k
audit=read(runtime/'3090-4b/audit.json')
assert audit['passed'] and audit['doc_sha256']==hashlib.sha256((repo/'docs/3090_CONTEXT.md').read_bytes()).hexdigest()
assert read(runtime/'3090-mode-a/invariant-summary.json')['reference_match']
assert not read(runtime/'3090-mode-a/http-summary.json')['reference_match']
assert not list((runtime/'3090-mode-a').rglob('*.cache'))
assert 'Ran 486 tests' in (here/'release-suite.log').read_text() and 'OK (skipped=9)' in (here/'release-suite.log').read_text()
assert all('OK' in (here/p).read_text() for p in ['vllm-final.log','no-torch.log','source-metadata-regression.log'])
assert all('No broken requirements found' in (here/p).read_text() for p in ['hf-pip-check.log','vllm-pip-check.log'])
assert (here/'demo/CacheHorizon-3090.webm').stat().st_size>10000
assert read(here/'demo/live-window/verification.json')['passed']
oracle=read(runtime/'3090-planner/oracle-32k/outcome.json')
assert oracle['decision']!='collecting'
bad_links=[]
for p in list((repo/'docs').glob('3090_*.md'))+[repo/'docs/IMPLEMENTATION_STATUS.md',runtime/'PROJECT_PROGRESS.md']:
    links=re.findall(r'\]\(([^\s)]+)\)',p.read_text())
    for uri in links:
        if '://' not in uri and not uri.startswith('#') and not (p.parent/uri.split('#')[0]).exists():
            bad_links.append((str(p),uri))
assert not bad_links,bad_links
print('Current and tested Python file hashes match:',len(tested))
print('Verified audits, independent environment tests, demo, result classifications and all release-document relative links.')
