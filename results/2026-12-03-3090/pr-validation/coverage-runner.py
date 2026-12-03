from pathlib import Path
import hashlib
import json
import sys

project = Path('/root/rivermind-data/CacheHorizon')
candidate = Path('/tmp/cachehorizon-pr-candidate-20261203')
manifest_path = Path(sys.argv[1]) if len(sys.argv) > 1 else candidate / 'results/2026-12-03-3090/MANIFEST.json'
manifest = json.loads(manifest_path.read_text())
excluded = {'__pycache__', '.ruff_cache', '.pytest_cache'}
actual = {p.relative_to(project).as_posix(): p for folder in ('runtime', 'baselines') for p in (project / folder).rglob('*') if p.is_file() and not excluded.intersection(p.parts)}
expected = {r['path']: r for r in manifest['files']}
assert actual.keys() == expected.keys(), {'missing': sorted(actual.keys() - expected.keys()), 'extra': sorted(expected.keys() - actual.keys())}
for name, path in actual.items():
    with path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected[name]['sha256'], name
print(f'All {len(actual)} server runtime/baseline files are covered and match SHA-256')
