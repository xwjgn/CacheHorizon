"""Re-verify the three frozen snapshots against acquisition manifests without network access."""
from pathlib import Path
import hashlib,json
runtime=Path(__file__).resolve().parents[1]
models=runtime.parent/'models'
records=[]
for ref,folder in [('3090-baseline/model/checkpoint-manifest.json','Qwen3-0.6B'),('3090-4b/checkpoint-manifest.json','Qwen3-4B-Instruct-2507'),('3090-window/model-manifest.json','gpt-neo-125m')]:
    manifest=json.loads((runtime/ref).read_text())
    revision=manifest['revision']
    directory=models/folder/revision
    for entry in manifest['files']:
        name=entry.get('file',entry.get('path'))
        path=directory/name
        with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        wanted=entry.get('sha256') or entry.get('verified_sha256')
        if digest!=wanted or path.stat().st_size!=entry.get('bytes',entry.get('size')):raise RuntimeError(f'{path}: manifest mismatch')
        records.append(dict(model=folder,revision=revision,file=name,sha256=digest,bytes=path.stat().st_size))
target=runtime/'implementation-review/model-files-verified.json'
target.write_text(json.dumps(records,indent=2)+'\n')
print(len(records),'verified files;',sum(r['bytes'] for r in records),'bytes')
