"""Package the working tree and measured evidence on the server. No user index writes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile

here = Path(__file__).resolve().parent
runtime = here.parent
root = runtime.parent
repo = root / 'repo'
dest = runtime / 'CacheHorizon-implementation-review.zip'
extensions = {'.py','.sh','.log','.json','.jsonl','.md','.toml','.txt','.sha256','.csv','.pt','.webm'}
def git(*args, env=None):
    return subprocess.check_output(['git','-C',repo,*args],env=env)
with tempfile.TemporaryDirectory(dir=runtime,prefix='.review-archive-') as scratch:
    temp = Path(scratch)
    env = dict(os.environ,GIT_INDEX_FILE=str(temp/'alternate.index'))
    git('read-tree','HEAD',env=env)
    git('add','-u',env=env)
    new_files=[os.fsdecode(s) for s in git('ls-files','--others','--exclude-standard','-z').split(b'\0') if s]
    for s in new_files:
        p=Path(s)
        if p.parts[0] not in {'docs','tests','scripts','environments','src','probes_vllm'} or p.suffix not in {'.md','.txt','.py'}:
            raise ValueError('unreviewed path in worktree: '+s)
    if new_files: git('add','--',*new_files,env=env)
    git('diff','--cached','--check',env=env)
    tree=git('write-tree',env=env).decode().strip()
    base=git('rev-parse','HEAD').decode().strip()
    (here/'changes.txt').write_bytes(git('diff','--cached','--name-status',env=env))
    (here/'changes.patch').write_bytes(git('diff','--cached','--binary','--full-index',env=env))
    (here/'source.json').write_text(json.dumps(dict(base_commit=base,verified_worktree_tree=tree,
        description='Content tree packaged after tests. No commit, push or tag on the working branch.'),indent=2)+'\n')
    archive=temp/dest.name
    git('archive','--format=zip','--prefix=CacheHorizon/repo/','-o',str(archive),tree)
    files={runtime/'PROJECT_PROGRESS.md',here/'changes.patch'}
    for folder in [*runtime.glob('3090-*'),here]:
        if folder.is_dir():
            files.update(p for p in folder.rglob('*') if p.is_file() and not p.is_symlink()
                         and '__pycache__' not in p.parts and p.suffix in extensions
                         and p.name not in ('pin_studies.py','activate_validated_studies.py')
                         and not p.name.endswith(('.verified.py','.pre-validation.py')))
    with zipfile.ZipFile(archive,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for path in sorted(files):
            z.write(path,Path('CacheHorizon') / path.relative_to(root))
        members={}
        for item in z.infolist():
            if item.is_dir():continue
            with z.open(item) as f:
                members[item.filename]=hashlib.file_digest(f,'sha256').hexdigest()
        z.writestr('CacheHorizon/MANIFEST.sha256',''.join(f'{digest}  {name}\n' for name,digest in sorted(members.items())))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('CRC validation failed')
        for name, digest in members.items():
            with z.open(name) as source:
                if hashlib.file_digest(source,'sha256').hexdigest()!=digest:
                    raise ValueError('SHA-256 mismatch in archive: '+name)
    with archive.open('rb') as f:checksum=hashlib.file_digest(f,'sha256').hexdigest()
    archive.replace(dest)
    dest.with_suffix('.zip.sha256').write_text(f'{checksum}  {dest.name}\n')
    print(f'{len(members)} checked files, {dest.stat().st_size:,} bytes, SHA256 {checksum}')
