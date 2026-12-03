import concurrent.futures, datetime, hashlib, json, os, subprocess, time
from pathlib import Path
repo='Qwen/Qwen3-0.6B'
revision='c1899de289a04d12100db370d81485cdf75e47ca'
root=Path('/root/rivermind-data/CacheHorizon')
dest=root/'models/Qwen3-0.6B'/revision
dest.mkdir(exist_ok=True)
# Official Hub model API, blobs=true: LFS SHA-256 or Git blob SHA-1.
entries={
'LICENSE':(11343,'6634c8cc3133b3848ec74b9f275acaaa1ea618ab'),
'config.json':(726,'f5c3703b78ae2a478ae15b247e9f855e0ce2107b'),
'generation_config.json':(239,'20a8a9156fc8c3f25295ca067f61fdf120d517c5'),
'merges.txt':(1671853,'31349551d90c7606f325fe0f11bbb8bd5fa0d7c7'),
'tokenizer_config.json':(9732,'417d038a63fa3de29cfde265caedae14d1a58d92'),
'vocab.json':(2776833,'4783fe10ac3adce15ac8f358ef5462739852c569'),
'tokenizer.json':(11422654,'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'),
'model.safetensors':(1503300328,'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b')}
def check(path, size, oid):
    if not path.is_file() or path.stat().st_size != size: return None
    sha=hashlib.sha256(); git=hashlib.sha1(f'blob {size}\0'.encode())
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**21),b''):
            sha.update(chunk); git.update(chunk)
    return sha.hexdigest() if oid==(sha if len(oid)==64 else git).hexdigest() else None
def fetch(name):
    size,oid=entries[name]
    path=dest/name
    tmp=dest/(name+'.part')
    valid=check(path,size,oid)
    source='existing verified file'
    if not valid:
        urls=[f'https://hf-mirror.com/{repo}/resolve/{revision}/{name}?download=true',f'https://modelscope.cn/models/{repo}/resolve/master/{name}']
        if size>100000000: urls.reverse()
        for url in urls:
            source=url
            print('fetch',name,source,flush=True)
            args=['curl','--fail','--location','--silent','--show-error','--connect-timeout','12','--speed-limit','4096','--speed-time','45','--max-time','900','--output',str(tmp),url]
            done=subprocess.run(args)
            valid=check(tmp,size,oid)
            if done.returncode==0 and valid:
                tmp.replace(path); break
            print('retry alternate source',name,'bytes',tmp.stat().st_size if tmp.exists() else 0,flush=True)
        else: raise RuntimeError(f'Could not verify {name}')
    print('verified',name,size,flush=True)
    return dict(file=name,bytes=size,sha256=valid,official_blob=oid,source=source)
with concurrent.futures.ThreadPoolExecutor(4) as pool: files=list(pool.map(fetch,entries))
record=dict(model=repo,revision=revision,tokenizer_revision=revision,metadata_url=f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true',path=str(dest),files=files,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(root/'runtime/3090-baseline/model/checkpoint-manifest.json').write_text(json.dumps(record,indent=2)+'\n')
