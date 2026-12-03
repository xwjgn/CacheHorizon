from pathlib import Path
import json, subprocess, hashlib, concurrent.futures, datetime, time
root=Path('/root/rivermind-data/CacheHorizon')
out=root/'runtime/3090-4b'
model='Qwen/Qwen3-4B-Instruct-2507'
meta=json.loads("{\"revision\":\"cdbee75f17c01a7cc42f958dc650907174af0554\",\"files\":[{\"path\":\"LICENSE\",\"size\":11343,\"blob\":\"6634c8cc3133b3848ec74b9f275acaaa1ea618ab\",\"lfs\":null},{\"path\":\"config.json\",\"size\":727,\"blob\":\"6988f134db143052042f2bd6e0c897bc6a605189\",\"lfs\":null},{\"path\":\"generation_config.json\",\"size\":238,\"blob\":\"432531a002c181a19de338313d2375e9d7494d7e\",\"lfs\":null},{\"path\":\"merges.txt\",\"size\":1671839,\"blob\":\"20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0\",\"lfs\":null},{\"path\":\"model-00001-of-00003.safetensors\",\"size\":3957900840,\"blob\":\"764efb4175828b8bd28f879958c49b1ac23ad1f9\",\"lfs\":\"75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6\"},{\"path\":\"model-00002-of-00003.safetensors\",\"size\":3987450520,\"blob\":\"3a3ba0f35dfed0f3500d80564496a11a1d19de18\",\"lfs\":\"0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1\"},{\"path\":\"model-00003-of-00003.safetensors\",\"size\":99630640,\"blob\":\"a1d2a67eb5cb179e09df3e9cd5d0690e57434fc3\",\"lfs\":\"7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d\"},{\"path\":\"model.safetensors.index.json\",\"size\":32819,\"blob\":\"4747b0297d3109f14db49886972e3369c9a00b2a\",\"lfs\":null},{\"path\":\"tokenizer.json\",\"size\":11422654,\"blob\":\"cd71f61a15a522601badb3dc960d800d9cb3766c\",\"lfs\":\"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4\"},{\"path\":\"tokenizer_config.json\",\"size\":9377,\"blob\":\"51c1be0d9192e7f6e6596de71d0f07d58fbc32ac\",\"lfs\":null},{\"path\":\"vocab.json\",\"size\":2776833,\"blob\":\"4783fe10ac3adce15ac8f358ef5462739852c569\",\"lfs\":null}]}")
rev=meta['revision']; dest=root/'models/Qwen3-4B-Instruct-2507'/rev; dest.mkdir(parents=True, exist_ok=True)
def check(p,item):
    if not p.is_file() or p.stat().st_size!=item['size']: return
    sha=hashlib.sha256(); git=hashlib.sha1(f"blob {item['size']}\0".encode())
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):
            sha.update(b)
            if not item['lfs']: git.update(b)
    if (sha.hexdigest() if item['lfs'] else git.hexdigest())!=(item['lfs'] or item['blob']): return
    return sha.hexdigest()
def fetch(item):
    n=item['path']; p=dest/n; tmp=p.with_name(p.name+'.part'); valid=check(p,item); url=None
    if not valid:
        hf=f'https://hf-mirror.com/{model}/resolve/{rev}/{n}?download=true'
        ms=f'https://modelscope.cn/models/{model}/resolve/master/{n}'
        for url in ([ms,hf] if item['size']>50_000_000 else [hf,ms]):
            r=subprocess.run(['curl','-fLsS','--retry','2','--connect-timeout','12','--speed-limit','8192','--speed-time','50','--max-time','1500','-o',str(tmp),url])
            valid=check(tmp,item)
            if r.returncode==0 and valid: tmp.replace(p); break
        else: raise ValueError(f'No verified download: {n}')
    print('verified',n,item['size'],flush=True)
    return {**item,'verified_sha256':valid,'transport':url or 'verified existing'}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool: records=list(pool.map(fetch,meta['files']))
data=dict(model=model,revision=rev,tokenizer_revision=rev,official_metadata=f'https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true',files=records,verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
(out/'checkpoint-manifest.json').write_text(json.dumps(data,indent=2)+'\n')

