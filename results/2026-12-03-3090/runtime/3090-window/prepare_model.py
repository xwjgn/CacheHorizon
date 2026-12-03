import concurrent.futures,hashlib,json,subprocess
from pathlib import Path
base=Path('/root/rivermind-data/CacheHorizon')
model='EleutherAI/gpt-neo-125m'; rev='21def0189f5705e2521767faed922f1f15e7d7db'
dest=base/'models/gpt-neo-125m'/rev
entries={'config.json':(1007,'06db8066850aa0bb609cc71c77ae27dacaddde8b'),'merges.txt':(456318,'226b0752cac7789c48f0cb3ec53eda48b7be36cc'),
'model.safetensors':(525979192,'52738cbfb54e25a232598242f60ef19ee193d36090b98fe649b10c02724b3521'),'special_tokens_map.json':(357,'22fabbdda08346a6dfb95b1782a4efb6f876f2c2'),
'tokenizer.json':(2107652,'f53f61f36fdd6a4a52266aacfe6dde49575eaf65'),'tokenizer_config.json':(727,'5bd1f117641b15c0abd00d6baef7405306ef1a12'),'vocab.json':(898669,'b00361fece0387ca34b4b8b8539ed830d644dbeb')}
def verify(p,n,oid):
 if not p.exists() or p.stat().st_size!=n: return None
 a=hashlib.sha256();b=hashlib.sha1(f'blob {n}\0'.encode())
 with p.open('rb') as f:
  for c in iter(lambda:f.read(2**20),b''): a.update(c);b.update(c)
 return a.hexdigest() if (a if len(oid)==64 else b).hexdigest()==oid else None
def work(name):
 n,oid=entries[name]; path=dest/name; tmp=dest/(name+'.part'); digest=verify(path,n,oid); url='existing-verified'
 if not digest:
  for url in [f'https://hf-mirror.com/{model}/resolve/{rev}/{name}?download=true',f'https://modelscope.cn/models/{model}/resolve/master/{name}']:
   result=subprocess.run(['curl','-fsSL','--connect-timeout','10','--speed-limit','4096','--speed-time','30','--max-time','480','-o',tmp,url])
   digest=verify(tmp,n,oid)
   if result.returncode==0 and digest: tmp.replace(path);break
  else: raise ValueError(name)
 print('verified',name,flush=True)
 return dict(file=name,bytes=n,official_object=oid,sha256=digest,source=url)
with concurrent.futures.ThreadPoolExecutor(3) as pool: rows=list(pool.map(work,entries))
(base/'runtime/3090-window/model-manifest.json').write_text(json.dumps(dict(id=model,revision=rev,files=rows,upstream=f'https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true'),indent=2)+'\n')
