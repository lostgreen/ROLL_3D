#!/usr/bin/env python3
"""Pinned, resumable public-data downloader. No downloaded code is executed."""
import argparse, hashlib, json, os, pathlib, random, time
import requests

P = argparse.ArgumentParser()
P.add_argument('--root', default='/data/zgw/3dcodefactory_audit_20261128')
P.add_argument('--count', type=int, default=1)
P.add_argument('--seed', type=int, default=20261128)
A = P.parse_args()
R = pathlib.Path(A.root)
for d in ('metadata','shards','profiles','source'):
    (R/d).mkdir(parents=True,exist_ok=True)
S = requests.Session()
S.proxies.update({'http':'http://oversea-squid1.jp.txyun:11080','https':'http://oversea-squid1.jp.txyun:11080'})
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def fetch(url,path,expected=None,size=None):
    if path.exists() and (size is None or path.stat().st_size==size) and (expected is None or sha(path)==expected): return
    part=path.with_suffix(path.suffix+'.part')
    for attempt in range(8):
        if path.exists() and (size is None or path.stat().st_size==size) and (expected is None or sha(path)==expected): return
        try:
            offset=part.stat().st_size if part.exists() else 0
            resp=S.get(url,headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(40,100),stream=True)
            resp.raise_for_status()
            append=offset>0 and resp.status_code==206
            with part.open('ab' if append else 'wb') as out:
                for b in resp.iter_content(4*1024*1024): out.write(b)
            if size is not None and part.stat().st_size!=size: raise ValueError('size mismatch')
            actual=sha(part)
            if expected and actual!=expected: raise ValueError('sha256 mismatch')
            part.replace(path)
            print('FETCHED',path.name,path.stat().st_size,actual,flush=True)
            return
        except Exception as e:
            print('RETRY',path.name,attempt,type(e).__name__,str(e).split('https://')[0][:160],flush=True)
            time.sleep(min(30,2**attempt))
    raise RuntimeError('Download failed: '+path.name)

fetch('https://huggingface.co/api/datasets/3DCodeFactory/3DCodeFactory?blobs=true',R/'metadata/hf_meta.json')
meta=json.loads((R/'metadata/hf_meta.json').read_text()); rev=meta['sha']
for name in ('README.md','SHA256SUMS','.gitattributes'):
    fetch(f'https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory/resolve/{rev}/{name}',R/'metadata'/name)
fetch('https://api.github.com/repos/3DCodeFactory/3DCodeFactory/git/trees/main?recursive=1',R/'metadata/github_tree.json')
tree=json.loads((R/'metadata/github_tree.json').read_text());commit=tree['sha']
source_paths=[x['path'] for x in tree['tree'] if x['type']=='blob' and (x['path'].startswith(('src/','docs/','configs/','tests/')) or x['path'] in ['README.md','pyproject.toml','.env.example'])]
for name in source_paths:
    path=R/'source'/name;path.parent.mkdir(parents=True,exist_ok=True)
    fetch(f'https://raw.githubusercontent.com/3DCodeFactory/3DCodeFactory/{commit}/{name}',path)
shards=[x for x in meta['siblings'] if x['rfilename'].endswith('.jsonl.zst')]
rng=random.Random(A.seed);order=rng.sample(range(len(shards)),len(shards));selected=[shards[i] for i in order[:A.count]]
plan={'hf_revision':rev,'github_commit':commit,'seed':A.seed,'release_shards':len(shards),'release_bytes':sum(x['size'] for x in shards),'selection':'Uniform shard permutation with fixed seed; within-shard records subsequently grouped and stratified by platform and measured length.','selected':selected,'selected_bytes':sum(x['size'] for x in selected),'downloaded':[]}
(R/'metadata/download_plan.json').write_text(json.dumps(plan,indent=2))
print('PLAN',json.dumps({k:v for k,v in plan.items() if k not in ['selected','downloaded']}),flush=True)
for item in selected:
    path=R/'shards'/pathlib.Path(item['rfilename']).name
    fetch(f'https://huggingface.co/datasets/3DCodeFactory/3DCodeFactory/resolve/{rev}/'+item['rfilename'],path,item['lfs']['sha256'],item['size'])
    plan['downloaded'].append({'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'verified':True})
    (R/'metadata/download_receipt.json').write_text(json.dumps(plan,indent=2))
    import zstandard,io,collections
    shapes=[]
    with path.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z, io.TextIOWrapper(z) as txt:
        for i,line in enumerate(txt):
            j=json.loads(line)
            shape={'row':i,'keys':list(j),'types':{k:type(v).__name__ for k,v in j.items()},'bytes':len(line)}
            for k,v in j.items():
                if isinstance(v,list):
                    shape[k+'_count']=len(v)
                    shape[k+'_item_keys']=[list(x) if isinstance(x,dict) else type(x).__name__ for x in v[:2]]
                elif isinstance(v,(str,int,float,bool)) and len(str(v))<300: shape[k]=v
                elif isinstance(v,dict): shape[k+'_keys']=list(v)
            shapes.append(shape)
    (R/'profiles'/(path.name+'.schema.json')).write_text(json.dumps(shapes,indent=2))
    print('SCHEMA',path.name,'rows',len(shapes),'first',json.dumps(shapes[:1]),flush=True)
print('DONE',len(plan['downloaded']),'shards',flush=True)
