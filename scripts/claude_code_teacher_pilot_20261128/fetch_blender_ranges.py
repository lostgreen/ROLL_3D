"""Resume a slow official Blender download via byte ranges and verify the published SHA."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from prepare_factory_blender import ROOT, BLENDER_SHA, hash_file
import json
import os
import subprocess

name = 'blender-4.2.10-linux-x64.tar.xz'
url = 'https://download.blender.org/release/Blender4.2/'+name
size = 355410852
chunk = 4*1024*1024
parts = ROOT/'ranges';parts.mkdir(exist_ok=True)

def transfer(start):
    end = min(start+chunk,size)-1
    path = parts/str(start)
    if path.exists() and path.stat().st_size == end-start+1:
        return path
    tmp=path.with_suffix('.partial');header=path.with_suffix('.headers')
    for proxy in ['http://10.66.72.150:11080','http://oversea-squid1.jp.txyun:11080']:
        rc=subprocess.run(['curl','-fsSL','--retry','2','--proxy',proxy,'--max-time','180','--range',f'{start}-{end}','-D',str(header),'-o',str(tmp),url]).returncode
        if rc==0 and tmp.stat().st_size==end-start+1 and f'content-range: bytes {start}-{end}/{size}' in header.read_text().lower():
            tmp.replace(path);return path
    raise RuntimeError('range download failed for '+str(start))

# Copy only complete prefix chunks of the earlier bounded download; final hash is mandatory.
old=ROOT/'downloads'/(name+'.partial')
if old.exists():
    with old.open('rb') as stream:
        for start in range(0,old.stat().st_size-chunk,chunk):
            buf=stream.read(chunk)
            if len(buf)!=chunk:break
            item=parts/str(start)
            if not item.exists():item.write_bytes(buf)
with ThreadPoolExecutor(max_workers=12) as pool:
    ordered=list(pool.map(transfer,range(0,size,chunk)))
full=ROOT/'downloads'/(name+'.assembled')
with full.open('wb') as output:
    for item in ordered:output.write(item.read_bytes())
if hash_file(full)!=BLENDER_SHA:raise RuntimeError('Blender archive SHA mismatch')
final=ROOT/'downloads'/name;full.replace(final)
stage=ROOT/'blender-range-stage';stage.mkdir(exist_ok=True)
subprocess.run(['tar','-xJf',str(final),'-C',str(stage),'--strip-components=1'],check=True)
binary=stage/'blender';env=dict(os.environ,LD_LIBRARY_PATH=str(ROOT/'display/usr/lib/x86_64-linux-gnu')+':'+str(stage/'lib'))
version=subprocess.check_output([str(binary),'--version'],env=env,text=True).splitlines()[0];assert '4.2.10' in version
out=ROOT/'blender-4.2.10';stage.rename(out)
(ROOT/'blender_receipt.json').write_text(json.dumps(dict(archive=str(final),sha256=BLENDER_SHA,binary=str(out/'blender'),version=version)))
print(version,'verified',flush=True)
