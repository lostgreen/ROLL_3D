"""Extract the first initial reference read (or initial user image) per selected public task."""
import base64
from concurrent.futures import ProcessPoolExecutor
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import re
from PIL import Image
import zstandard
from prepare_domain_shards import BASE, DEST

OUT = DEST/'results'/'initial_reference'


def image_url(content):
    if isinstance(content,list):
        return next((s for v in content if (s:=image_url(v))),None)
    if isinstance(content,dict) and content.get('type')=='image_url':
        value=content.get('image_url',{})
        url=value if isinstance(value,str) else value.get('url','')
        if url.startswith('data:image/') and ';base64,' in url:return url
    return None


def extract(args):
    shard, selected=args
    filename=shard+'.jsonl.zst'
    p=BASE/'shards'/filename
    if not p.is_file():p=DEST/'shards'/filename
    found={}
    with p.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as raw,io.TextIOWrapper(raw) as stream:
        for line in stream:
            j=json.loads(line)
            if j['id'] not in selected:continue
            family=selected[j['id']]; reads={}
            for msg in j['messages']:
                role=msg['role'];url=None;source=None
                if role=='user':
                    url=image_url(msg.get('content'));source='initial_user_image'
                elif role=='assistant':
                    for c in msg.get('tool_calls') or []:
                        fn=c.get('function',{})
                        if fn.get('name')=='Read':
                            try:a=json.loads(fn['arguments']) if isinstance(fn['arguments'],str) else fn['arguments']
                            except (TypeError,ValueError):continue
                            fpath=a.get('file_path','')
                            if re.search(r'(?:^|/)reference[-_]0\.(?:jpe?g|png|webp)$', fpath,re.I):
                                reads[c.get('id')]=fpath
                elif role=='tool' and msg.get('tool_call_id') in reads:
                    url=image_url(msg.get('content'))
                    source=reads[msg['tool_call_id']]
                if url:
                    b=base64.b64decode(url.split(',',1)[1]); im=Image.open(io.BytesIO(b));im.thumbnail((220,185));im.convert('RGB').save(OUT/(family+'.jpg'),quality=78)
                    found[family]={'record':j['id'],'source':source,'input_sha256':hashlib.sha256(b).hexdigest()}
                    break
    return found


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases=json.loads((DEST/'results/manifest.json').read_text())
    byshard=collections.defaultdict(dict)
    for c in cases:
        rid,seg,shard=c['segments'][0]
        byshard[shard][rid]=c['family']
    found={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for subset in pool.map(extract,byshard.items()):found.update(subset)
    (OUT/'provenance.json').write_text(json.dumps(found))
    print('DONE',len(found),'of',len(cases),flush=True)
