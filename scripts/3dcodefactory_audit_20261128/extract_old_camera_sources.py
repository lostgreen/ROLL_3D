"""Recover complete authored camera scripts for the old 50 prefix-matched Blender cases."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from domain_tool_signals import extract_scripts, _implementation
from prepare_domain_shards import BASE, DEST

if __name__=='__main__':
    old=json.loads((BASE/'results/sample_manifest.json').read_text())['samples']
    requested=json.loads((DEST/'code'/'old_camera50.json').read_text())
    out=DEST/'results'/'old50_camera'
    out.mkdir(exist_ok=True)
    index=[]
    for case in old:
        if case['sample'] not in requested:continue
        scripts={}; seen=set()
        for rid in case['records']:
            if '-compact_task-' in rid:continue
            with gzip.open(BASE/'clean'/(rid+'.json.gz'),'rt') as f: msgs=json.load(f)['messages']
            for m in msgs:
                if m.get('role')!='assistant':continue
                for call in m.get('tool_calls') or []:
                    cid=call.get('id')
                    if cid in seen:continue
                    seen.add(cid)
                    fn=call['function'];name=fn.get('name');args=fn['arguments']
                    try:args=json.loads(args) if isinstance(args,str) else args
                    except (ValueError,TypeError):continue
                    for path,source in extract_scripts(name,args):
                        tags,_=_implementation(path,source)
                        # Include the original looser API-import category as well as actual invocation.
                        if not ('world_to_camera_view' in source or 'raycast' in tags or 'project' in tags):continue
                        h=hashlib.sha256(source.encode()).hexdigest()
                        if h not in scripts:scripts[h]={'path':path,'source':source,'tags':sorted(tags & {'project','raycast'}),'origins':[]}
                        scripts[h]['origins'].append([rid,cid])
        payload={'case':case['sample'],'family':case['family'],'group':case['group'],'scripts':scripts}
        (out/f"case_{case['sample']:03d}.json").write_text(json.dumps(payload,ensure_ascii=False))
        index.append({'case':case['sample'],'family':case['family'],'unique_sources':len(scripts),
                      'project':sum('project' in s['tags'] for s in scripts.values()),
                      'raycast':sum('raycast' in s['tags'] for s in scripts.values())})
    assert len(index)==len(requested)==50
    (out/'index.json').write_text(json.dumps(index))
    print('DONE',len(index),sum(i['unique_sources'] for i in index),flush=True)
