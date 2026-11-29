"""Analyze complete public Blender main trajectories without running any authored code."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import re

from domain_tool_signals import classify, extract_scripts, _implementation
from domain_usage_metrics import summarize
from prepare_domain_shards import BASE, DEST

RESULTS = DEST / "results"
TOKENIZER = "/m2v_intern/xuboshen/models/Qwen3.5-9B/tokenizer.json"
TOKEN = None


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def dump(p, data):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(p)


def sample(limit):
    groups = collections.defaultdict(dict)
    files = sorted((DEST/"index").glob("*.json"))
    for p in files:
        for r in json.loads(p.read_text()):
            r['shard'] = p.name.split('.')[0]
            groups[r["group"]][r["id"]] = r
    families = {}
    reasons = collections.Counter()
    for group, by_id in sorted(groups.items()):
        rows = list(by_id.values())
        if re.search(r"subagent|agent-[a-f0-9]{6,}",group):
            reasons['subagent'] += 1
            continue
        kinds = {k:sorted(r['index'] for r in rows if r['kind']==k) for k in ['before','task','recovery','whole']}
        ordered = sorted((r for r in rows if r['kind']!='task'),key=lambda x:(x['kind']=='recovery',x['index']))
        if not ordered:
            reasons['partial'] += 1
            continue
        whole = kinds['whole']==[0]
        packed = kinds['before']==[0] and kinds['recovery']==list(range(len(kinds['recovery']))) and kinds['task']==kinds['recovery']
        if not (whole or packed) or not ordered[-1].get('terminal'):
            reasons['partial'] += 1
            continue
        b=sum(r['blender'] for r in ordered)
        t=sum(r['three'] for r in ordered)
        # Explicit platform suffix is available for asset500en; anonymous tasks require Blender operations.
        if '_threejs' in group or (not '_blender' in group and not (b >= 8 and b > t*1.25)):
            reasons['other_backend_or_uncertain'] += 1
            continue
        family=rows[0]['family']
        entry=dict(family=family,group=group,brief=ordered[0]['brief'],b=b,t=t,
                   segments=[(r['id'],r['kind']+'-'+str(r['index']),r['shard']) for r in ordered])
        priority=(bool(re.search(r'extra[_-]text',group)),digest(group))
        if family not in families or priority<families[family][0]:
            families[family]=(priority,entry)
    population=[i[1] for i in families.values()]
    picked=sorted(population,key=lambda x:digest("20261128-domain-v1/"+x['family']))[:limit]
    old=json.loads((BASE/"results/sample_manifest.json").read_text())['samples']
    old_b={x['family'] for x in old if x['backend']=='blender'}
    old_t={x['family'] for x in old if x['backend']=='threejs'}
    selected_ids={x['family'] for x in picked}
    new_groups={v['group'] for v in population}
    old_selected={x['group'] for x in old if x['backend']=='blender'}
    frame=dict(shards=len(files),records=sum(len(v) for v in groups.values()),groups=len(groups),eligible_families=len(population),
               retained=len(picked),old_blender_overlap=len(old_b & selected_ids),
               prior_blender_groups_recovered=len(old_selected & new_groups),
               prior_threejs_groups_selected=sorted(x['group'] for x in old if x['backend']=='threejs' and x['group'] in new_groups),
               excluded_source_groups=dict(reasons))
    return picked,frame


def worker_init():
    global TOKEN
    from tokenizers import Tokenizer
    TOKEN = Tokenizer.from_file(TOKENIZER)


def measure(decisions):
    # Encode all individual fields in batches with bounded tokenizer memory.
    batch=[]; destinations=[]; chars=0
    def flush():
        nonlocal chars
        if batch:
            lengths=TOKEN.encode_batch_fast(batch,add_special_tokens=False) if hasattr(TOKEN,'encode_batch_fast') else TOKEN.encode_batch(batch,add_special_tokens=False)
            for (d,field),out in zip(destinations,lengths):
                d["target_token_fields"][field]+=len(out.ids)
        batch.clear(); destinations.clear(); chars=0
    for d in decisions:
        d['target_token_fields']={'body':0,'reasoning':0,'arguments':0}
        for key,value in [('body',d['body']),('reasoning',d['reasoning'])]+[('arguments',c['raw_arguments']) for c in d['calls']]:
            if value:
                batch.append(value); destinations.append((d,key));chars+=len(value)
                if chars>100000 or len(batch)>=64:flush()
    flush()


def audit(case):
    target=RESULTS/"cases"/(case['family']+".json")
    if target.is_file():
        existing=json.loads(target.read_text())
        if existing['group']==case['group']: return
    decisions=[];seen=set();seen_calls=set();feedback={}
    counts=collections.Counter();examples={};scripts={}; snapshots={}
    for rid,seg,shard in case['segments']:
        with gzip.open(DEST/"records"/(rid+'.json.gz'),'rt') as fh: ms=json.load(fh)
        for i,m in enumerate(ms):
            if m['role']=='tool':
                if m.get('tool_call_id'):feedback.setdefault(m['tool_call_id'],m['content'])
                continue
            calls=m.get('tool_calls') or []
            body=m.get('content') or ''
            reasoning=m.get('reasoning_content') or ''
            ids=tuple(c.get('id') for c in calls)
            key=('act',*ids) if ids else ('text',digest(body+'\n'+reasoning))
            if key in seen:continue
            seen.add(key)
            if not (calls or body or reasoning):continue
            d=dict(segment=seg,turn=len(decisions)+1,body=body,reasoning=reasoning,calls=[])
            for c in calls:
                cid=c.get('id');fn=c.get('function',{});raw=fn.get('arguments','')
                if cid and cid in seen_calls:continue
                if cid:seen_calls.add(cid)
                try:args=json.loads(raw) if isinstance(raw,str) else raw
                except (ValueError,TypeError):args={}
                args=args if isinstance(args,dict) else {}
                raw=raw if isinstance(raw,str) else json.dumps(raw,ensure_ascii=False)
                name=fn.get('name','');g=classify(name,args)
                entry=dict(id=cid,name=name,args=args,raw_arguments=raw,**g)
                d['calls'].append(entry)
                counts.update(g['tags'])
                for tag in g['tags']:
                    examples.setdefault(tag,dict(id=cid,record=rid,shard=shard,turn=d['turn']))
                camera=set(g['tags']) & {'project','raycast'}
                if camera:
                    for filename,src in extract_scripts(name,args):
                        detail,_=_implementation(filename,src)
                        for tag in set(detail)&camera:
                            if tag not in scripts:
                                scripts[tag]=dict(id=cid,record=rid,shard=shard,turn=d['turn'],filename=filename,source=src)
            decisions.append(d)
    for d in decisions:
        for c in d['calls']:
            c['result']=feedback.get(c['id'])
    for e in list(examples.values())+list(scripts.values()):
        e['result_excerpt']=str(feedback.get(e['id'],'') or '')[:290]
    measure(decisions)
    metrics=summarize(decisions)
    result={k:case[k] for k in ['family','group','brief','b','t','segments']}
    result.update(tags=dict(counts),metrics=metrics,examples=examples)
    dump(RESULTS/"script_sources"/(case['family']+".json"),scripts)
    dump(target,result)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('--frame',action='store_true')
    ap.add_argument('--limit',type=int,default=400)
    ap.add_argument('--workers',type=int,default=10)
    args=ap.parse_args()
    for dirname in ['cases','script_sources']:(RESULTS/dirname).mkdir(parents=True,exist_ok=True)
    cases,frame=sample(args.limit)
    print('FRAME',json.dumps(frame),flush=True)
    dump(RESULTS/'frame.json',frame)
    dump(RESULTS/'manifest.json',cases)
    dump(RESULTS/'briefs.json',[{k:c[k] for k in ['family','group','brief']} for c in cases])
    if not args.frame:
        os.environ["TOKENIZERS_PARALLELISM"]="false"
        with ProcessPoolExecutor(max_workers=args.workers,initializer=worker_init) as pool:
            for i,_ in enumerate(pool.map(audit,cases,chunksize=1),1):
                if i%25==0:print("CASES",i,flush=True)
        results=[json.loads((RESULTS/'cases'/(c['family']+'.json')).read_text()) for c in cases]
        dump(RESULTS/'case_metrics.json',results)
        print('DONE',len(results),flush=True)
