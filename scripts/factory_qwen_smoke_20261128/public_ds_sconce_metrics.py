"""One-family offline supplement; leaves the published 100-task audit unchanged."""
from pathlib import Path
from collections import Counter
import gzip, hashlib, json
from tokenizers import Tokenizer

SOURCE=Path('/data/zgw/3dcodefactory_audit_20261128')
DEST=Path('/data/zgw/factory_qwen_smoke_20261128/public_ds_sconce_supplement')
GROUP='cc-asset500en_furniture_023_blender-main'
DEST.mkdir(exist_ok=True)
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def text(v):
    if isinstance(v,str): return v
    if isinstance(v,list): return '\n'.join(text(x) for x in v if not isinstance(x,dict) or x.get('type')!='image')
    if isinstance(v,dict):
        if v.get('type')=='image': return ''
        if v.get('type')=='text': return v.get('text','')
        return '\n'.join(text(v[k]) for k in ('content','text','thinking') if k in v)
    return ''
def action_text(m): return '\n'.join(str(c.get('function',{}).get('arguments','')) for c in m.get('tool_calls',[]))
def msg_key(m):
    if m.get('role')=='assistant' and m.get('tool_calls'): return 'a:'+','.join(c.get('id','') for c in m['tool_calls'])
    if m.get('role')=='tool': return 't:'+str(m.get('tool_call_id'))+':'+digest(text(m.get('content')))
    return m.get('role','')+':'+digest(text(m.get('content'))+'\n'+str(m.get('reasoning_content','')))

group=next(x for x in json.loads((SOURCE/'inventory/groups.json').read_text()) if x['group']==GROUP)
tok=Tokenizer.from_file('/m2v_intern/xuboshen/models/Qwen3.5-9B/tokenizer.json')
tok27=Tokenizer.from_file(str(SOURCE/'tokenizer_qwen38_27b/tokenizer.json'))
cache={}
def nt(s):
    if not s:return (0,0)
    h=digest(s)
    if h not in cache: cache[h]=(len(tok.encode(s,add_special_tokens=False).ids),len(tok27.encode(s,add_special_tokens=False).ids))
    return cache[h]
seen=set(); calls=set(); tools=Counter(); assistants=0; reasoning=0; unique_text=0; unique_text27=0; records=[]
for rid in group['records']:
    if '-compact_task-' in rid: continue
    p=SOURCE/'clean'/(rid+'.json.gz')
    with gzip.open(p,'rt') as f: rec=json.load(f)
    records.append(dict(id=rid,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    for m in rec['messages']:
        key=msg_key(m)
        if key in seen:continue
        seen.add(key)
        vals=[nt(text(m.get('content'))),nt(str(m.get('reasoning_content') or '')),nt(action_text(m))]
        unique_text+=sum(x[0] for x in vals); unique_text27+=sum(x[1] for x in vals);reasoning+=vals[1][0]
        assistants+=m.get('role')=='assistant'
        for c in m.get('tool_calls',[]):
            cid=c.get('id')
            if cid not in calls:tools[c.get('function',{}).get('name')]+=1
            calls.add(cid)
result=dict(group=GROUP,inventory_family_key=group['family'],aggregation_scope='Exact original task group; the inventory family regex is not used to select records',unique_assistant_turns=assistants,unique_calls=len(calls),reasoning_tokens=reasoning,unique_text_tokens=unique_text,unique_text_tokens_27b=unique_text27,tokenizers_equal=unique_text==unique_text27,tool_names=dict(tools),record_count=len(records),records=records,source='12-shard clean inventory; same msg_key/text/action_text as final100 audit',note='Offline supplement only, not part of final100; deduplicated released text is not provider API usage, time or currency cost.')
(DEST/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['records','source','note']}),flush=True)
