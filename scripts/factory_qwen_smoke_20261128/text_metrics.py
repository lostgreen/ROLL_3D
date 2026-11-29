"""CPU-only common-tokenizer lengths after terminal states; no model API or rendering."""
from pathlib import Path
import json,time
from transformers import AutoTokenizer
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
tokenizer=AutoTokenizer.from_pretrained('/m2v_intern/xuboshen/models/Qwen3.5-9B',local_files_only=True,trust_remote_code=True)
def read(p):return json.loads(p.read_text())
def tokens(x):return len(tokenizer.encode(x,add_special_tokens=False))
seen=set()
while len(seen)<3:
    for p in (ROOT/'runs').glob('*/status.json'):
        if p.parent.name in seen or read(p).get('phase')!='terminal':continue
        rows=[]
        for ap in sorted(p.parent.glob('decision_*/attempt_*/assistant.json')):
            a=read(ap);r=(a.get('reasoning_content') or '')+(a.get('reasoning') or '');acts=[x['function']['arguments'] for x in a.get('tool_calls',[])]
            rows.append(dict(decision=ap.parent.parent.name,reasoning_chars=len(r),reasoning_tokens=tokens(r),content_tokens=tokens(a.get('content') or ''),action_argument_tokens=sum(tokens(x) for x in acts)))
        result=dict(id=p.parent.name,tokenizer='Qwen3.5-9B',text_fields_only_not_provider_usage=True,reasoning_tokens=sum(x['reasoning_tokens'] for x in rows),action_argument_tokens=sum(x['action_argument_tokens'] for x in rows),per_decision=rows)
        (p.parent/'common_text_metrics.json').write_text(json.dumps(result,indent=2)+'\n');seen.add(p.parent.name)
        print(json.dumps({'id':p.parent.name,'reasoning_tokens':result['reasoning_tokens'],'completed':len(seen)}),flush=True)
    if len(seen)<3:time.sleep(20)
