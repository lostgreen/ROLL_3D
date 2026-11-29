"""Compact process/trajectory/SSE summaries, no raw model text."""
from pathlib import Path
from collections import Counter
import json,time
OUT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
result={'at':time.time(),'rows':[]}
for model in ['ds','qwen']:
    for p in sorted((OUT/model/'runs').glob('*/status.json')):
        x=read(p);rs=x.get('records',[])
        result['rows'].append(dict(model=model,id=x.get('id'),status=x.get('status'),phase=x.get('phase'),steps=x.get('steps'),current_step=x.get('current_step'),termination=x.get('termination_reason'),error=x.get('error'),phase_age=round(time.time()-x.get('updated_at',time.time()),1),api_seconds=round(sum(r.get('seconds',0) for r in rs),2),tool_seconds=round(sum(r.get('tool_seconds',0) for r in rs),2),errors=dict(Counter(r.get('tool_error') for r in rs if r.get('tool_error'))),transport=len(x.get('failed_transport_attempts',[]))))
p=OUT/'batch_status.json'
if p.exists():result['batch']={k:v for k,v in read(p).items() if k!='completed'}
for label in ['ds','ds_enable','qwen']:
    p=OUT/'capability'/label/'call_1/response.sse'
    if not p.exists():continue
    events=[json.loads(l[5:]) for l in p.read_text().splitlines() if l.startswith('data:') and l[5:].strip()!='[DONE]']
    deltas=[c.get('delta',{}) for e in events for c in e.get('choices',[])]
    result['sse_'+label]={'frames':len(events),'delta_keys':dict(Counter(k for d in deltas for k in d)),'reasoning_chars':sum(len(d.get('reasoning_content') or '') for d in deltas)}
(OUT/'compact_status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False))
