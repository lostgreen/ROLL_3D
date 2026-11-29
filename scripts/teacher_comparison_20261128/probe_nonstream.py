"""One nonstream probe to isolate SSE from provider reasoning availability."""
from pathlib import Path
import gzip,json,time,urllib.request
ROOT=Path('/data/zgw/teacher_comparison_20261128');REPO=Path('/m2v_intern/xuboshen/zgw/ROLL');out=ROOT/'capability/ds_nonstream';out.mkdir(exist_ok=False)
cfg=json.loads((REPO/'artifacts/indoor_qwen_200rollout_20261121/config.json').read_text());key=Path(cfg['key_file']).read_text().strip()
with gzip.open(ROOT/'capability/ds/call_1/request.json.gz','rt') as f:payload=json.load(f)
payload['stream']=False;payload.pop('stream_options',None)
with gzip.open(out/'request.json.gz','wt') as f:json.dump(payload,f)
started=time.time();req=urllib.request.Request(cfg['base_url'].rstrip('/')+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
try:
    with urllib.request.urlopen(req,timeout=240) as r:response=json.load(r)
    (out/'response.json').write_text(json.dumps(response,ensure_ascii=False,indent=2))
    msg=response['choices'][0]['message'];result=dict(http_status=200,seconds=time.time()-started,response_model=response.get('model'),message_keys=list(msg),reasoning_chars=len(msg.get('reasoning_content') or '')+len(msg.get('reasoning') or ''),native_calls=len(msg.get('tool_calls') or []),usage=response.get('usage'))
except Exception as e:result=dict(error_type=type(e).__name__,http_status=getattr(e,'code',None),seconds=time.time()-started)
(ROOT/'ds_nonstream_probe.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False))
