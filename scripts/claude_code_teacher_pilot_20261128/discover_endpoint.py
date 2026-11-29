from pathlib import Path
import json,urllib.request,urllib.error
ROOT=Path("/data/zgw/claude_code_teacher_pilot_20261128")
def dump(n,v):(ROOT/n).write_text(json.dumps(v,indent=2)+"\n")
cfg=json.loads(Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121/config.json').read_text());key=Path(cfg['key_file']).read_text().strip();base=cfg['base_url'].rstrip('/')
results=[]
for path in ['/v1/messages','/openapi.json','/v1/models']:
    req=urllib.request.Request(base+path,headers={'Authorization':'Bearer '+key,'x-api-key':key,'anthropic-version':'2023-06-01'})
    try:
        with urllib.request.urlopen(req,timeout=30) as r:status=r.status;body=r.read(2000000)
    except urllib.error.HTTPError as e:status=e.code;body=e.read(8000)
    except Exception as e:results.append(dict(path=path,error=type(e).__name__));continue
    row=dict(path=path,status=status,bytes=len(body))
    try:
        d=json.loads(body);row['json_keys']=list(d)[:20] if isinstance(d,dict) else []
        if path=='/openapi.json' and isinstance(d,dict):row['native_paths']=[p for p in d.get('paths',{}) if 'message' in p or 'anthropic' in p]
        if path=='/v1/models':
            data=d.get('data',d.get('models',[]));row['ds_candidates']=[{k:x.get(k) for k in ['id','owned_by']} for x in data if 'deepseek' in str(x.get('id','')).lower() and ('4-1' in str(x.get('id','')) or '4.1' in str(x.get('id','')))][:20]
        if status>=400:row['error_code']=str(d.get('error',{}).get('code',''))[:100] if isinstance(d.get('error'),dict) else None
    except Exception:row['not_json']=True
    results.append(row)
dump('endpoint_discovery.json',results);print(json.dumps(dict(endpoint_discovery=results)),flush=True)
