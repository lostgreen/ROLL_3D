"""Bounded A800 inventory; never emits credentials or service URLs."""
from pathlib import Path
import json, urllib.request, urllib.error, hashlib, sys

REPO=Path('/m2v_intern/xuboshen/zgw/ROLL')
OUT=Path('/data/zgw/teacher_comparison_20261128')
OUT.mkdir(parents=True,exist_ok=True)
def dump(name,obj): (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')

cfg=json.loads((REPO/'artifacts/indoor_qwen_200rollout_20261121/config.json').read_text())
key=Path(cfg['key_file']).read_text().strip()
req=urllib.request.Request(cfg['base_url'].rstrip('/')+'/v1/models',headers={'Authorization':'Bearer '+key})
try:
    with urllib.request.urlopen(req,timeout=45) as r: models=json.load(r)
    dump('model_catalog.json',models)
    data=models.get('data',models.get('models',[])) if isinstance(models,dict) else models
    selected=[x for x in data if any(s in str(x).lower() for s in ['deepseek','qwen3.8'])]
    dump('candidate_catalog.json',selected)
    print(json.dumps({'catalog_status':200,'catalog_count':len(data),'candidates':selected},ensure_ascii=False))
except Exception as e:
    status={'catalog_status':getattr(e,'code',None),'error_type':type(e).__name__}
    if isinstance(e,urllib.error.HTTPError):
        body=e.read().decode(errors='replace').replace(key,'[redacted]')
        dump('catalog_error.json',dict(**status,body=body))
    print(json.dumps(status))

for name in ['indoor_scene_gallery_20261120','raw_cot_sft_eval_readiness_20261123','raw_cot_sft_preflight_20261121']:
    p=REPO/'artifacts'/name
    print(name, [x.name for x in p.iterdir() if x.is_file()][:35])
    if (p/'code').exists():print(name+'_code',[x.name for x in (p/'code').iterdir()][:30])
    if (p/'data').exists():print(name+'_data',[x.name for x in (p/'data').iterdir()][:30])
