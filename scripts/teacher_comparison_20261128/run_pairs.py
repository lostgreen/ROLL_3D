"""Run paired first-pass episodes; no content retry or result-dependent replacement."""
from pathlib import Path
import concurrent.futures,json,os,sys,time
OUT=Path('/data/zgw/teacher_comparison_20261128');sys.path.insert(0,str(OUT/'code'));sys.path.insert(0,'/m2v_intern/xuboshen/zgw/ROLL')
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
import base_runner as base
manifest=base.read(OUT/'frozen_tasks.json')
cap=base.read(OUT/'capability_results.json')
assert len(cap)==2 and all(x.get('image_passed') and x.get('roundtrip_passed') for x in cap),'CAPABILITY_GATE_FAILED'
# Reasoning availability is reported separately; image/tool comparability gates scene runs.
cfgs={x:base.read(OUT/x/'config.json') for x in ['ds','qwen']}
for cfg in cfgs.values():
    for rel,expected in cfg['code_hashes'].items():assert base.sha(Path(cfg['repo'])/rel)==expected,rel
states=[]
def run(label,sid):
    t=time.time();s=base.episode(cfgs[label],sid)
    return dict(model=label,id=sid,status=s.get('status'),steps=s.get('steps'),termination_reason=s.get('termination_reason'),error_type=s.get('error_type'),error=s.get('error'),elapsed_seconds=time.time()-t)
for index,row in enumerate(manifest['rows']):
    sid=row['id'];base.dump(OUT/'batch_status.json',dict(state='running',pair=sid,completed=states,updated_at=time.time()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(run,label,sid) for label in ['ds','qwen']]
        for f in concurrent.futures.as_completed(futures):
            states.append(f.result());base.dump(OUT/'batch_status.json',dict(state='running',pair=sid,completed=states,updated_at=time.time()))
    if any(x['status']=='failed' and not x.get('steps') for x in states[-2:]):
        base.dump(OUT/'batch_status.json',dict(state='engineering_gate_failed',pair=sid,completed=states,updated_at=time.time()));raise SystemExit(2)
    if index==2:base.dump(OUT/'first_three_receipt.json',dict(completed=states,at=time.time()))
base.dump(OUT/'batch_status.json',dict(state='complete',completed=states,updated_at=time.time()))
