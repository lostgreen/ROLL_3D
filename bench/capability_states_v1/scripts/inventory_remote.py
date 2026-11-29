"""Read-only scoped inventory. Never emits prompts, model responses or secrets.

python inventory_remote.py --out /new/artifact/inventory.json
Writes only --out; does not run Blender, model or old experiment entry points.
"""
import argparse, collections, gzip, hashlib, json, pathlib, time

LAB=pathlib.Path('/m2v_intern/xuboshen/zgw/astra_scene_lab')
OLD=LAB/'experiments/judge_hint_validation_20261102'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def fact(p,hash_file=False):
    r={'path':str(p),'exists':p.is_file()}
    if r['exists']:
        r.update(bytes=p.stat().st_size,mtime=p.stat().st_mtime)
        if hash_file:r['sha256']=sha(p)
    return r

def run():
    result={'collected_at':time.time(),'scope':'fixed experiment roots only','files':[],'trajectories':[],'local_progress_reviewed':False}
    sources=[]
    for case in ['dormitory_aisle','night_colonnade']:
        result['files'].append(fact(LAB/'inputs'/case/'reference.jpg',True))
        for batch in ['transport_v2','budget_resume_v3']:
            for cond in ['ordinary','geometry_hint']:
                sources.append((case,cond,OLD/batch/'hint/rollouts'/case/cond/'r0'))
    for variant in ['epoch-4','epoch-20']:
        for case in ['harmony_kitchen_02','harmony_office_01']:
            sources.append((case,variant,LAB/'experiments/qwen35_multitraj_20ep_20261106/new_sft25_20261107'/variant/case))
    for variant in ['base','mixed88']:
        for case in ['harmony_kitchen_02','harmony_office_01']:
            sources.append((case,variant,LAB/'experiments/qwen35_multitraj_20ep_20261106/correction25_20261107'/variant/case))
    for case,cond,p in sources:
        row={'case':case,'condition':cond,'path':str(p),'exists':p.exists()}
        if p.exists():
            events=sorted(p.glob('environment/blender_*/step_*/event.json'))
            counts=collections.Counter(); states=[]
            for f in events:
                e=json.loads(f.read_text()); call=e.get('call') or {}; feedback=e.get('feedback') or {}
                counts[(call.get('name','unknown')+':'+feedback.get('status','unknown'))]+=1
                step=e.get('step');snap=p/'checkpoints'/f'step_{step:03d}.blend'
                # A request for t+1 is the evidence of the actual history after t.
                req=p/f'api_{step+1:03d}'/'request.json.gz'
                states.append({'step':step,'event':str(f),'snapshot':fact(snap),'next_api_request':fact(req),'object_count':len(e.get('scene_state',{}).get('objects',[])),'scene_images':[fact(pathlib.Path(x['path'])) for x in e.get('scene_images',[])], 'tool':call.get('name'),'status':feedback.get('status')})
            row.update(action_counts=dict(counts),events=len(events),states=states,
                       checkpoint_count=len(list(p.glob('checkpoints/*.blend'))),
                       request_root_exists=(p/'requests').exists(),
                       local_progress_actions=None,local_progress_note='Execution success is not geometric progress; inspect targeted state pairs')
        result['trajectories'].append(row)
    gt=pathlib.Path('/home/xuboshen/zgw/ROLL/artifacts/indoor_composition_eval_20261020')
    for rel in ['render_v2/private/manifest.json','student_eval_compact_v3/summary.json']:
        result['files'].append(fact(gt/rel,True))
    for p in sorted((gt/'render_v2/cases').glob('*/private/instances.json')):
        result['files'].append(fact(p,True))
    for p in sorted((gt/'student_eval_compact_v3/private_gt').glob('*/scene_info.json')):
        result['files'].append(fact(p,True))
    # Explicit known parent hashes were verified in November; recheck current bytes.
    result['frozen_parents']=[fact(OLD/'transport_v2/hint/rollouts'/c/'ordinary/r0/checkpoints'/f'step_{s:03d}.blend',True) for c,s in [('dormitory_aisle',2),('night_colonnade',5)]]
    return result

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);args=a.parse_args();p=pathlib.Path(args.out)
    if p.exists():raise SystemExit('Refusing to overwrite inventory evidence')
    d=run();p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
    print(json.dumps({'out':str(p),'trajectories':len(d['trajectories']),'existing':sum(x['exists'] for x in d['trajectories']),'events':sum(x.get('events',0) for x in d['trajectories']),'gt_files_found':sum(x['exists'] for x in d['files']),'local_progress_reviewed':False}))
