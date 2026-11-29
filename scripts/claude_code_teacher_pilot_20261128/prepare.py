"""Task-only copies, frozen receipts and native runtime inventory; no model requests."""
from pathlib import Path
import hashlib,json,shutil,subprocess,sys
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');ROOT.mkdir(exist_ok=True)
OLD=Path('/data/zgw/teacher_comparison_20261128');REPO=Path('/m2v_intern/xuboshen/zgw/ROLL')
SID=['scene_001','scene_081','scene_171','scene_021','scene_131']
def read(p):return json.loads(p.read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
cfg=read(OLD/'ds/config.json');frozen=read(OLD/'frozen_tasks.json');source=Path(cfg['root'])/'public'
rt=ROOT/'runtime';src=rt/'source';src.mkdir(exist_ok=True)
if not (src/'v2s_integration').exists():
    shutil.copytree(REPO/'v2s_integration',src/'v2s_integration',symlinks=False,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git'))
cpu=Path(cfg['root'])/'cpu_runtime';dump(ROOT/'runtime_paths.json',dict(venv=sys.prefix,base_prefix=sys.base_prefix,python=sys.executable,source=str(src),cpu_runtime=str(cpu.resolve()),blender='/m2v_intern/xuboshen/zgw/astra_scene_lab/tools/blender-4.5.12'))
code=ROOT/'code';code.mkdir(exist_ok=True)
for name in ['base_runner.py','nonstream_transport.py']:
    shutil.copyfile(OLD/'code'/name,code/name)
rows=[]
for sid in SID:
    r=next(x for x in frozen['rows'] if x['id']==sid);original=source/sid/'task.json';task=read(original);run=ROOT/'runs'/sid;inputs=run/'task';inputs.mkdir(parents=True,exist_ok=True);out=run/'output';out.mkdir(exist_ok=True)
    initial=Path(task['initial_blend']);assert sha(initial)==r['initial_blend_sha256'];shutil.copyfile(initial,inputs/'initial.blend');task['initial_blend']='/task/initial.blend';task['blender_bin']='/runtime/blender/blender'
    ref=[]
    for i,item in enumerate(task['references']):
        p=Path(item['image']);assert sha(p)==r['reference_sha256'][i];name='reference_%d%s'%(i,p.suffix);shutil.copyfile(p,inputs/name);item['image']='/task/'+name;ref.append(dict(path='/task/'+name,sha256=sha(p)))
    public=run/'harness/public'/sid;public.mkdir(parents=True,exist_ok=True);dump(public/'task.json',task)
    localcfg={**cfg,'root':'/runtime/harness','repo':'/runtime/source','max_steps':25,'max_output_tokens':32768,'max_episode_seconds':10800,'model':'deepseek-v4-1-flash-261017','code_hashes':cfg.get('code_hashes',{})}
    # Credentials and remote endpoint are owned exclusively by the external broker.
    for key in ['key_file','base_url','rows','pricing']:localcfg.pop(key,None)
    dump(run/'harness/config.json',localcfg);dump(inputs/'public_task.json',task)
    rows.append(dict(id=sid,split='train',purpose='teacher_diagnostic',initial_sha256=sha(inputs/'initial.blend'),reference_images=ref,original_task_sha256=sha(original),path_only_task_adaptation=True,model='deepseek-v4-1-flash-261017',max_upstream_generation_HTTP_calls=25,max_cli_turns=25))
dump(ROOT/'manifest.json',dict(rows=rows,baseline='Prior DS5 and historical Qwen only; no new Qwen',new_root_only=True,CLI_version=read(ROOT/'sdk_cli_receipt.json')['version'],model_fallback_allowed=False))
dump(ROOT/'queue_status.json',dict(state='prepared',active=None,queued=SID,completed=[],no_model_requests_yet=True))
print(json.dumps(dict(prepared=len(rows),source_files=sum(1 for p in src.rglob('*') if p.is_file()),all_frozen_hashes_match=True)))
