"""Wait for terminal official episodes and export fixed-camera reviews."""
from pathlib import Path
import concurrent.futures,json,os,subprocess,time
ROOT=Path('/data/zgw/teacher_comparison_20261128');PY='/m2v_intern/xuboshen/zgw/venvs/roll3d_native_20261113/bin/python';BLENDER='/m2v_intern/xuboshen/zgw/astra_scene_lab/tools/blender-4.5.12/blender'
def read(p):return json.loads(p.read_text())
def export(label,sid):
    out=ROOT/'comparison'/sid/label;out.mkdir(parents=True,exist_ok=True)
    with (out/'render.log').open('w') as f:
        p=subprocess.run([BLENDER,'-b','--threads','4','--python',str(ROOT/'code/render_compare.py'),'--','--model',label,'--id',sid],stdout=f,stderr=subprocess.STDOUT,timeout=600,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    (out/'export_status.json').write_text(json.dumps(dict(exit_code=p.returncode,at=time.time())))
    return label,sid,p.returncode
seen=set();started=time.time()
while time.time()-started<16000:
    tasks=[]
    for label in ['ds','qwen']:
        for p in (ROOT/label/'runs').glob('*/status.json'):
            s=read(p);key=(label,p.parent.name)
            if s.get('phase')=='terminal' and s.get('episode') and key not in seen:
                tasks.append(key);seen.add(key)
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(lambda x:export(*x),tasks):print(json.dumps(result),flush=True)
        with (ROOT/'summarize.log').open('a') as f:subprocess.run([PY,str(ROOT/'code/summarize.py')],stdout=f,stderr=subprocess.STDOUT)
    batch=ROOT/'batch_status.json'
    if batch.exists() and read(batch).get('state') in ['complete','engineering_gate_failed'] and len(seen)>=len(read(batch).get('completed',[])):break
    time.sleep(15)
(ROOT/'export_done.json').write_text(json.dumps(dict(count=len(seen),at=time.time())))
