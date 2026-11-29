"""Offline historical-Qwen / current-DS exports; never sends model requests."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,subprocess,time
ROOT=Path('/data/zgw/teacher_comparison_20261128');PY='/m2v_intern/xuboshen/zgw/venvs/roll3d_native_20261113/bin/python';BLENDER='/m2v_intern/xuboshen/zgw/astra_scene_lab/tools/blender-4.5.12/blender'
def read(p):return json.loads(p.read_text())
def export(key):
    label,sid=key;out=ROOT/'comparison'/sid/label;out.mkdir(parents=True,exist_ok=True)
    with (out/'render.log').open('w') as f:p=subprocess.run([BLENDER,'-b','--threads','4','--python',str(ROOT/'code/render_compare.py'),'--','--model',label,'--id',sid],stdout=f,stderr=subprocess.STDOUT,timeout=600,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
    (out/'export_status.json').write_text(json.dumps(dict(exit_code=p.returncode,at=time.time())))
    return key,p.returncode
while not (ROOT/'historical_qwen_sources.json').exists():time.sleep(5)
ids=list(read(ROOT/'historical_qwen_sources.json'));seen=set()
for _ in range(3000):
    pending=[];terminal_ds=0
    for sid in ids:
        for label in ['qwen','ds']:
            if label=='qwen':source=Path(read(ROOT/'historical_qwen_sources.json')[sid]['blend'])
            else:
                p=ROOT/'ds/runs'/sid/'status.json'
                if not p.exists():continue
                s=read(p)
                if s.get('phase')!='terminal' or not s.get('episode'):continue
                terminal_ds+=1;source=Path(s['episode'])/'scene.blend'
                if not source.exists():continue
            digest=hashlib.sha256(source.read_bytes()).hexdigest();key=(label,sid,digest)
            if key in seen:continue
            receipt=ROOT/'comparison'/sid/label/'receipt.json'
            if receipt.exists() and read(receipt).get('source_sha256')==digest:seen.add(key);continue
            pending.append((label,sid));seen.add(key)
    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(export,pending):print(json.dumps(result),flush=True)
        with (ROOT/'summarize.log').open('a') as f:subprocess.run([PY,str(ROOT/'code/summarize.py')],stdout=f,stderr=subprocess.STDOUT)
    if terminal_ds==5 and len(seen)>=10:break
    time.sleep(15)
with (ROOT/'summarize.log').open('a') as f:subprocess.run([PY,str(ROOT/'code/summarize.py')],stdout=f,stderr=subprocess.STDOUT);subprocess.run([PY,str(ROOT/'code/package_review.py')],stdout=f,stderr=subprocess.STDOUT)
(ROOT/'primary_export_done.json').write_text(json.dumps(dict(at=time.time(),count=len(seen))))
