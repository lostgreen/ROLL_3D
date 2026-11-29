"""Incremental terminal figures and view/hash evidence; no render or model request."""
from pathlib import Path
import datetime,hashlib,json,tarfile
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[];rows=[]
for sid in ['01_single_brass_wall_sconce','02_interior_future_bedroom']:
    run=ROOT/'runs'/sid;s=read(run/'status.json');assert s['phase']=='terminal';image=run/'output/final.png';assert image.resolve().is_relative_to((run/'output').resolve())
    views=[]
    for p in sorted(run.glob('decision_*/tools.json')):
        step=int(p.parent.name.split('_')[1])
        for x in read(p):
            o=x.get('observation',{})
            if x['name']=='view_image' and o.get('sha256'):
                views.append(dict(step=step,path=o['image_path'],sha256=o['sha256'],followed_by_successful_response=(run/f'decision_{step+1:03d}/record.json').exists()))
    rows.append(dict(id=sid,terminal=True,turn=s['turn'],reason=s.get('reason'),wall_seconds=s['wall_seconds'],final_png=dict(bytes=image.stat().st_size,sha256=sha(image),mtime_utc=datetime.datetime.fromtimestamp(image.stat().st_mtime,datetime.timezone.utc).isoformat()),matching_views=[v for v in views if v['sha256']==sha(image)],last_successful_view=views[-1] if views else None))
    files += [image]+[p for p in (run/'task').iterdir() if p.suffix.lower() in ['.jpg','.png']]
    files += [p for p in [run/'status.json',run/'delivery_audit.json',run/'common_text_metrics.json',run/'reasoning.txt',run/'output/__audit_reopened.png',ROOT/'public_ds'/sid/'public_ds_observed.jpg'] if p.exists()]
manifest=ROOT/'terminal_first_two_receipt.json';manifest.write_text(json.dumps(rows,indent=2)+'\n');files.append(manifest)
bundle=ROOT/'terminal_first_two.tar.gz'
with tarfile.open(bundle,'w:gz',dereference=True) as t:
    for p in files:t.add(p,arcname=str(p.relative_to(ROOT)))
receipt=dict(path=str(bundle),bytes=bundle.stat().st_size,sha256=sha(bundle),cases=2)
(ROOT/'terminal_first_two_bundle_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
