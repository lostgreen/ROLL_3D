"""Copy only existing images whose bytes still match a successful view_image record."""
from pathlib import Path
import datetime,hashlib,json,shutil,tarfile
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
def read(p):return json.loads(p.read_text())
def sha(data):return hashlib.sha256(data).hexdigest()
dest=ROOT/'intermediate_review';dest.mkdir(exist_ok=True);rows=[]
for sid in ['01_single_brass_wall_sconce','02_interior_future_bedroom']:
    run=ROOT/'runs'/sid;state=read(run/'status.json');selected=None
    for p in sorted(run.glob('decision_*/tools.json'),reverse=True):
        for tool in reversed(read(p)):
            obs=tool.get('observation',{});name=obs.get('image_path','')
            if tool['name']!='view_image' or '/output/' not in name:continue
            source=(run/'output'/name.split('/output/',1)[1]).resolve()
            if not source.is_relative_to((run/'output').resolve()) or not source.is_file():continue
            data=source.read_bytes()
            if sha(data)!=obs.get('sha256'):continue
            out=dest/sid;out.mkdir(exist_ok=True);copy=out/(p.parent.name+'__'+source.name);copy.write_bytes(data)
            refs=[]
            for ref in (run/'task').iterdir():
                if ref.suffix.lower() in ['.png','.jpg']:
                    target=out/('reference'+ref.suffix);shutil.copyfile(ref,target);refs.append(str(target.relative_to(ROOT)))
            selected=dict(id=sid,intermediate=True,snapshot_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),current_turn=state['turn'],current_phase=state['phase'],viewed_decision=p.parent.name,source_file=name,copy=str(copy.relative_to(ROOT)),bytes=len(data),sha256=sha(data),matches_successful_view_record=True,reference_copies=refs,no_rerender=True,no_API=True);break
        if selected:break
    rows.append(selected or dict(id=sid,no_still_matching_view_file=True))
(dest/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
bundle=ROOT/'intermediate_review.tar.gz'
with tarfile.open(bundle,'w:gz') as t:
    for p in dest.rglob('*'):
        if p.is_file():t.add(p,arcname=str(p.relative_to(dest)))
print(json.dumps(dict(path=str(bundle),bytes=bundle.stat().st_size,sha256=sha(bundle.read_bytes()),rows=rows)))
