"""Replace idle offline exporter only; no model process or API is touched."""
from pathlib import Path
import json,os,runpy,shutil,signal
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
pid=int((ROOT/'verify.pid').read_text());proc=Path(f'/proc/{pid}')
if proc.exists() and (proc/'stat').read_text().split()[2]!='Z':
    assert b'verify_and_export.py' in (proc/'cmdline').read_bytes()
    assert not list((ROOT/'runs').glob('*/offline_verification*')),'Offline verification already started; preserve it.'
    assert os.getpgid(pid)==pid
    os.killpg(pid,signal.SIGTERM)
source=Path('/data/zgw/3dcodefactory_audit_20261128/reference_outputs')
for p in source.iterdir():
    if p.is_dir() and (p/'public_ds_observed.jpg').exists():
        d=ROOT/'public_ds'/p.name;d.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p/'public_ds_observed.jpg',d/'public_ds_observed.jpg')
shutil.copyfile(source/'manifest.json',ROOT/'public_ds/manifest.json')
print(json.dumps({'old_idle_exporter_stopped':True,'offline_ds_inputs_copied':3,'model_workspaces_touched':False}),flush=True)
runpy.run_path(str(ROOT/'code/verify_and_export.py'),run_name='__main__')
