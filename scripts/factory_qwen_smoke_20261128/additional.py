"""Overlap one extra public task; atomic workspace creation forbids duplicate API."""
from pathlib import Path
import json,os,time
import run as runner
ROOT=runner.ROOT
sources=sorted(p for p in runner.SOURCE.iterdir() if p.is_dir() and (p/'task.json').exists())
first=ROOT/'runs'/runner.read(sources[0]/'task.json')['task_id']
def terminal(run):
    p=run/'status.json'
    return p.exists() and runner.read(p).get('phase')=='terminal'
while not terminal(first):
    successful=any(x.get('name')=='exec' and x.get('observation',{}).get('exit_code')==0 for p in first.glob('decision_*/tools.json') for x in runner.read(p))
    files=any(p.is_file() and not p.is_symlink() for p in (first/'output').rglob('*'))
    if successful and files:break
    time.sleep(10)
runner.dump(ROOT/'additional_worker.json',dict(pid=os.getpid(),first_workspace=str(first),gate='Successful exec + actual output file, or first terminal',max_concurrent_external_tasks=2,atomic_claim='run.mkdir(exist_ok=False) before credentials/API',original_controller_future_collision='FileExistsError stops before any duplicate HTTP'))
for source in sources[1:]:
    run=ROOT/'runs'/runner.read(source/'task.json')['task_id']
    try:runner.run_one(source)
    except FileExistsError:
        # Existing controller owns this task; never resume or sample it again.
        while not terminal(run):time.sleep(15)
    runner.dump(ROOT/'batch_status.json',dict(rows=[{k:s.get(k) for k in ['id','state','turn','reason','wall_seconds','error']} for p in sorted((ROOT/'runs').glob('*/status.json')) for s in [runner.read(p)]],updated_at=time.time(),complete=all(terminal(ROOT/'runs'/runner.read(p/'task.json')['task_id']) for p in sources)))
