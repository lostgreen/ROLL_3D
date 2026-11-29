"""Fill the first released external slot; atomic task directory claims remain unique."""
import sys,time
import run as runner
ROOT=runner.ROOT
sources=sorted(p for p in runner.SOURCE.iterdir() if p.is_dir() and (p/'task.json').exists())
ids=[runner.read(p/'task.json')['task_id'] for p in sources]
def active(sid):
    run=ROOT/'runs'/sid;p=run/'status.json'
    return run.exists() and (not p.exists() or runner.read(p).get('phase')!='terminal')
if '--now' not in sys.argv:
    while sum(active(sid) for sid in ids)>=2:time.sleep(10)
try:runner.run_one(sources[2])
except FileExistsError:pass # Existing owner keeps its paid trajectory; no resume/resample.
