#!/bin/bash
# The guard outlives the command on success, error, and signal termination.
set -euo pipefail
[ "$#" -gt 0 ] || { echo 'Usage: run_with_guard.sh foreground-training-command [args...]' >&2; exit 2; }
/root/miniconda3/bin/python - <<'PY'
import json,time,socket,os
from pathlib import Path
assert socket.gethostname()=='aiplatform-wlf2-ge78-59.idchb2az2.hb2.kwaidc.com'
p=Path('/tmp/agenticrl_gpu_guard_20261128/status.json');v=json.loads(p.read_text())
assert time.time()-v['at']<5 and v['ready'] and len(v['per_gpu'])==8,'GUARD_NOT_READY'
assert v['all_above_85'],'GPU_UTILIZATION_NOT_READY'
pid=os.getppid()
start=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]
d=p.parent/'training';d.mkdir(exist_ok=True)
f=d/(str(pid)+'.json');tmp=f.with_suffix('.tmp')
tmp.write_text(json.dumps(dict(pid=pid,start_ticks=start,host=socket.gethostname(),at=time.time())))
tmp.replace(f)
deadline=time.monotonic()+60
while time.monotonic()<deadline:
 v=json.loads(p.read_text())
 if (time.time()-v['at']<5 and v['ready'] and v['registered_training_active']
     and all(r.get('memory_mode')=='light' and r.get('idle_pad_mib')==0
             and r['memory_mib']<3000 for r in v['per_gpu'])):break
 time.sleep(.25)
else:
 f.unlink(missing_ok=True)
 raise RuntimeError('IDLE_MEMORY_NOT_RELEASED; training not launched')
print('Registered foreground training: filler paused outside Beijing :55–:05, automatic idle filling after exit.',flush=True)
PY
exec "$@"
