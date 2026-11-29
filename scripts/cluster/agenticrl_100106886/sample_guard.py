"""Bounded real NVML window; statuses/logs remain artifact files."""
import argparse,json,time
from pathlib import Path
from gpu_util_guard import NVML,ROOT,SHARED,read,dump,HOST
import socket
assert socket.gethostname()==HOST
ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=int,default=120);a=ap.parse_args()
nv=NVML();samples=[];end=time.monotonic()+a.seconds
while time.monotonic()<end:
    samples.append(dict(at=time.time(),rows=nv.sample()));time.sleep(1)
status=read(ROOT/'status.json')
report=dict(passed=all(r['util']>=85 for s in samples for r in s['rows']) and status['ready'],
    at=time.time(),seconds=a.seconds,samples=len(samples),host=HOST,
    per_gpu=[dict(gpu=i,min_util=min(s['rows'][i]['util'] for s in samples),
        mean_util=round(sum(s['rows'][i]['util'] for s in samples)/len(samples),1),
        low_samples=sum(s['rows'][i]['util']<85 for s in samples),
        max_memory_mib=max(s['rows'][i]['memory_mib'] for s in samples),
        final_duty=status['per_gpu'][i]['duty']) for i in range(8)],
    target=status['target'],guard_ready=status['ready'],actual_training_running=False)
dump(SHARED/'acceptance_window.json',report)
dump(ROOT/'acceptance_samples.json',samples)
print(json.dumps(report),flush=True)
