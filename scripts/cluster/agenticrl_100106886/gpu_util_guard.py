"""Eight-GPU utilization filler for one explicitly selected KML cluster.

No command mailbox or training execution. Each GPU has a small fixed allocation,
a single in-flight CUDA graph, an hourly schedule, and a live status.
"""
import argparse
from collections import deque
import ctypes as C
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

HOST='aiplatform-wlf2-ge78-59.idchb2az2.hb2.kwaidc.com'
ROOT=Path('/tmp/agenticrl_gpu_guard_20261128')
SHARED=Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/cluster_gpu_guard_20261128')
N=8
# The original nvidia-smi 41125 MiB corresponds to NVML v1 used=41676.5
# on this driver (551.5 MiB reserved overhead). Round up to preserve its level.
IDLE_TARGET_MIB=41677

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(value,separators=(',',':'))+'\n');tmp.replace(path)
def read(path):return json.loads(Path(path).read_text())
def ticks(pid):
    try:return Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[19]
    except OSError:return None

def hourly_boost(at):
    """Beijing :55:00 through :04:59, independent of the container timezone."""
    phase=(at+8*3600)%3600
    return phase>=55*60 or phase<5*60

def training_active():
    # Markers are PID identities, never commands. The launcher registers itself
    # immediately before exec, so completion/SIGKILL also restores idle filling.
    for p in (ROOT/'training').glob('*.json'):
        try:
            s=read(p);pid=s['pid']
            if s['host']!=HOST or ticks(pid)!=s['start_ticks']:continue
            state=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()[0]
            if state!='Z':return True
        except (OSError,ValueError,KeyError):pass
    return False

def control_mode(at,training,handover):
    if not handover:return 'handover_full'
    if not training:return 'idle_full'
    return 'training_hourly_full' if hourly_boost(at) else 'training_no_filler'

class Util(C.Structure):_fields_=[('gpu',C.c_uint),('memory',C.c_uint)]
class Memory(C.Structure):_fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
class NVML:
    def __init__(self):
        self.lib=C.CDLL('libnvidia-ml.so.1');self.check(self.lib.nvmlInit_v2())
        count=C.c_uint();self.check(self.lib.nvmlDeviceGetCount_v2(C.byref(count)));assert count.value==N
        self.handles=[]
        for i in range(N):
            h=C.c_void_p();self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(i,C.byref(h)));self.handles.append(h)
    @staticmethod
    def check(code):
        if code:raise RuntimeError('NVML_ERROR_'+str(code))
    def sample(self):
        rows=[]
        for i,h in enumerate(self.handles):
            u=Util();m=Memory()
            self.check(self.lib.nvmlDeviceGetUtilizationRates(h,C.byref(u)))
            self.check(self.lib.nvmlDeviceGetMemoryInfo(h,C.byref(m)))
            rows.append(dict(gpu=i,util=u.gpu,memory_mib=round(m.used/1048576,1)))
        return rows
    def memory_mib(self,gpu):
        m=Memory();self.check(self.lib.nvmlDeviceGetMemoryInfo(self.handles[gpu],C.byref(m)))
        return m.used/1048576

def worker(gpu):
    import torch
    torch.set_num_threads(1);torch.cuda.set_device(gpu)
    lock=(ROOT/('gpu'+str(gpu)+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *_:stop.__setitem__(0,True))
    stream=torch.cuda.Stream(device=gpu,priority=0)
    a=torch.ones((2048,2048),device=gpu,dtype=torch.bfloat16)
    b=torch.full_like(a,.0001);out=torch.empty_like(a)
    with torch.cuda.stream(stream):
        for _ in range(3):torch.mm(a,b,out=out)
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        for _ in range(64):torch.mm(a,b,out=out)
    stream.synchronize()
    assert bool(torch.isfinite(out).all())
    nv=NVML();idle_pad=None;desired_memory=0;pad_error=None;last_resize=0
    statepath=ROOT/('worker_'+str(gpu)+'.json');last_write=0;last_control=0;duty=1.
    try:
        while not stop[0] and not (ROOT/'STOP').exists():
            now=time.monotonic()
            if now-last_control>.2:
                try:
                    p=ROOT/'control.json';ctl=read(p)
                    duty=ctl['duties'][gpu] if time.time()-ctl['at']<3 else 1.
                    if time.time()-ctl['at']<3:desired_memory=ctl.get('idle_memory_target_mib',0)
                except (OSError,ValueError,KeyError):duty=1.
                duty=max(0.,min(1.,float(duty)));last_control=now
            if not desired_memory and idle_pad is not None:
                del idle_pad;idle_pad=None;torch.cuda.empty_cache();pad_error=None
            if desired_memory and idle_pad is None and now-last_resize>5:
                last_resize=now
                need=max(0,int((desired_memory-nv.memory_mib(gpu))*1048576))
                try:
                    if need>1048576:idle_pad=torch.empty((need//2,),dtype=torch.bfloat16,device=gpu)
                    pad_error=None
                except torch.cuda.OutOfMemoryError:
                    idle_pad=None;torch.cuda.empty_cache();pad_error='IDLE_PADDING_OOM; compute kept active'
            if duty==0:
                time.sleep(.1)
            else:
                start=time.monotonic()
                with torch.cuda.stream(stream):graph.replay()
                # Do not queue a backlog of filler kernels ahead of training.
                stream.synchronize()
                elapsed=time.monotonic()-start
                if duty<.999:time.sleep(min(.02,elapsed*(1/duty-1)))
            if now-last_write>1:
                dump(statepath,dict(gpu=gpu,pid=os.getpid(),start_ticks=ticks(os.getpid()),at=time.time(),
                     duty=duty,ready=True,graph_repeats=64,one_graph_in_flight=True,
                     memory_mode='idle_large' if desired_memory else 'light',pad_error=pad_error,
                     idle_pad_mib=round(idle_pad.numel()*idle_pad.element_size()/1048576,1) if idle_pad is not None else 0,
                     allocated_mib=round(torch.cuda.memory_allocated()/1048576,1),
                     reserved_mib=round(torch.cuda.memory_reserved()/1048576,1)))
                last_write=now
    finally:dump(statepath,dict(gpu=gpu,pid=os.getpid(),at=time.time(),ready=False,state='stopped'))

def alive(state,gpu):
    if not state or state.get('gpu')!=gpu or not state.get('ready'):return False
    pid=state.get('pid');actual=ticks(pid)
    if not actual or actual!=state.get('start_ticks'):return False
    try:return 'gpu_util_guard.py' in Path('/proc/'+str(pid)+'/cmdline').read_text()
    except OSError:return False

def guard():
    lock=(ROOT/'guard.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    nv=NVML();duties=[1.]*N;children={};history=deque(maxlen=1800);last_shared=0
    (ROOT/'guard.pid').write_text(str(os.getpid())+'\n')
    while not (ROOT/'STOP').exists():
        started=time.monotonic();states=[]
        for gpu in range(N):
            p=ROOT/('worker_'+str(gpu)+'.json')
            try:state=read(p)
            except (OSError,ValueError):state={}
            child=children.get(gpu)
            if not alive(state,gpu) and (child is None or child.poll() is not None):
                with (ROOT/('worker_'+str(gpu)+'.log')).open('a') as log:
                    children[gpu]=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--gpu',str(gpu)],
                         stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            states.append(state)
        try:sample=nv.sample();sensor_error=None
        except Exception as e:sample=[dict(gpu=i,util=None,memory_mib=None) for i in range(N)];sensor_error=str(e)
        at=time.time();training=training_active()
        handed_over=(ROOT/'HANDOVER_COMPLETE').exists() and not (ROOT/'MEMORY_HANDOVER').exists()
        mode=control_mode(at,training,handed_over)
        for i,row in enumerate(sample):
            if mode=='training_no_filler':duties[i]=0.
            else:duties[i]=1.
        dump(ROOT/'control.json',dict(at=at,duties=duties,target=100,floor=85,mode=mode,
             idle_memory_target_mib=IDLE_TARGET_MIB if mode=='idle_full' else 0))
        if all(r['util'] is not None for r in sample):history.append([r['util'] for r in sample])
        window=list(history)[-60:]
        values=[r['util'] for r in sample if r['util'] is not None]
        status=dict(at=at,host=socket.gethostname(),pid=os.getpid(),mode=mode,
            target=100,floor=85,scope='eight GPUs individually',sensor_error=sensor_error,
            ready=all(alive(s,i) and at-s.get('at',0)<5 for i,s in enumerate(states)),
            per_gpu=[dict(**row,duty=round(duties[i],3),worker_pid=states[i].get('pid'),
                    worker_age=round(at-states[i].get('at',0),1),
                    reserved_mib=states[i].get('reserved_mib'),
                    memory_mode=states[i].get('memory_mode'),idle_pad_mib=states[i].get('idle_pad_mib'),
                    pad_error=states[i].get('pad_error'),
                    mean_60s=round(sum(v[i] for v in window)/len(window),1) if window else None,
                    min_60s=min(v[i] for v in window) if window else None) for i,row in enumerate(sample)],
            minimum_util=min(values) if values else None,all_above_85=len(values)==N and min(values)>=85,
            low_samples_60s=[sum(v[i]<85 for v in window) for i in range(N)],
            registered_training_active=training,hourly_boost=hourly_boost(at),
            boost_schedule='Asia/Shanghai, every hour :55:00 to next :05:00 (exclusive)',
            full_on_stale_control=True,training_priority=True)
        dump(ROOT/'status.json',status)
        if at-last_shared>=5:
            try:dump(SHARED/'status.json',status)
            except OSError:pass
            last_shared=at
        time.sleep(max(.05,1-(time.monotonic()-started)))

if __name__=='__main__':
    assert socket.gethostname()==HOST,'WRONG_CLUSTER_HOST'
    ROOT.mkdir(exist_ok=True)
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['guard','worker']);ap.add_argument('--gpu',type=int,choices=range(N))
    args=ap.parse_args()
    if args.mode=='worker':worker(args.gpu)
    else:guard()
