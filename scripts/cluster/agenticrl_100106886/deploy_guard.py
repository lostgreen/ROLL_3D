"""One-time, explicit handover of the selected cluster's known idle heater."""
import hashlib,json,os
from pathlib import Path
import shutil,signal,socket,subprocess,time
from gpu_util_guard import HOST,ROOT,SHARED,NVML,read,dump,ticks
SOURCE=Path(__file__).resolve().parent
OLD=Path('/m2v_intern2/liuxiaokun/launch_scripts/run.py')
OLD_PID=457

def main():
    assert socket.gethostname()==HOST
    assert subprocess.check_output(['hostname'],text=True).strip()==HOST
    oldcmd=Path('/proc/457/cmdline').read_bytes().split(b'\x00')
    assert oldcmd[1:2]==[str(OLD).encode()],oldcmd[:2]
    oldticks=ticks(OLD_PID)
    ROOT.mkdir(exist_ok=True);SHARED.mkdir(parents=True,exist_ok=True)
    receipt=SHARED/'handover_receipt.json';assert not receipt.exists(),'ALREADY_MIGRATED'
    for name in ['gpu_util_guard.py','launch_guard.sh','run_with_guard.sh','sample_guard.py']:
        (ROOT/'code').mkdir(exist_ok=True);shutil.copy2(SOURCE/name,ROOT/'code'/name)
    original=OLD.read_bytes();(SHARED/'original_idle_heater.py').write_bytes(original)
    before=NVML().sample()
    log=(ROOT/'launcher.log').open('a')
    launcher=subprocess.Popen(['/bin/bash',str(ROOT/'code/launch_guard.sh')],stdout=log,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,start_new_session=True)
    log.close();deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        p=ROOT/'status.json'
        if p.exists():
            status=read(p)
            if time.time()-status['at']<4 and status['ready'] and status['all_above_85']:
                assert len(status['per_gpu'])==8
                assert all(0<r['reserved_mib']<512 for r in status['per_gpu']),status['per_gpu']
                break
        time.sleep(2)
    else:raise TimeoutError('NEW_GUARD_NOT_READY; original heater was preserved')
    assert ticks(OLD_PID)==oldticks
    assert Path('/proc/457/cmdline').read_bytes().split(b'\x00')[1]==str(OLD).encode()
    # Only this known occupancy process is stopped. KML launchers and the
    # enclosing sleep100d process remain intact. No training process is touched.
    os.kill(OLD_PID,signal.SIGTERM)
    for _ in range(50):
        try:state=Path('/proc/457/stat').read_text().rsplit(')',1)[1].split()[0]
        except OSError:break
        if state=='Z':break
        time.sleep(.1)
    else:raise RuntimeError('OLD_HEATER_DID_NOT_EXIT')
    (ROOT/'HANDOVER_COMPLETE').write_text(str(time.time())+'\n')
    time.sleep(5)
    after=NVML().sample()
    dump(receipt,dict(passed=True,host=HOST,at=time.time(),old_pid=OLD_PID,old_start_ticks=oldticks,
         old_script=str(OLD),old_sha256=hashlib.sha256(original).hexdigest(),original_script_modified=False,
         new_launcher_pid=launcher.pid,new_guard=str(ROOT/'code/gpu_util_guard.py'),
         before=before,after=after,only_known_idle_heater_stopped=True,training_started=False,
         command_worker_started=False))
    print('EIGHT_GPU_LIGHT_GUARD_HANDOVER_DONE',flush=True)

if __name__=='__main__':main()
