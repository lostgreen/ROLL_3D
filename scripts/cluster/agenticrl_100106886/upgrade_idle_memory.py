"""Explicit occupancy-only upgrade, covered by the known original heater."""
import hashlib,os,shutil,signal,socket,subprocess,time
from pathlib import Path
from gpu_util_guard import HOST,ROOT,SHARED,NVML,read,dump,ticks,training_active,IDLE_TARGET_MIB

SOURCE=Path(__file__).resolve().parent
OLD=Path('/m2v_intern2/liuxiaokun/launch_scripts/run.py')

def stop_owned(pid,needle,wait=True):
    assert pid>1
    p=Path('/proc/'+str(pid));start=ticks(pid)
    assert start and needle.encode() in (p/'cmdline').read_bytes()
    os.kill(pid,signal.SIGTERM)
    if not wait:return
    for _ in range(100):
        if ticks(pid)!=start:return
        try:
            if (p/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':return
        except FileNotFoundError:return
        time.sleep(.1)
    raise RuntimeError('OWN_OCCUPANCY_PROCESS_DID_NOT_EXIT_'+str(pid))

def main():
    assert socket.gethostname()==HOST and not training_active()
    assert not (ROOT/'STOP').exists()
    initial=read(ROOT/'status.json');assert initial['ready'] and initial['mode']=='idle_full'
    receipt=read(SHARED/'handover_receipt.json')
    assert hashlib.sha256(OLD.read_bytes()).hexdigest()==receipt['old_sha256']
    log=(SHARED/'temporary_original_heater.log').open('a')
    bridge=subprocess.Popen(['/root/miniconda3/bin/python',str(OLD)],stdout=log,stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL,start_new_session=True)
    log.close();nv=NVML();deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        assert bridge.poll() is None,'TEMPORARY_HEATER_EXITED'
        rows=nv.sample()
        if all(r['memory_mib']>40000 and r['util']>=95 for r in rows):break
        time.sleep(1)
    else:raise TimeoutError('TEMPORARY_HEATER_NOT_READY; existing guard preserved')
    # Verify the precise old guard identities before changing only our own set.
    previous=read(ROOT/'status.json')
    supervisor=int((ROOT/'launcher.pid').read_text())
    stop_owned(supervisor,'launch_guard.sh',wait=False)
    stop_owned(previous['pid'],'gpu_util_guard.py')
    for r in previous['per_gpu']:stop_owned(r['worker_pid'],'gpu_util_guard.py')
    (ROOT/'MEMORY_HANDOVER').write_text('temporary heater covers upgrade\n')
    for name in ['gpu_util_guard.py','launch_guard.sh','run_with_guard.sh','sample_guard.py']:
        shutil.copy2(SOURCE/name,ROOT/'code'/name)
    log=(ROOT/'launcher.log').open('a')
    launcher=subprocess.Popen(['/bin/bash',str(ROOT/'code/launch_guard.sh')],stdout=log,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,start_new_session=True)
    log.close();deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        s=read(ROOT/'status.json')
        if s['pid']!=previous['pid'] and time.time()-s['at']<4 and s['ready'] and s['all_above_85']:
            assert all(r.get('memory_mode')=='light' for r in s['per_gpu']);break
        assert bridge.poll() is None
        time.sleep(1)
    else:raise TimeoutError('UPDATED_GUARD_NOT_READY; temporary heater preserved')
    stop_owned(bridge.pid,str(OLD))
    (ROOT/'MEMORY_HANDOVER').unlink()
    deadline=time.monotonic()+90
    while time.monotonic()<deadline:
        s=read(ROOT/'status.json')
        if (s['mode']=='idle_full' and s['ready'] and s['all_above_85']
            and all(abs(r['memory_mib']-IDLE_TARGET_MIB)<150 and r.get('idle_pad_mib',0)>39000
                    and not r['pad_error'] for r in s['per_gpu'])):break
        time.sleep(1)
    else:raise TimeoutError('LARGE_IDLE_MEMORY_NOT_READY; full compute remains active')
    dump(SHARED/'idle_memory_upgrade.json',dict(passed=True,at=time.time(),host=HOST,
        new_launcher_pid=launcher.pid,temporary_heater_pid=bridge.pid,temporary_heater_stopped=True,
        original_script_modified=False,per_gpu=s['per_gpu'],training_started=False))
    print('LARGE_IDLE_MEMORY_UPGRADE_PASSED',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump(SHARED/'idle_memory_upgrade_error.json',dict(at=time.time(),error=type(e).__name__,detail=str(e)[:300]))
        raise
