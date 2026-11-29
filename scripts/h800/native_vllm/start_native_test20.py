"""Gated new backend cohort, with exact ownership checks and automatic release."""
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time

ROOT = Path('/tmp/agentic3d_vllm_gate_20261123')
ORIGINAL = Path('/tmp/agentic3d_eval30_20261123')
OUTPUT = ROOT/'test20_native0171graph'
CPU = '/m2v_intern/xuboshen/zgw/ROLL/artifacts/raw_cot_sft_preflight_20261121/context_v2_environment/run_sft_python.sh'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    temp.replace(path)


def table():
    result={}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            tail=path.read_text().rsplit(')',1)[1].split()
            result[int(path.parent.name)]=(int(tail[1]),tail[0],(path.parent/'cmdline').read_bytes().split(b'\0')[:-1])
        except (OSError,ValueError):
            pass
    return result


def arg(argv,key):
    key=key.encode()
    return argv[argv.index(key)+1].decode() if key in argv and argv.index(key)+1<len(argv) else None


def stop_old_hf():
    dump(OUTPUT/'hf_snapshot_before_migration.json',dict(
        at=time.time(),control=read(ORIGINAL/'sft_dual_control.json'),
        cases={r['id']:read(ORIGINAL/'runs/sft_step309'/r['id']/'status.json') for r in read(OUTPUT/'config.json')['rows']},
        servers={name:read(ORIGINAL/'servers'/name/'status.json') for name in ('sft_gpu0','sft')}))
    before=table()
    owned=[]
    for pid,(_,state,argv) in before.items():
        if state in {'Z','X'} or pid==os.getpid():
            continue
        script_names=[x.decode(errors='replace') for x in argv]
        if str(ORIGINAL/'source/hf_server.py') in script_names and arg(argv,'--config')==str(ORIGINAL/'config.json'):
            owned.append(pid)
        elif any(str(ORIGINAL/'source'/name) in script_names for name in ('run_batch.py','finalize_sft_test20.py')) and arg(argv,'--root')==str(ORIGINAL):
            owned.append(pid)
    descendants=set(owned)
    while True:
        added={pid for pid,(ppid,_,_) in before.items() if ppid in descendants}-descendants
        if not added:
            break
        descendants.update(added)
    assert not any(b'occupancy' in b' '.join(before[p][2]) or b'sft_healthcheck' in b' '.join(before[p][2]) for p in descendants)
    for pid in owned:
        if str(ORIGINAL/'source/finalize_sft_test20.py').encode() in before[pid][2]:
            os.kill(pid,signal.SIGSTOP)
    dump(OUTPUT/'hf_stop_receipt.json',dict(stage='stopping',owned_roots=owned,descendants=len(descendants),at=time.time(),occupancy_untouched=True))
    for pid in sorted(descendants,reverse=True):
        try:
            os.kill(pid,signal.SIGTERM)
            os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:
            pass
    time.sleep(5)
    now=table()
    for pid in descendants:
        if pid in now and now[pid][1] not in {'Z','X'} and now[pid][2]==before[pid][2]:
            os.kill(pid,signal.SIGKILL)
    changed=[]
    for row in read(OUTPUT/'config.json')['rows']:
        path=ORIGINAL/'runs/sft_step309'/row['id']/'status.json'
        status=read(path)
        if status.get('state') not in {'complete','failed','cancelled','context_budget_exceeded'}:
            status.update(id=row['id'],state='cancelled',termination_reason='native_vllm_backend_migration',
                          cancelled_at=time.time(),replacement_run=str(OUTPUT),old_artifacts_preserved=True)
            dump(path,status)
            changed.append(row['id'])
    control=read(ORIGINAL/'sft_dual_control.json')
    control.update(stage='superseded',replacement_run=str(OUTPUT),superseded_at=time.time())
    dump(ORIGINAL/'sft_dual_control.json',control)
    dump(OUTPUT/'hf_stop_receipt.json',dict(stage='stopped',owned_roots=owned,descendants=len(descendants),
         cancelled_partial_or_pending=changed,existing_terminal_results_preserved=True,occupancy_untouched=True,at=time.time()))


def stop_group(process):
    if process.poll() is None:
        assert os.getpgid(process.pid)==process.pid
        os.killpg(process.pid,signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            process.wait(timeout=10)


def main():
    decision=read(ROOT/'migration_decision.json')
    assert decision.get('accepted') is True and decision.get('backend')=='vllm_native0171_cuda_graph'
    for name,digest in decision['reviewed_artifacts'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,'REVIEWED_ARTIFACT_CHANGED'
    acceptance=read(ROOT/'closed_loop_acceptance.json')
    assert acceptance.get('accepted') is True and len(acceptance.get('cases',[]))==2
    for case in acceptance['cases']:
        state=read(ROOT/case['status'])
        receipt=read(ROOT/case['render_receipt'])
        assert state.get('state')=='complete' and state.get('termination_reason') in {'finish','max_steps'}
        assert receipt.get('geometry_unchanged') is True and receipt.get('source_unchanged') is True
    gate=ROOT/'closed_loop_native0171graph'
    OUTPUT.mkdir(exist_ok=False)
    config=read(ORIGINAL/'config.json')
    config['rows']=[r for r in config['rows'] if r['subset']=='test20']
    assert len(config['rows'])==20 and len({r['id'] for r in config['rows']})==20
    assert all((ORIGINAL/'public'/r['id']/'task.json').is_file() for r in config['rows'])
    assert (config['max_steps'],config['max_new_tokens'],config['max_input_tokens'])==(25,32768,98304)
    config.update(backend='vllm_native0171_cuda_graph',request_root=str(OUTPUT/'runs'),concurrency_per_variant=2,
                  parent_run=str(ORIGINAL),diagnostic_only=False,inference_patches=[],
                  source_startup_gate=str(gate),old_hf_results_mixed=False,
                  shared_root=str(Path(config['shared_root']).parent/OUTPUT.name),
                  serving_model=str(ROOT/'merged_step309'))
    source=(ORIGINAL/'source/run_batch.py').read_text()
    assert hashlib.sha256(source.encode()).hexdigest()==decision['runner_source_sha256']
    before="tmp=p.with_suffix(p.suffix+'.tmp')"
    after="tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')"
    assert source.count(before)==1
    source=source.replace(before,after)
    compile(source,'run_batch_native.py','exec')
    (ROOT/'run_batch_native.py').write_text(source)
    (OUTPUT/'source').mkdir()
    for original,name in [(ROOT/'native_server_images5.py','native_server.py'),
                          (ROOT/'run_batch_native.py','run_batch.py'),
                          (ROOT/'start_native_test20.py','start_native_test20.py')]:
        shutil.copy2(original,OUTPUT/'source'/name)
    dump(OUTPUT/'code_manifest.json',{'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
         for p in (OUTPUT/'source').glob('*.py')},'runner_changes':['PID-specific atomic temporary filenames only'],
         'vllm_model_patches':[]})
    dump(OUTPUT/'config.json',config)
    dump(OUTPUT/'migration_decision.json',decision)
    for name in ('public','cpu_vendor','ground_truth'):
        if (ORIGINAL/name).exists():
            (OUTPUT/name).symlink_to(ORIGINAL/name,target_is_directory=True)
    batch=OUTPUT/'runs/sft_step309'
    batch.mkdir(parents=True)
    # The unmodified runner checks an actual prior native startup trajectory.
    # This link points to that evidence, and is outside the test20 selection.
    (batch/'eval_021').symlink_to(gate/'runs/sft_step309/eval_021',target_is_directory=True)
    stop_old_hf()
    shards=[]
    handles=[]
    status=dict(stage='starting',pid=os.getpid(),backend=config['backend'],test20_unique=20,
                started_at=time.time(),occupancy_guard_untouched=True)
    dump(OUTPUT/'driver_status.json',status)
    def terminate(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate)
    try:
        for gpu in (0,1):
            ids=[r['id'] for r in config['rows']][gpu::2]
            port=24690+gpu
            folder=OUTPUT/'servers'/('gpu'+str(gpu));folder.mkdir(parents=True)
            log=(folder/'server.log').open('w');handles.append(log)
            server=subprocess.Popen([str(ROOT/'run_native_python.sh'),str(ROOT/'native_server_images5.py'),
                '--gpu',str(gpu),'--port',str(port),'--variant','sft','--output-root',str(folder),
                '--config',str(OUTPUT/'config.json')],env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),MAX_JOBS='16'),
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            shard=dict(gpu=gpu,port=port,ids=ids,server_pid=server.pid,released=False)
            shards.append((shard,server,None))
            log=(OUTPUT/('client_gpu'+str(gpu)+'.log')).open('w');handles.append(log)
            client=subprocess.Popen([CPU,str(ROOT/'run_batch_native.py'),'--root',str(OUTPUT),'--variant','sft_step309',
                '--port',str(port),'--ids',','.join(ids),'--workers','2'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            shard['client_pid']=client.pid
            shards[-1]=(shard,server,client)
        status.update(stage='running',shards=[x[0] for x in shards])
        dump(OUTPUT/'driver_status.json',status)
        while any(client.poll() is None for _,_,client in shards):
            for shard,server,client in shards:
                if client.poll() is not None and not shard['released']:
                    stop_group(server);shard.update(released=True,client_returncode=client.returncode)
                elif client.poll() is None:
                    health=read(OUTPUT/'servers'/('gpu'+str(shard['gpu']))/'status.json')
                    if server.poll() is not None or health.get('stage')=='load_failed':
                        raise RuntimeError('NATIVE_SERVER_FAILED_GPU_'+str(shard['gpu']))
            dump(OUTPUT/'driver_status.json',status)
            time.sleep(15)
        states=[read(batch/r['id']/'status.json').get('state','missing') for r in config['rows']]
        status.update(stage='complete' if all(s in {'complete','failed','context_budget_exceeded'} for s in states) else 'failed',
                      terminal_counts={s:states.count(s) for s in set(states)})
    except BaseException as exc:
        status.update(stage='failed',error_type=type(exc).__name__,message=str(exc)[:240])
        raise
    finally:
        for shard,server,client in shards:
            if client:
                stop_group(client)
            stop_group(server);shard['released']=True
        for log in handles:
            log.close()
        status.update(finished_at=time.time(),all_servers_released=True)
        dump(OUTPUT/'driver_status.json',status)


if __name__=='__main__':
    main()
