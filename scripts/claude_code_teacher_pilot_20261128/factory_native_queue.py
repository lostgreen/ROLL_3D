"""Durable Factory-native-only queue. Dependencies must be proven, failures never resample."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,sys,time
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');sys.path.insert(0,str(ROOT/'code'))
from native_gateway import start
from collect_native_evidence import collect
def read(p):return json.loads(p.read_text())
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def readiness():
    missing=[]
    if not (ROOT/'factory_protocol.json').exists():return ['factory_protocol.json']
    p=ROOT/'factory_components_receipt.json'
    if not p.exists():missing.append('validated CLI/MCP/display/Blender/isolation component receipt')
    else:
        receipt=read(p)
        if not receipt.get('ready'):missing.extend(receipt.get('missing',['components not validated']))
        for flag in ['exact_cli_zero_provider_fixture','official_mcp_tools_roundtrip','blender_4_2_10','credential_and_GT_isolation_verified','native_messages_only']:
            if receipt.get(flag) is not True:missing.append(flag)
    if not (ROOT/'code/factory_sandbox.py').exists():missing.append('Factory sandbox launcher')
    if not (ROOT/'exact_cli_receipt.json').exists() or read(ROOT/'exact_cli_receipt.json').get('version')!='2.1.251 (Claude Code)':missing.append('exact CLI2.1.251')
    if (ROOT/'FACTORY_STOP').exists():missing.append('explicit FACTORY_STOP')
    return missing
def main():
    with (ROOT/'factory_queue.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);completed=[]
        while True:
            missing=readiness();protocol=read(ROOT/'factory_protocol.json') if (ROOT/'factory_protocol.json').exists() else {};ids=[x['id'] for x in protocol.get('rows',[])]
            if not missing:break
            dump(ROOT/'factory_queue_status.json',dict(state='waiting_dependencies',missing=missing,queued=ids,completed=[],active=None,controller_pid=os.getpid(),generation_HTTP_attempts=sum(read(p).get('attempts',0) for p in (ROOT/'factory_runs').glob('*/gateway/counter.json')),no_model_requests_until_ready=True,updated_at=time.time()));time.sleep(15)
        assert protocol['max_cli_turns']==25 and protocol['max_generation_HTTP_attempts']==25 and protocol['chat_fallback_allowed'] is False
        for i,sid in enumerate(ids):
            run=ROOT/'factory_runs'/sid;status=run/'status.json';counter=run/'gateway/counter.json'
            if status.exists():
                old=read(status)
                if old.get('state') in ['complete','budget_limit']:completed.append(sid);continue
                if old.get('state')=='stopped':
                    dump(ROOT/'factory_queue_status.json',dict(state='blocked_stopped_trajectory',active=sid,completed=completed,queued=ids[i+1:],no_auto_resample=True));return
                if counter.exists() and read(counter)['attempts']:
                    dump(ROOT/'factory_queue_status.json',dict(state='blocked_interrupted_paid_run',active=sid,completed=completed,queued=ids[i+1:],no_auto_resample=True));return
            if (ROOT/'FACTORY_STOP').exists():break
            state=dict(scene=sid,state='running',phase='native_factory_cli',started_at=time.time(),model=protocol['model'],max_cli_turns=25,max_generation_HTTP_attempts=25);dump(status,state);dump(ROOT/'factory_queue_status.json',dict(state='running',active=sid,completed=completed,queued=ids[i+1:],controller_pid=os.getpid()))
            server=start(ROOT,run)
            try:
                with (run/'stdout.log').open('ab') as out,(run/'stderr.log').open('ab') as err:
                    p=subprocess.Popen(['unshare','--user','--map-root-user','--mount','--pid','--net','--fork','/usr/bin/python3',str(ROOT/'code/factory_sandbox.py'),sid],stdin=subprocess.DEVNULL,stdout=out,stderr=err,env={'PATH':'/usr/bin:/bin','HOME':'/tmp','LANG':'C.UTF-8'},close_fds=True,start_new_session=True,preexec_fn=lambda:os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4])))
                    dump(run/'worker.json',dict(pid=p.pid,started_at=time.time(),owned_process_group=p.pid))
                    deadline=time.time()+7350
                    while p.poll() is None and time.time()<deadline:
                        dump(run/'native_observation_receipt.json',collect(run))
                        try:p.wait(timeout=10)
                        except subprocess.TimeoutExpired:pass
                    if p.poll() is None:os.killpg(p.pid,signal.SIGKILL);p.wait();rc=124
                    else:rc=p.returncode
            finally:server.shutdown();server.server_close()
            attempts=read(counter)['attempts'] if counter.exists() else 0;results=[read(p) for p in sorted((run/'gateway').glob('request_*/result.json'))];verified=any(x.get('http_status',500)<400 and x.get('response_model_matches_binding') for x in results)
            state.update(state='complete' if rc==0 and verified else 'stopped',exit_code=rc,upstream_generation_HTTP=attempts,DS_model_verified=verified,finished_at=time.time());dump(status,state)
            dump(run/'native_observation_receipt.json',collect(run));evidence=run/'native_observation_receipt.json'
            observations=read(evidence) if evidence.exists() else {}
            roundtrip=observations.get('both_reference_images_received') is True and observations.get('official_blender_tool_roundtrip') is True
            budget_done=attempts>=25 or (observations.get('terminal') or {}).get('subtype')=='error_max_turns'
            if budget_done:state['state']='budget_limit'
            state['native_image_and_tool_roundtrip_verified']=roundtrip;dump(status,state)
            if not verified or not roundtrip or (rc!=0 and not budget_done) or (run/'STOP').exists():
                dump(ROOT/'factory_queue_status.json',dict(state='blocked_first_native_route_or_model',active=sid,completed=completed,queued=ids[i+1:],attempts=attempts,no_auto_resample=True));return
            completed.append(sid)
        dump(ROOT/'factory_queue_status.json',dict(state='complete' if len(completed)==5 else 'stopped',completed=completed,queued=[s for s in ids if s not in completed]))
if __name__=='__main__':main()
