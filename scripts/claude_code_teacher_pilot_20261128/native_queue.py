"""Persistent, unique-owner native Claude Code Teacher5 queue. No Qwen, cap25 upstream/task."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,sys,time
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
sys.path.insert(0,str(ROOT/'code'))
from gateway import start
IDS=['scene_001','scene_081','scene_171','scene_021','scene_131']
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def execute(run,mode):
    argv=['/usr/bin/unshare','--user','--map-root-user','--mount','--pid','--net','--fork','/usr/bin/python3',str(ROOT/'code/sandbox.py'),run.name,mode]
    with (run/(mode+'.stdout.log')).open('ab') as out,(run/(mode+'.stderr.log')).open('ab') as err:
        p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True,env={'PATH':'/usr/bin:/bin','HOME':'/tmp','LANG':'C.UTF-8'},start_new_session=True,preexec_fn=lambda:os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4])))
        dump(run/'worker.json',dict(pid=p.pid,mode=mode,started_at=time.time(),scene=run.name,owned_process_group=p.pid))
        try:code=p.wait(timeout=11000 if mode=='run' else 240)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait();code=124
    return code
def main():
    with (ROOT/'queue.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);complete=[]
        for i,sid in enumerate(IDS):
            run=ROOT/'runs'/sid;statepath=run/'status.json'
            old=json.loads(statepath.read_text()) if statepath.exists() else {}
            if old.get('state') in ['complete','stopped']:complete.append(sid);continue
            if (ROOT/'STOP').exists():break
            counter=run/'gateway/counter.json'
            if counter.exists() and json.loads(counter.read_text())['attempts']>0:
                dump(ROOT/'queue_status.json',dict(state='blocked_interrupted_paid_run',active=sid,completed=complete,queued=IDS[i+1:],no_auto_resample=True));return
            dump(ROOT/'queue_status.json',dict(state='preparing',active=sid,completed=complete,queued=IDS[i+1:],controller_pid=os.getpid()))
            state=dict(scene=sid,state='preparing',max_cli_turns=25,max_generation_HTTP=25,model='deepseek-v4-1-flash-261017',started_at=time.time());dump(statepath,state)
            if not (run/'output/initial_message.json').exists():
                rc=execute(run,'prepare')
                if rc:
                    dump(statepath,{**state,'state':'blocked','stage':'prepare','exit_code':rc});dump(ROOT/'queue_status.json',dict(state='blocked',active=sid,stage='prepare',exit_code=rc,queued=IDS[i+1:]));return
            state['state']='running';state['phase']='native_cli';dump(statepath,state);dump(ROOT/'queue_status.json',dict(state='running',active=sid,completed=complete,queued=IDS[i+1:],controller_pid=os.getpid()))
            server=start(ROOT,run)
            try:rc=execute(run,'run')
            finally:server.shutdown();server.server_close()
            results=[json.loads(p.read_text()) for p in sorted((run/'gateway').glob('request_*/result.json'))];verified=any(x.get('http_status',500)<400 and x.get('response_model_matches_binding') for x in results);attempts=json.loads(counter.read_text())['attempts'] if counter.exists() else 0
            if not verified:
                dump(statepath,{**state,'state':'blocked','stage':'route_or_cli','exit_code':rc,'upstream_attempts':attempts,'model_verified':False});dump(ROOT/'queue_status.json',dict(state='blocked',active=sid,stage='route_or_cli',exit_code=rc,upstream_attempts=attempts,queued=IDS[i+1:]));return
            events=[]
            with (run/'output/claude-code.jsonl').open() as f:
                for line in f:
                    try:
                        d=json.loads(line)
                        if d.get('type')=='result':events.append({k:d.get(k) for k in ['type','subtype','is_error','num_turns','stop_reason']})
                    except ValueError:pass
            state.update(state='complete' if rc==0 else 'stopped',exit_code=rc,upstream_attempts=attempts,model_verified=True,terminal_events=events,finished_at=time.time());dump(statepath,state);complete.append(sid)
        dump(ROOT/'queue_status.json',dict(state='complete' if len(complete)==5 else 'stopped',completed=complete,queued=[x for x in IDS if x not in complete],controller_pid=os.getpid()))
if __name__=='__main__':main()
