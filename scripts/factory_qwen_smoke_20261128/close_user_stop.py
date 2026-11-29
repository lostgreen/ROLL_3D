"""Finish only the already-active tool, then close the paused controller. No model/API/render."""
from pathlib import Path
import hashlib,json,os,signal,time
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
RUN=ROOT/'runs/03_complex_chinese_restaurant'
PID=3697267
def read(p):return json.loads(p.read_text())
def proc(pid):
    p=Path('/proc')/str(pid)
    if not p.exists():return None
    s=(p/'stat').read_text().rsplit(') ',1)[1].split()
    return dict(pid=pid,state=s[0],name=(p/'comm').read_text().strip(),exit_status=int(s[49]) if len(s)>49 else None)
def descendants(pid):
    result=[];queue=[pid]
    while queue:
        parent=queue.pop();p=Path('/proc')/str(parent)/'task'/str(parent)/'children'
        for child in p.read_text().split() if p.exists() else []:
            row=proc(int(child))
            if row:result.append(row);queue.append(int(child))
    return result
assert (ROOT/'API_DISABLED').exists()
assert b'third.py' in (Path('/proc')/str(PID)/'cmdline').read_bytes()
assert proc(PID)['state']=='T'
initial=descendants(PID)
print(json.dumps(dict(controller_paused=True,current_children=initial,no_new_API=True)),flush=True)
while True:
    children=descendants(PID)
    if all(x['state']=='Z' for x in children):break
    time.sleep(5)
assert not (RUN/'decision_035').exists(),'Unexpected later decision: stop and audit before cleanup'
os.kill(PID,signal.SIGKILL) # Only the paused owner; the already-running tool has naturally exited.
old=read(RUN/'status.json');requested=read(RUN/'stop_requested.json');now=time.time()
available={n:dict(bytes=(RUN/'output'/n).stat().st_size,sha256=hashlib.sha256((RUN/'output'/n).read_bytes()).hexdigest()) for n in ['scene.blend','scene.glb','final.png'] if (RUN/'output'/n).is_file()}
receipt=dict(state='stopped',reason='user_budget_stop',model_final=False,last_decision=old['turn'],phase_at_stop_request=requested['phase'],stop_requested_at=requested['requested_at'],closed_at=now,wall_seconds=now-old['started_at'],wall_seconds_until_stop_request=requested['requested_at']-old['started_at'],controller_pid=PID,controller_cleaned=True,current_tool_naturally_exited=True,tool_exit_processes=children,API_inflight_at_pause=False,next_API_disabled=True,no_decision_035=True,API_disabled_file=str(ROOT/'API_DISABLED'),historical_max_turns=100,future_hard_max_turns=25,historical_exploration_exceeded_25=True,no_offline_render_or_new_model_API=True,available_files=available,tool_feedback_note='The controller was paused during the active tool. Its raw tool stdout/stderr are preserved; no normal tools.json/model_final was synthesized.')
(RUN/'manual_budget_stop_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
old.update(state='stopped',reason='user_budget_stop',phase='terminal',updated_at=now,wall_seconds=now-old['started_at'],manual_budget_stop_receipt='manual_budget_stop_receipt.json',model_final=False,stop_requested_at=requested['requested_at'])
tmp=RUN/'status.json.tmp';tmp.write_text(json.dumps(old,ensure_ascii=False,indent=2)+'\n');tmp.replace(RUN/'status.json')
print(json.dumps(receipt),flush=True)
