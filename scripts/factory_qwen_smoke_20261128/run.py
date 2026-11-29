"""Published Blender task smoke: Qwen SSE + exec/view_image in isolated workspace."""
from pathlib import Path
import base64,copy,hashlib,json,mimetypes,os,shutil,sys,time
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128');REPO=Path('/m2v_intern/xuboshen/zgw/ROLL');SOURCE=Path('/data/zgw/3dcodefactory_audit_20261128/qwen_tasks')
HARD_MAX_TURNS=25
def enforced_turn_limit(value=HARD_MAX_TURNS):
    return max(1,min(int(value),HARD_MAX_TURNS))
class UserBudgetStop(Exception):pass
def stop_requested(run):return (ROOT/'API_DISABLED').exists() or (run/'STOP_REQUESTED').exists()
sys.path.insert(0,str(REPO));sys.dont_write_bytecode=True
from v2s_integration.agent.api_transport import invoke
from v2s_integration.agent.api_context import check_budget
from isolated_exec import execute
from PIL import Image
def read(p):return json.loads(p.read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def image_part(p):
    with Image.open(p) as im:im.verify()
    assert p.stat().st_size<20_000_000
    return {'type':'image_url','image_url':{'url':'data:'+mimetypes.guess_type(p.name)[0]+';base64,'+base64.b64encode(p.read_bytes()).decode(),'detail':'high'}}
TOOLS=[{'type':'function','function':{'name':'exec','description':'Execute shell command inside isolated /workspace/output, with read-only /workspace/task. No network or host files. Use files to build/edit Blender Python scripts; actual Blender executable is blender (4.5.12), use --background --threads 4.','parameters':{'type':'object','properties':{'command':{'type':'string'}},'required':['command'],'additionalProperties':False}}},{'type':'function','function':{'name':'view_image','description':'Inspect a PNG or JPEG in /workspace/output or /workspace/task. Images are returned to your visual input.','parameters':{'type':'object','properties':{'path':{'type':'string'}},'required':['path'],'additionalProperties':False}}}]
CONFIG=dict(model='qwen3.8-max@alibaba_bailian',transport='SSE',max_turns=HARD_MAX_TURNS,max_tokens=32768,thinking_budget=16384,max_wall_seconds=7200,tool_timeout_seconds=300,tool_output_chars=40000,max_text_bytes=1_500_000,max_wire_bytes=48_000_000,max_images=64,history='append_only_native_reasoning_no_compression',content_retries=0,max_transport_attempts=3,blender_version='4.5.12',cpu_cores_per_tool=4,scaffold='public_openai_tools_style_namespace_adapter',paper_full_reproduction=False)
SYSTEM=(ROOT/'code/P08-A.txt').read_text()+'''

Actual runtime (overrides historical environment/version descriptions in the task): Blender 4.5.12 is installed as `blender`; use CPU Cycles rendering and at most four threads. The runtime is isolated, offline, with no host source/assets/credentials. /workspace/task and /task are the same read-only public input directory. /workspace/output and /output are the same persistent writable deliverable directory. All original task requirements, including functional states, named cameras, GLB exports and verification, remain required. You can write and edit local scripts through exec, run Blender, then call view_image to inspect renders. The scene is not a persistent live MCP session: save/load .blend files across shell calls. Use exactly the two native tools supplied; multiple native calls are supported and executed in order. When finished return a JSON object with complete, final_blend, final_preview, scripts and any unmet_requirements. Do not claim completion without rendering and reopening the saved deliverable. No existing Teacher code, reasoning, or finished images are supplied.
'''
def local_path(text,task,output):
    for prefix,root in [('/workspace/output/',output),('/output/',output),('/workspace/task/',task),('/task/',task)]:
        if text.startswith(prefix):
            path=(root/text[len(prefix):]).resolve()
            if not path.is_relative_to(root.resolve()):raise ValueError('Image escapes allowed directory')
            return path
    raise ValueError('Image path must be under public task or output directory')
def run_one(source):
    if (ROOT/'API_DISABLED').exists():raise RuntimeError('Model API disabled by user; no request sent')
    meta=read(source/'task.json');sid=meta['task_id'];run=ROOT/'runs'/sid;run.mkdir(parents=True,exist_ok=False)
    task=run/'task';output=run/'output';task.mkdir();output.mkdir()
    text=(source/'task.txt').read_text();(task/'task.txt').write_text(text)
    refs=[]
    for item in meta['reference_images']:
        src=source/item['input_file'];assert sha(src)==item['input_sha256'];dest=task/src.name;shutil.copyfile(src,dest);refs.append(dest)
    public={'backend':'blender','task_prompt':text,'references':['/workspace/task/'+p.name for p in refs]};dump(task/'input.json',public)
    dump(run/'binding.json',dict(config=CONFIG,system_sha256=hashlib.sha256(SYSTEM.encode()).hexdigest(),task_text_sha256=hashlib.sha256(text.encode()).hexdigest(),references=[dict(file=p.name,sha256=sha(p)) for p in refs],original_task_meta_path=str(source/'task.json'),original_task_meta_sha256=sha(source/'task.json'),teacher_outputs_supplied=False))
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':[{'type':'text','text':json.dumps(public,ensure_ascii=False)},*[image_part(p) for p in refs]]}]
    cfg=read(REPO/'artifacts/indoor_qwen_200rollout_20261121/config.json');key=Path(cfg['key_file']).read_text().strip();started=time.time();records=[];failures=[]
    status=dict(id=sid,state='running',turn=0,started_at=started,records=records,transport_failures=failures)
    try:
        for turn in range(1,enforced_turn_limit(CONFIG.get('max_turns',HARD_MAX_TURNS))+1):
            if stop_requested(run):raise UserBudgetStop
            if time.time()-started>7200:status.update(state='stopped',reason='wall_budget');break
            decision=run/f'decision_{turn:03d}';decision.mkdir();status.update(turn=turn,phase='api',updated_at=time.time());dump(run/'status.json',status)
            payload=dict(model=CONFIG['model'],messages=copy.deepcopy(messages),tools=TOOLS,stream=True,stream_options={'include_usage':True},max_tokens=32768,enable_thinking=True,thinking_budget=16384,preserve_thinking=True,temperature=1.0,top_p=.95,prompt_cache_key='factory-qwen-'+sid)
            budget=check_budget(payload,max_text_bytes=1_500_000,max_wire_bytes=48_000_000,max_images=64)
            for attempt in range(1,4):
                if stop_requested(run):raise UserBudgetStop
                folder=decision/f'attempt_{attempt:02d}'
                try:msg,record=invoke(cfg['base_url'],key,payload,folder,timeout=max(1,min(900,7200-(time.time()-started))));break
                except Exception as e:
                    failure=read(folder/'failure.json') if (folder/'failure.json').exists() else dict(type=type(e).__name__,message=str(e)[:200]);failure.update(turn=turn,attempt=attempt);failures.append(failure);dump(run/'status.json',status)
                    import re
                    if attempt==3 or not re.search(r'time.?out|timed out|connection|reset|broken pipe|remote end|HTTP Error (429|500|502|503|504)|stream incomplete',str(e),re.I):raise
                    time.sleep(min(attempt*10,30))
            record.update(turn=turn,budget=budget);records.append(record);dump(decision/'record.json',record)
            if stop_requested(run):raise UserBudgetStop
            if record['finish_reason']=='length':status.update(state='stopped',reason='truncated_reply_not_executed');break
            messages.append(msg);calls=msg.get('tool_calls') or []
            if not calls:
                status.update(state='complete',reason='model_final',final_response=msg.get('content'));break
            status.update(phase='tools');dump(run/'status.json',status);pending_images=[];tool_records=[]
            for index,call in enumerate(calls):
                if stop_requested(run):dump(decision/'tools.json',tool_records);raise UserBudgetStop
                name=call['function']['name'];args=json.loads(call['function']['arguments']);t=time.time()
                try:
                    if name=='exec' and set(args)=={'command'}:
                        observation=execute(task,output,args['command'],decision/f'tool_{index:02d}',max(1,min(300,7200-(time.time()-started))))
                    elif name=='view_image' and set(args)=={'path'}:
                        path=local_path(args['path'],task,output);part=image_part(path);pending_images.append(part);observation=dict(image_path=args['path'],sha256=sha(path),bytes=path.stat().st_size)
                    else:raise ValueError('Invalid native tool schema')
                except Exception as e:observation=dict(tool_error=type(e).__name__,message=str(e)[:500])
                tool_records.append(dict(name=name,arguments=args,seconds=time.time()-t,observation=observation));messages.append({'role':'tool','tool_call_id':call['id'],'content':json.dumps(observation,ensure_ascii=False)})
            if pending_images:messages.append({'role':'user','content':pending_images})
            dump(decision/'tools.json',tool_records);status.update(updated_at=time.time());dump(run/'status.json',status)
        else:status.update(state='stopped',reason='turn_budget')
    except UserBudgetStop:status.update(state='stopped',reason='user_budget_stop')
    except Exception as e:status.update(state='failed',reason=type(e).__name__,error=str(e).replace(key,'[redacted]')[:400])
    status.update(phase='terminal',updated_at=time.time(),wall_seconds=time.time()-started,files=[dict(path=str(p.relative_to(output)),bytes=p.stat().st_size,sha256=sha(p)) for p in output.rglob('*') if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(output.resolve())]);dump(run/'status.json',status)
    return {k:status.get(k) for k in ['id','state','turn','reason','wall_seconds','error']}
if __name__=='__main__':
    assert all(read(ROOT/'isolation_receipt.json').values())
    (ROOT/'system_prompt.txt').write_text(SYSTEM)
    dump(ROOT/'prompt_adaptation.json',dict(original_task_text='Copied verbatim, no requirements removed',public_scaffold_prompt='P08-A.txt',runtime_override=SYSTEM[len((ROOT/'code/P08-A.txt').read_text()):],actual_blender='4.5.12',historical_task_environment='4.2.10 statement overridden by higher-priority actual-runtime system message',same_path_aliases=True,teacher_outputs_supplied=False))
    dump(ROOT/'config.json',CONFIG);rows=[]
    for source in sorted(SOURCE.iterdir()):
        if source.is_dir() and (source/'task.json').exists():
            rows.append(run_one(source));dump(ROOT/'batch_status.json',dict(rows=rows,updated_at=time.time(),complete=len(rows)==3))
