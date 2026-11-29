"""Continue after first-pair transport gate, preserving all successful DS actions."""
from pathlib import Path
import concurrent.futures,hashlib,json,os,shutil,sys,time
ROOT=Path('/data/zgw/teacher_comparison_20261128');sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,'/m2v_intern/xuboshen/zgw/ROLL')
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4')
def read(p):return json.loads(p.read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def dead(pid):
    p=Path(f'/proc/{pid}/stat')
    return not p.exists() or p.read_text().split()[2]=='Z'
pid=int((ROOT/'nonstream_pairs.pid').read_text())
while not dead(pid):time.sleep(10)
watch_pid=int((ROOT/'nonstream_export_watch.pid').read_text())
if not dead(watch_pid):
    import signal
    assert os.getpgid(watch_pid)==watch_pid
    os.killpg(watch_pid,signal.SIGTERM)
qroot=ROOT/'qwen';run=qroot/'runs/scene_001';old=read(run/'status.json');recovery=None
if old.get('status')=='failed' and old.get('steps')==0:
    failures=old.get('failed_transport_attempts',[])
    actual=[x for x in failures if x.get('type')!='LocalTransportTransitionGate']
    assert len(actual)==2,'Expected exactly two failed real HTTP attempts'
    assert all(not p.exists() for p in run.glob('decision_*/record.json')),'No paid successful decision may be resampled'
    archived=ROOT/'transport_failures/qwen_scene001_nonstream';archived.parent.mkdir(exist_ok=True);shutil.move(str(run),str(archived))
    preview=ROOT/'comparison/scene_001/qwen'
    if preview.exists():shutil.move(str(preview),str(archived/'failed_transport_preview'))
    recovery=dict(reason='Nonstream long-connection resets; switch to validated Qwen SSE without changing model input/tools/budget.',successful_actions_replayed=0,previous_real_http_attempts=2,first_decision_real_attempts_remaining=1,local_gate_real_calls=0,unknown_usage_attempts=2,previous_api_seconds=sum(x.get('seconds',0) for x in actual),first_attempt_started_at=old.get('started_at'),last_failed_attempt_finished_at=old.get('updated_at'),prior_status=str(archived/'status.json'),prior_status_sha256=hashlib.sha256((archived/'status.json').read_bytes()).hexdigest(),at=time.time())
    dump(ROOT/'qwen_scene001_transport_recovery.json',recovery)
    # base.episode creates its output folder, so add marker after its creation
    # through a narrow setup wrapper below, before the first HTTP call.
elif old.get('status') not in ['complete','stopped']:
    raise SystemExit('Unexpected first Qwen state; do not resample a model failure')

runner=ROOT/'code/base_runner.py';source=runner.read_text()
assert 'from nonstream_transport import invoke' in source
source=source.replace('from nonstream_transport import invoke','from provider_transport import invoke')
runner.write_text(source)
import base_runner as base
setup_original=base.setup
def setup(cfg,sid,output):
    if cfg['model'].startswith('qwen') and sid=='scene_001' and recovery:
        base.dump(output/'transport_recovery.json',recovery)
    return setup_original(cfg,sid,output)
base.setup=setup
protocol=read(ROOT/'protocol.json');protocol.update(transport='provider_preserves_reasoning_v1',transport_by_model={'qwen':'SSE','ds':'nonstream'},transport_reason='DS SSE omits native reasoning; Qwen long nonstream connection reset around 311s. Native inputs, history, tools and budgets unchanged.',ttft_cross_provider_comparison=False,runner_sha256=hashlib.sha256(runner.read_bytes()).hexdigest(),provider_transport_sha256=hashlib.sha256((ROOT/'code/provider_transport.py').read_bytes()).hexdigest())
dump(ROOT/'provider_transport_addendum.json',protocol)
cfgs={x:read(ROOT/x/'config.json') for x in ['ds','qwen']};manifest=read(ROOT/'frozen_tasks.json');states=[]
def run_model(label,sid):
    p=ROOT/label/'runs'/sid/'status.json'
    if p.exists():
        s=read(p)
        if s.get('phase')=='terminal' and (s.get('steps',0)>0 or s.get('status')=='failed'):
            return dict(model=label,id=sid,status=s.get('status'),steps=s.get('steps'),termination_reason=s.get('termination_reason'),preserved=True)
        assert s.get('steps')==0 and s.get('termination_reason')=='wall_time_or_STOP','Do not overwrite a started trajectory'
        olddest=ROOT/'zero_api_starts'/label/sid;olddest.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(p.parent),str(olddest))
    s=base.episode(cfgs[label],sid)
    return dict(model=label,id=sid,status=s.get('status'),steps=s.get('steps'),termination_reason=s.get('termination_reason'),error=s.get('error'))
for i,row in enumerate(manifest['rows']):
    sid=row['id'];dump(ROOT/'batch_status.json',dict(state='running',pair=sid,completed=states,transport='provider_preserves_reasoning_v1',updated_at=time.time()))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_model,x,sid) for x in ['ds','qwen']]):
            states.append(f.result());dump(ROOT/'batch_status.json',dict(state='running',pair=sid,completed=states,updated_at=time.time()))
    if i==2:dump(ROOT/'first_three_receipt.json',dict(completed=states,at=time.time()))
dump(ROOT/'batch_status.json',dict(state='complete',completed=states,updated_at=time.time()))
