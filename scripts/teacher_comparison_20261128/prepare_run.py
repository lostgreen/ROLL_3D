"""Freeze five existing train tasks for teacher diagnosis and copy the harness."""
from pathlib import Path
import hashlib,json,shutil
REPO=Path('/m2v_intern/xuboshen/zgw/ROLL'); OUT=Path('/data/zgw/teacher_comparison_20261128')
SOURCE=REPO/'artifacts/indoor_qwen_200rollout_20261121'
def read(p):return json.loads(p.read_text())
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=read(SOURCE/'config.json')
reasons={'scene_001':'正常卧室粗模基线，5个源物体。','scene_081':'独立客厅：座椅、茶几等空间布局。','scene_171':'客餐一体难例：两个功能区，7个源物体；此前质量争议并从训练排除。','scene_021':'既有Qwen墙洞动作严重几何错误的诊断题；本次从同一S0重跑。','scene_131':'餐厅重复椅与桌椅比例，7个源物体。'}
rows=[]
for sid,reason in reasons.items():
    r=next(x for x in old['rows'] if x['id']==sid)
    task=SOURCE/'public'/sid/'task.json';t=read(task)
    assert Path(t['initial_blend']).is_file() and all(Path(x['image']).is_file() for x in t['references'])
    rows.append(dict(id=sid,split='train',purpose='teacher_diagnostic',selection_reason=reason,room_id=r['room_id'],room_class=r['room_class'],object_count=r['object_count'],public_views=r['public_views'],task_path=str(task),task_sha256=sha(task),initial_blend_sha256=sha(Path(t['initial_blend'])),reference_sha256=[sha(Path(x['image'])) for x in t['references']]))
manifest=dict(authorization_revision='user_allows_train_teacher_diagnostic_20261128',source_root=str(SOURCE),selection_before_rollout=True,independent_student_dev=False,rows=rows,first_three=[r['id'] for r in rows[:3]])
dump(OUT/'frozen_tasks.json',manifest)
runner=(SOURCE/'source/base_runner.py').read_text()
runner=runner.replace('from v2s_integration.agent.api_transport import invoke','from nonstream_transport import invoke')
runner=runner.replace('def cost(record, pricing):','def cost(record, pricing):\n    if pricing.get("status") == "unverified": return None')
target=OUT/'code/base_runner.py';target.write_text(runner)
protocol=dict(transport='native_chat_nonstream_v1',max_steps=25,max_output_tokens=32768,max_episode_seconds=10800,request_timeout=900,max_transport_attempts=3,history_policy='append_only_no_checkpoint_or_lossy_compression',same_public_inputs=True,student_tokenizer='/m2v_intern/xuboshen/models/Qwen3.5-9B',model_content_retries=0,transport_retries_separate=True,quality_evaluated=False)
models={'qwen':('qwen3.8-max@alibaba_bailian',dict(enable_thinking=True,thinking_budget=16384,preserve_thinking=True,temperature=1.0,top_p=.95)),'ds':('deepseek-v4-1-flash-261017',dict(thinking={'type':'enabled'},reasoning_effort='high'))}
dump(OUT/'protocol.json',dict(**protocol,models={k:dict(model=v[0],parameters=v[1]) for k,v in models.items()},runner_sha256=sha(target),original_runner_sha256=sha(SOURCE/'source/base_runner.py'),runner_difference='Use isolated nonstream transport preserving reasoning_content; disable unverified pricing. Tool/renderer/history behavior reuses frozen source.',sampling_note='DS thinking ignores temperature; native thinking controls and tokenizers differ. Equal output cap and tools, not claimed identical sampling distribution.'))
for label,(model,params) in models.items():
    root=OUT/label;root.mkdir(exist_ok=True)
    for name in ['public','cpu_runtime']:
        p=root/name
        if not p.exists():p.symlink_to(SOURCE/name,target_is_directory=True)
    cfg={**old,**protocol,'root':str(root),'model':model,'parameters':params,'rows':[r for r in old['rows'] if r['id'] in reasons],'pricing':{'status':'unverified'},'hint':False,'concurrency':1}
    dump(root/'config.json',cfg)
print(json.dumps(dict(frozen_count=len(rows),first_three=manifest['first_three'],task_hashes_verified=True,runner_sha256=sha(target))))
