"""Freeze historical published Qwen sources; no model/API invocation."""
from pathlib import Path
import hashlib,json
ROOT=Path('/data/zgw/teacher_comparison_20261128');SOURCE=Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
frozen=read(ROOT/'frozen_tasks.json');cards={x['id']:x for x in read(SOURCE/'gallery_export/gallery_data.json')['cases']};rows={}
for task in frozen['rows']:
    sid=task['id'];card=cards[sid];attempt=card.get('attempt','original')
    parent=SOURCE/'retry17_v1' if attempt=='retry17_v1' else SOURCE
    run=parent/'runs'/sid;p=run/'status.json';s=read(p);cfg=read(parent/'config.json')
    assert Path(s['episode']).is_dir()
    blend=Path(s['episode'])/'scene.blend'
    if not blend.exists():blend=next(x for x in [run/'last_state.blend',*sorted(run.glob('state_*.blend'),reverse=True)] if x.exists())
    binding=read(run/'binding.json') if (run/'binding.json').exists() else {}
    if binding:
        assert binding['initial_blend_sha256']==task['initial_blend_sha256'],sid
        assert binding['reference_sha256']==task['reference_sha256'],sid
    rows[sid]=dict(run_root=str(run),status_path=str(p),status_sha256=sha(p),blend=str(blend),blend_sha256=sha(blend),historical=True,published_attempt=attempt,original_first_status=str(SOURCE/'runs'/sid/'status.json'),status=s['status'],steps=s['steps'],termination=s.get('termination_reason'),max_steps=cfg['max_steps'],max_output_tokens=cfg['max_output_tokens'],parameters=cfg['parameters'],model=cfg['model'],history_policy=binding.get('history_policy'),source_code_sha256=cfg.get('code_hashes'),note='Existing published engineering retry is explicitly marked; no new sample requested.' if attempt=='retry17_v1' else 'Reuse existing original Qwen trajectory.')
(ROOT/'historical_qwen_sources.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:{x:v[x] for x in ['published_attempt','steps','termination']} for k,v in rows.items()},ensure_ascii=False))
