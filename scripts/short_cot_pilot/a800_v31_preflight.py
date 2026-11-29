"""Bounded CPU-only preflight on A800; never touches CUDA or training."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
ROOT=Path('/m2v_intern/xuboshen/zgw/ROLL')
DATA=ROOT/'artifacts/raw_cot_sft_preflight_20261121'
OUT=ROOT/'artifacts/raw_cot_short_plan_pilot_20261123/prompt_v31'
OUT.mkdir(parents=True,exist_ok=True)
facts={'python':sys.version.split()[0],'executable':sys.executable,'host':__import__('socket').gethostname(),
       'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','tokenizers','numpy','Pillow']}}
try:
    sys.path[:0]=[str(ROOT),str(DATA/'source_context_v2')]
    from pack_raw_cot import setup,tensor_features
    processor=setup(DATA/'runtime_context_v2','raw_cot_context_v2')
    facts['processor_class']=type(processor).__name__
    import gzip
    index=DATA/'formal_dry_run_body_clean_context_v2_fastpath_fix_001/eligible_index.jsonl'
    ids={'scene_042:007','scene_042:012','scene_071:021','scene_131:004'}
    rows=[r for r in (json.loads(l) for l in index.open()) if r['sample_id'] in ids]
    assert len(rows)==4
    facts['recovery']=[]
    for row in rows:
        record=json.load(gzip.open(row['record_path'],'rt'))
        f,m,_=tensor_features(processor,record)
        for k in ['prompt_tokens','prompt_sha256','prompt_ids_sha256','image_hashes','target_tokens','cot_tokens','action_tokens','body_tokens']:
            assert m[k]==row[k],(row['sample_id'],k)
        del f
        errors=[]
        for i,msg in enumerate(record['messages']):
            if msg['role']!='tool':continue
            feedback=json.loads(msg['content'])
            if feedback.get('error_type') or feedback.get('status') in ['error','failed']:
                errors.append(dict(message_index=i,status=feedback.get('status'),error_type=feedback.get('error_type'),
                    text=(feedback.get('text') or '')[:700]))
        facts['recovery'].append(dict(sample_id=row['sample_id'],source=row['source'],
            source_assistant_sha256=record['source_assistant_sha256'],source_event_path=record.get('source_event_path'),
            last_error=errors[-1] if errors else None,current_code=record['target']['tool_calls'][0]['function']['arguments']['code'][:1500],
            processor_prefix_verified=True))
    facts['passed']=True
except Exception as exc:
    facts.update(passed=False,error_type=type(exc).__name__,error=str(exc)[:450])
(OUT/'a800_preflight.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in facts.items() if k!='recovery'}))
