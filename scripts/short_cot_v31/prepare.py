"""Verify all 76 + 4 frozen records and package pre-decision recovery evidence."""
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import shutil
import socket
import time

from common import ROOT,DATA,BASE,OUT,CONFIG,SYSTEM,dump,read,sha,digest,cpu_processor

RECOVERY={
 'scene_042:007':dict(previous=6,needle='flip',action_needle='bmesh',source='original'),
 'scene_042:012':dict(previous=11,needle='LESS_EQUAL',action_needle='LESS_THAN',source='original'),
 'scene_071:021':dict(previous=20,needle='depsgraph_get',action_needle='evaluated_depsgraph_get',source='original'),
 'scene_131:004':dict(previous=3,needle='Material',action_needle='box',source='retry17_v1'),
}

def verify(row,record,processor,tensor_features):
    assert sha(row['record_path'])==row['record_sha256']
    feature,m,_=tensor_features(processor,record)
    for k in ['prompt_tokens','prompt_sha256','prompt_ids_sha256','image_hashes','images','target_tokens','cot_tokens','action_tokens','body_tokens']:
        assert m[k]==row[k],(row['sample_id'],k)
    del feature
    assert not record['content_escapes']
    assert all('reasoning_content' not in m and 'reasoning' not in m for m in record['messages'])
    for image in record['images']:
        assert sha(image['path'])==image['sha256']
        assert image.get('generated_step') is None or image['generated_step']<record['step']

def recovery_pack(row,record,spec,processor,candidate):
    sid=row['sample_id'];messages=record['messages'];action=record['target']['tool_calls']
    assert row['source']==spec['source'] and record['source_assistant_sha256']==candidate['assistant_sha256']
    assert record['step']==spec['previous']+1 and len(action)==1
    assert action[0]['function']['name']=='execute_blender_code'
    code=action[0]['function']['arguments']['code']
    assert spec['action_needle'].lower() in code.lower()
    prior=[]
    for i,m in enumerate(messages):
        if m['role']!='tool':continue
        feedback=json.loads(m['content'])
        if feedback.get('error_type') or feedback.get('status') in ['failed','error']:
            prior.append((i,feedback))
    assert prior,'No actual pre-decision error'
    error_index,feedback=prior[-1]
    assert spec['needle'].lower() in json.dumps(feedback).lower(),(sid,'Wrong preceding error')
    # The selected latest error must be the immediately preceding action result.
    assert not any(m['role']=='assistant' for m in messages[error_index+1:])
    folder=OUT/'packages'/sid.replace(':','_');folder.mkdir(parents=True,exist_ok=True)
    catalog=[dict(id='tools:public',source='student_tools'),
        dict(id='state:current',source='student_messages',message_index=len(messages)-1),
        dict(id='action:current',source='current_action',action_sha256=digest(action)),
        dict(id='raw_cot:current',source='teacher_current_raw_cot',trust='fallible_candidate')]
    for i,m in enumerate(messages):catalog.append(dict(id='msg:%03d'%i,source='student_messages',message_index=i,role=m['role']))
    for i,line in enumerate(code.splitlines(),1):catalog.append(dict(id='action:L%04d'%i,source='current_action_code',line=i,line_sha256=digest(line)))
    visible=copy.deepcopy(messages);images=[];iterator=iter(record['images'])
    from PIL import Image
    for i,m in enumerate(visible):
        if not isinstance(m.get('content'),list):continue
        for part in m['content']:
            if part.get('type')!='image':continue
            ref=next(iterator)
            with Image.open(ref['path']) as im:size=list(im.size)
            item=dict(image_id='image:%d'%len(images),path=ref['path'],sha256=ref['sha256'],size=size,
                label=ref.get('label'),generated_step=ref.get('generated_step'),camera_id=ref.get('camera_id'),
                source_kind=ref.get('source_kind'),message_index=i)
            images.append(item);part['image_id']=item['image_id']
            catalog.append(dict(id=item['image_id'],source='student_visible_image',sha256=ref['sha256'],message_index=i,
                generated_step=ref.get('generated_step'),label=ref.get('label')))
    assert next(iterator,None) is None and len(images)==len(record['images'])
    camera={n:dict(state='unknown',basis='No whole-history proof of camera preservation; initial reference protocol remains valid') for n in ['PublicCamera0','PublicCamera1','render_selection']}
    packet=dict(schema_version='step_context_pack_v1',sample_id=sid,step=record['step'],route_type='C',route_status='routed',
        soft_budget=250,student_messages=visible,student_tools=record['tools'],current_action=action,
        teacher_current_raw_cot=record['target']['reasoning_content'],images=images,evidence_catalog=catalog,camera_state=camera)
    api=copy.deepcopy(packet)
    for image in api['images']:image.pop('path')
    text=json.dumps(api,ensure_ascii=False,separators=(',',':'))
    state=json.loads(messages[-1]['content'].split(': ',1)[1])['public_scene_state']
    geometry=[x for x in state.get('objects',[]) if x.get('type')=='MESH']
    receipt=dict(sample_id=sid,source_record_path=row['record_path'],source_record_sha256=row['record_sha256'],
        source_assistant_sha256=record['source_assistant_sha256'],eligible_row=row,packet_sha256=digest(packet),
        api_text_sha256=digest(text),action_sha256=digest(action),normal_body_sha256=digest(record['target'].get('content','')),
        prefix_revalidated=True,current_and_future_results_included=False,images=images,camera_state=camera,
        route=dict(type='C',status='routed',prior_error_message='msg:%03d'%error_index,prior_error_type=feedback.get('error_type'),
            linkage='Immediately prior real error and current recovery code; reviewed from current frozen record',pre_geometry=len(geometry)),
        load_proxy_including_output_reserve=len(processor.tokenizer(SYSTEM+'\n'+text,add_special_tokens=False)['input_ids'])+row['visual_tokens']+CONFIG['max_tokens'])
    dump(folder/'step_context_pack.json',packet);dump(folder/'input_receipt.json',receipt);dump(folder/'evidence_catalog.json',catalog)
    (folder/'api_text.txt').write_text(text)
    with gzip.GzipFile(filename=str(folder/'original_record.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(record,ensure_ascii=False).encode())
    # Audit-only outcome stays outside all API package fields.
    dump(OUT/'recovery_audit'/sid.replace(':','_')/'source_receipt.json',dict(sample_id=sid,source=row['source'],
        previous_error_step=spec['previous'],error_message_index=error_index,error_type=feedback.get('error_type'),
        error_excerpt=(feedback.get('text') or '')[:1000],current_code_sha256=digest(code),
        source_assistant_sha256=record['source_assistant_sha256'],historical_outcome=candidate['historical_outcome'],
        outcome_in_api=False,pre_geometry=len(geometry),record_prefix_and_hash_verified=True))
    return dict(sample_id=sid,scene_id=record['scene_id'],step=record['step'],route_type='C',route_status='routed',group='recovery_extra',
        packet_sha256=digest(packet),source_record_sha256=row['record_sha256'],input_load_proxy=receipt['load_proxy_including_output_reserve'])

def main():
    start=time.monotonic();OUT.mkdir(parents=True,exist_ok=True)
    assert 'ge26-60' in socket.gethostname(),'Only the authorized A800'
    assert not (OUT/'pilot_manifest.json').exists(),'Existing frozen experiment: do not prepare again'
    preflight=read(OUT/'a800_preflight.json');assert preflight['passed']
    index=DATA/'formal_dry_run_body_clean_context_v2_fastpath_fix_001/eligible_index.jsonl'
    eligible=[json.loads(l) for l in index.open()];assert len(eligible)==3277
    byid={x['sample_id']:x for x in eligible}
    parent=read(BASE/'prompt_v2/pilot_manifest.json');assert sha(index)==parent['eligible_index_sha256']
    candidates=read(Path(__file__).with_name('recovery_candidates.json'))['recovery_candidates'];candidates={x['sample_id']:x for x in candidates}
    processor,tensor_features=cpu_processor();rows=[];errors=[]
    for old in parent['rows']:
        sid=old['sample_id'];row=byid[sid];record=json.load(gzip.open(row['record_path'],'rt'))
        verify(row,record,processor,tensor_features)
        src=BASE/'packages'/sid.replace(':','_');packet=read(src/'step_context_pack.json')
        assert digest(packet)==old['packet_sha256'] and digest(packet['current_action'])==old['action_sha256']
        assert packet['route_status']=='routed'
        dst=OUT/'packages'/src.name;dst.mkdir(parents=True,exist_ok=True)
        for f in src.iterdir():
            if f.is_file():shutil.copy2(f,dst/f.name)
        rows.append(dict(old,group='main76',source_record_sha256=row['record_sha256']))
        dump(OUT/'prepare_status.json',dict(stage='main_prefix_check',finished=len(rows),total=80))
    for sid,spec in RECOVERY.items():
        try:
            row=byid[sid];record=json.load(gzip.open(row['record_path'],'rt'));verify(row,record,processor,tensor_features)
            rows.append(recovery_pack(row,record,spec,processor,candidates[sid]))
        except Exception as exc:errors.append(dict(sample_id=sid,error_type=type(exc).__name__,reason=str(exc)[:250]))
    dump(OUT/'recovery_verification.json',dict(candidates=4,passed=sum(x['group']=='recovery_extra' for x in rows),failures=errors))
    # Freeze a stratified main sample BEFORE generation: 4 A, 12 B, 12 D1, 2 D2.
    selected=set(parent['small_batch']['ids'])
    for route,count in [('A',4),('B',12),('D1',12),('D2',2)]:
        candidates=[x for x in rows if x['group']=='main76' and x['route_type']==route]
        while sum(x['sample_id'] in selected for x in candidates)<count:
            chosen=[x for x in rows if x['sample_id'] in selected]
            pending=[x for x in candidates if x['sample_id'] not in selected]
            def rank(x):
                same=[y for y in chosen if y['scene_id']==x['scene_id']]
                spread=min([abs(y['step']-x['step']) for y in same] or [100])
                return (len(same),-spread,x['sample_id'])
            selected.add(min(pending,key=rank)['sample_id'])
    assert len(selected)==30
    review=dict(main_ids=sorted(selected),recovery_ids=[x['sample_id'] for x in rows if x['group']=='recovery_extra'],
        selected_before_api=True,rule='All prior11; A4/B12/D1 12/D2 2, balance rooms and step spread; all extras and every flagged/high-risk case added later',reviewer='main_agent; not human')
    dump(OUT/'review_sampling_plan.json',review)
    manifest=dict(version='pilot_v31_main76_plus_verified_recovery',eligible_count=3277,source_manifest_hash=parent['source_manifest_hash'],
        eligible_index_sha256=sha(index),parent_manifest_sha256=sha(BASE/'prompt_v2/pilot_manifest.json'),
        total=len(rows),main_count=76,extra_count=len(rows)-76,rows=rows,
        groups={g:[x['sample_id'] for x in rows if x['group']==g] for g in ['main76','recovery_extra']},
        route_counts=dict(Counter(x['route_type'] for x in rows)),config_sha256=digest(CONFIG),
        thinking_budget=2048,low_budget_experiment=False,training_release=False,machine='100004879',
        review_sampling_sha256=digest(review),source_files={p.name:sha(p) for p in Path(__file__).parent.iterdir() if p.is_file()},seconds=time.monotonic()-start)
    dump(OUT/'pilot_manifest.json',manifest);dump(OUT/'rewrite_config.json',CONFIG);(OUT/'rewrite_system.txt').write_text(SYSTEM)
    snapshot=OUT/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in Path(__file__).parent.iterdir():
        if p.is_file():shutil.copy2(p,snapshot/p.name)
    dump(OUT/'prepare_status.json',dict(stage='complete',main=76,extra=len(rows)-76,total=len(rows),seconds=time.monotonic()-start))
    print(json.dumps(dict(main=76,verified_extra=len(rows)-76,recovery_failures=errors,routes=manifest['route_counts'],review_main=30)))

if __name__=='__main__':main()
