"""CPU-only, whitelist-based packages from the frozen 3277 eligible records."""
import ast
from collections import Counter
import copy
import gzip
import json
import os
from pathlib import Path
import re
import sys
import time

from common import ROOT, DATA, OUT, MODEL, SCENES, CONFIG, SYSTEM, dump, read, sha, digest


def action_intent(code):
    """Conservative reachable-function summary, never execute teacher Python."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return dict(status='needs_review', reason='syntax_error', calls=[])
    functions = {n.name:n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    calls, assignments, pending, visited = [], [], [tree], set()
    class Walk(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            pass
        visit_AsyncFunctionDef = visit_FunctionDef
        def visit_Call(self, node):
            name = ast.unparse(node.func)
            calls.append(name)
            if isinstance(node.func, ast.Name) and node.func.id in functions and node.func.id not in visited:
                visited.add(node.func.id); pending.extend(functions[node.func.id].body)
            self.generic_visit(node)
        def visit_Assign(self, node):
            assignments.extend(ast.unparse(t) for t in node.targets)
            self.generic_visit(node)
        def visit_AugAssign(self, node):
            assignments.append(ast.unparse(node.target)); self.generic_visit(node)
    while pending:
        Walk().visit(pending.pop())
    creates = any('primitive_' in c or c.endswith(('from_pydata','bmesh.ops.create_cube','bmesh.ops.create_cone')) for c in calls)
    creates |= any(c.endswith(('meshes.new','curves.new')) for c in calls)
    mutations = creates or any('.ops.' in c or c.endswith(('.new','.remove','.clear','.link','.unlink','.append','.update','.transform_apply')) for c in calls)
    mutations |= any('.' in a or '[' in a for a in assignments)
    # Query-only support is intentionally narrow; unsupported calls remain reviewable.
    allowed = ('print','len','list','tuple','dict','str','float','int','round','range','enumerate','sorted','getattr','hasattr','isinstance','min','max','abs','sum')
    query = not mutations and all(c in allowed or c in functions or c.endswith(('.get','.keys','.values','.items','.to_list','.copy')) for c in calls)
    return dict(status='supported' if mutations or query else 'needs_review', creates=bool(creates),
                mutates=bool(mutations), readonly=bool(query), calls=sorted(set(calls)),
                writes=sorted(set(assignments)), reachable_helpers=sorted(visited))


def state_of(messages):
    text = messages[-1]['content']
    assert isinstance(text,str) and text.startswith('Current public scene state: ')
    return json.loads(text.split(': ',1)[1])['public_scene_state']


def main():
    started=time.monotonic()
    index=DATA/'formal_dry_run_body_clean_context_v2_fastpath_fix_001/eligible_index.jsonl'
    rows=[json.loads(x) for x in index.open()]
    assert len(rows)==3277 and len({r['scene_id'] for r in rows})==199
    assert not any(r['scene_id']=='scene_171' for r in rows)
    selected=sorted((r for r in rows if r['scene_id'] in SCENES),key=lambda r:r['sample_id'])
    assert Counter(r['scene_id'] for r in selected)==Counter(SCENES)
    assert not (OUT/'pilot_manifest.json').exists(), 'Immutable package version already exists'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(DATA/'source_context_v2'))
    from pack_raw_cot import setup, tensor_features
    processor=setup(DATA/'runtime_context_v2','raw_cot_context_v2')
    policy=read(DATA/'all_body_clean_context_v2/context_policy_manifest.json')
    manifest=read(DATA/'formal_dry_run_body_clean_context_v2_fastpath_fix_001/manifest.json')
    assert manifest['manifest_hash']=='4f801450dc8088a3040992a0ccebdad3f969cd390a8319c831bc2d469568dd5a'
    for name,h in policy['context_sources'].items():
        assert sha(DATA/'runtime_context_v2/v2s_integration/agent'/name)==h
    OUT.mkdir(parents=True,exist_ok=True)
    dump(OUT/'rewrite_config.json',CONFIG)
    (OUT/'rewrite_system.txt').write_text(SYSTEM)
    summaries=[]
    for row in selected:
        path=Path(row['record_path']); assert sha(path)==row['record_sha256']
        record=json.load(gzip.open(str(path),'rt'))
        sid=record['sample_id']; assert sid==row['sample_id']
        assert record['context_profile_sha256']==policy['context_profile_sha256']
        assert not record['content_escapes']
        assert all('reasoning_content' not in m and 'reasoning' not in m for m in record['messages'])
        feature,checked,_=tensor_features(processor,record)
        for key in ['prompt_tokens','prompt_sha256','prompt_ids_sha256','image_hashes','images','target_tokens','cot_tokens','action_tokens','body_tokens']:
            assert checked[key]==row[key],(sid,key)
        del feature
        action=record['target']['tool_calls']; assert len(action)==1
        fn=action[0]['function'];args=fn['arguments']
        assert isinstance(args,dict)
        code=args.get('code','');state=state_of(record['messages'])
        intent=action_intent(code) if fn['name']=='execute_blender_code' else {}
        geometry=[x for x in state.get('objects',[]) if x.get('type') in ['MESH','CURVE','SURFACE','META','FONT','VOLUME']]
        errors=[]
        for i,m in enumerate(record['messages']):
            if m['role']=='tool':
                feedback=json.loads(m['content'])
                if feedback.get('error_type') or feedback.get('status') in ['error','failed']:
                    errors.append(dict(evidence_id='msg:%03d'%i,error_type=feedback.get('error_type'),status=feedback.get('status')))
        if fn['name']=='finish':route='D2'
        elif fn['name'] in ['reference.crop','scene.list_objects','render_scene_view']:route='D1'
        elif intent.get('readonly'):route='D1'
        elif intent.get('status')=='needs_review':route=None
        else:route='A' if not geometry and intent.get('creates') else 'B'
        # C is never guessed from old errors: a reviewer must establish action linkage.
        route_status='needs_review' if route is None or errors else 'routed'
        folder=OUT/'packages'/sid.replace(':','_');folder.mkdir(parents=True,exist_ok=True)
        catalog=[dict(id='tools:public',source='student_tools'),dict(id='state:current',source='student_messages',message_index=len(record['messages'])-1),
                 dict(id='action:current',source='current_action',action_sha256=digest(action)),
                 dict(id='raw_cot:current',source='teacher_current_raw_cot',trust='fallible_candidate')]
        for i,m in enumerate(record['messages']):
            catalog.append(dict(id='msg:%03d'%i,source='student_messages',message_index=i,role=m['role']))
        if code:
            for i,line in enumerate(code.splitlines(),1):
                catalog.append(dict(id='action:L%04d'%i,source='current_action_code',line=i,line_sha256=digest(line)))
        images=[];messages=copy.deepcopy(record['messages']);iterator=iter(record['images'])
        for i,m in enumerate(messages):
            if not isinstance(m.get('content'),list):continue
            for part in m['content']:
                if part.get('type')!='image':continue
                ref=next(iterator);position=len(images);expected=row['image_hashes'][position]
                assert sha(ref['path'])==ref['sha256']==expected
                if ref.get('generated_step') is not None:assert ref['generated_step']<record['step']
                from PIL import Image
                with Image.open(ref['path']) as image:size=list(image.size)
                item=dict(image_id='image:%d'%position,path=ref['path'],sha256=expected,size=size,
                          label=ref.get('label'),generated_step=ref.get('generated_step'),
                          camera_id=ref.get('camera_id'),source_kind=ref.get('source_kind'),message_index=i)
                images.append(item);part.update(image_id=item['image_id'])
                catalog.append(dict(id=item['image_id'],source='student_visible_image',sha256=expected,
                    message_index=i,generated_step=ref.get('generated_step'),label=ref.get('label')))
        assert len(images)==len(record['images']) and next(iterator,None) is None
        packet=dict(schema_version='step_context_pack_v1',sample_id=sid,step=record['step'],
                    route_type=route,route_status=route_status,soft_budget=CONFIG['budgets'].get(route),
                    student_messages=messages,student_tools=record['tools'],
                    current_action=action,teacher_current_raw_cot=record['target']['reasoning_content'],
                    images=images,evidence_catalog=catalog,
                    camera_state={n:dict(state='unknown',basis='No static whole-history proof of current camera preservation; initial reference protocol remains valid') for n in ['PublicCamera0','PublicCamera1','render_selection']})
        # Images are represented by IDs in text; actual bytes are attached separately in this exact order.
        api_packet=copy.deepcopy(packet)
        for image in api_packet['images']:image.pop('path')
        text=json.dumps(api_packet,ensure_ascii=False,separators=(',',':'))
        load=len(processor.tokenizer(SYSTEM+'\n'+text,add_special_tokens=False)['input_ids'])+row['visual_tokens']+CONFIG['max_tokens']
        receipt=dict(sample_id=sid,source_record_path=str(path),source_record_sha256=sha(path),
            source_assistant_sha256=record['source_assistant_sha256'],eligible_row=row,
            packet_sha256=digest(packet),api_text_sha256=digest(text),action_sha256=digest(action),
            normal_body_sha256=digest(record['target'].get('content','')),images=images,
            allowed_sources=['frozen student messages/tools/images','current teacher reasoning','current executed action'],
            current_and_future_results_included=False,prefix_revalidated=True,
            route=dict(type=route,status=route_status,pre_geometry=len(geometry),intent=intent,prior_hard_errors=errors),
            camera_state=packet['camera_state'],load_proxy_including_output_reserve=load,
            load_proxy_note='Qwen3.5 tokenizer plus frozen student visual tokens; not provider internal tokenization')
        dump(folder/'step_context_pack.json',packet);dump(folder/'evidence_catalog.json',catalog)
        dump(folder/'input_receipt.json',receipt)
        (folder/'api_text.txt').write_text(text)
        with gzip.GzipFile(filename=str(folder/'original_record.json.gz'),mode='wb',mtime=0) as f:
            f.write(json.dumps(record,ensure_ascii=False).encode())
        summaries.append(dict(sample_id=sid,scene_id=record['scene_id'],step=record['step'],route_type=route,
            route_status=route_status,tool=fn['name'],pre_geometry=len(geometry),
            raw_cot_tokens=row['cot_tokens'],action_tokens=row['action_tokens'],student_prompt_tokens=row['prompt_tokens'],
            input_load_proxy=load,image_count=len(images),packet_sha256=digest(packet),
            action_sha256=digest(action),prior_hard_errors=len(errors),
            code_calls=intent.get('calls',[]),code_lines=len(code.splitlines())))
        dump(OUT/'prepare_status.json',dict(stage='packing',completed=len(summaries),total=76,latest=sid))
    # API selection is frozen BEFORE requests, from routes and complete-input load.
    selected_ids=[]
    def add(sid):
        if sid not in selected_ids:selected_ids.append(sid)
    for scene in SCENES:
        candidates=[x for x in summaries if x['scene_id']==scene and x['route_type']=='A']
        assert candidates,('No first build',scene);add(candidates[0]['sample_id'])
    for x in summaries:
        if x['route_type']=='D2':add(x['sample_id'])
    heavy=sorted(summaries,key=lambda x:x['input_load_proxy'],reverse=True)[:2]
    for x in heavy:add(x['sample_id'])
    for scene in ['scene_023','scene_064']:
        candidates=[x for x in summaries if x['scene_id']==scene and x['route_type']=='D1']
        if candidates:add(candidates[0]['sample_id'])
    for scene in ['scene_074','scene_021']:
        candidates=[x for x in summaries if x['scene_id']==scene and x['route_type']=='B' and x['step']>=15]
        if candidates:add(max(candidates,key=lambda x:x['step'])['sample_id'])
    assert 8<=len(selected_ids)<=12,selected_ids
    byid={x['sample_id']:x for x in summaries}
    dump(OUT/'pilot_manifest.json',dict(version='pilot_76_v1',eligible_count=3277,scenes=SCENES,total=76,
        eligible_index_sha256=sha(index),source_manifest_hash=manifest['manifest_hash'],
        config_sha256=digest(CONFIG),source_policy_sha256=sha(DATA/'all_body_clean_context_v2/context_policy_manifest.json'),
        rows=summaries,route_counts=dict(Counter(x['route_type'] for x in summaries)),
        needs_route_review=[x['sample_id'] for x in summaries if x['route_status']!='routed'],
        hard_recovery_coverage=sum(x['route_type']=='C' for x in summaries),
        small_batch=dict(ids=selected_ids,heavy_ids=[x['sample_id'] for x in heavy],
            selection_rule='First build per room; both finishes; two largest complete-input proxies; early observations; late edits/probes',
            selected_before_api=True,rows=[byid[sid] for sid in selected_ids]),
        source_files={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        seconds=time.monotonic()-started))
    dump(OUT/'prepare_status.json',dict(stage='complete',completed=76,total=76,small_batch=len(selected_ids)))
    print(json.dumps(dict(stage='complete',count=76,routes=dict(Counter(x['route_type'] for x in summaries)),
                         small_batch=selected_ids,heavy=[x['sample_id'] for x in heavy])))


if __name__=='__main__':
    main()
