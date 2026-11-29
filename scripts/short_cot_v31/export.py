"""All-item program checks, explicit review coverage, portable evidence artifacts."""
from collections import Counter
import copy
import gzip
import html
import json
import os
from pathlib import Path
import shutil
import tarfile
from common import OUT,CONFIG,dump,read,sha,digest,cpu_processor
from validate import validate

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    manifest=read(OUT/'pilot_manifest.json');ids=[x['sample_id'] for x in manifest['rows']]
    decisions=read(OUT/'semantic_review.json') if (OUT/'semantic_review.json').exists() else {'rows':[]}
    byid={x['sample_id']:x for x in decisions['rows']}
    processor,tensor_features=cpu_processor()
    review=OUT/'review';(review/'images').mkdir(parents=True,exist_ok=True)
    chunks=['<!doctype html><meta charset="utf-8"><title>v3.1 main76 + recovery4</title><style>body{font:15px system-ui;max-width:1450px;margin:24px auto;color:#18202b;background:#fafbfc}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:12px}.images{display:flex;gap:10px;flex-wrap:wrap}.images img{max-width:320px;max-height:270px}section{border-top:2px solid #abc;margin-top:24px}table{border-collapse:collapse}td,th{border:1px solid #bbc;padding:6px}summary{cursor:pointer}</style><h1>v3.1：主76＋4恢复试点</h1><p>原参考图与决策前工作图；不含当前动作之后的结果。程序检查覆盖全部；Agent抽样审核与人工审核分开。needs_human_review及源动作资格待审不会导出训练标签；本次未训练。</p>']
    rows=[];usage=[];accepted_index=[];flag_index=[]
    # This directory contains only reproducible derived exports. Rebuild it so
    # an earlier provisional label cannot survive a later review flag.
    derived_root=OUT/'candidate_records'
    if derived_root.exists():shutil.rmtree(derived_root)
    sampling=read(OUT/'review_sampling_plan.json')
    for item in manifest['rows']:
        sid=item['sample_id'];name=sid.replace(':','_');package=OUT/'packages'/name
        packet=read(package/'step_context_pack.json');receipt=read(package/'input_receipt.json')
        s=OUT/'rewrites'/name/'selection.json';selected=read(s) if s.exists() else {}
        dec=byid.get(sid,{})
        entry=dict(sample_id=sid,group=item['group'],route=packet['route_type'],state='pending',
            source_cot_mask_tokens=receipt['eligible_row']['cot_tokens'],selected=selected,
            review_required=sid in sampling['main_ids']+sampling['recovery_ids'],semantic_review=dec,
            semantic_reviewed=bool(dec),human_reviewed=False,training_release=False)
        for p in sorted((OUT/'rewrites'/name).glob('attempt_*'))+sorted((OUT/'review_repairs'/name).glob('revision_*')):
            if not p.is_dir():continue
            if not (p/'metadata.json').exists() and not (p/'network_failure.json').exists():continue
            md=read(p/'metadata.json') if (p/'metadata.json').exists() else {'input_tokens':None,'output_tokens':None,'reasoning_tokens':None,'network_failure':True}
            raw=read(p/'validation_raw.json') if (p/'validation_raw.json').exists() else {}
            eff=read(p/'validation.json') if (p/'validation.json').exists() else {}
            usage.append(dict(sample_id=sid,path=str(p),review_revision='review_repairs' in str(p),
                raw_format_valid=bool(raw.get('passed') or raw.get('schema_valid_review_flag')),
                effective_format_valid=bool(eff.get('passed') or eff.get('schema_valid_review_flag')),
                local_cleanup=(p/'local_cleanup.json').exists(),**md))
        obj=None
        attempt=Path(dec.get('selected_attempt') or selected.get('attempt',''))
        if selected.get('attempt') and (attempt/'rewrite_output.json').exists():
            obj=read(attempt/'rewrite_output.json');validation=validate(obj,packet,processor.tokenizer)
            entry.update(state=obj['status'],attempt=str(attempt),contract_passed=validation['passed'],
                schema_valid_review_flag=validation.get('schema_valid_review_flag',False),warnings=validation.get('warnings',[]),
                short_cot=obj.get('short_cot'),flag_reason=obj['audit_sidecar'].get('flag_reason'),claims=obj['audit_sidecar']['claims'],
                content_attempt=selected.get('content_attempt'),new_cot_tokens=validation.get('student_cot_tokens'))
            assert validation['passed'] or validation.get('schema_valid_review_flag'),(sid,validation['errors'])
            if validation['passed']:
                original=json.load(gzip.open(package/'original_record.json.gz','rt'));derived=copy.deepcopy(original)
                derived['target']['reasoning_content']=obj['short_cot']
                assert derived['messages']==original['messages'] and derived['images']==original['images']
                assert {k:v for k,v in derived['target'].items() if k!='reasoning_content'}=={k:v for k,v in original['target'].items() if k!='reasoning_content'}
                feature,metrics,_=tensor_features(processor,derived);old=receipt['eligible_row']
                for k in ['prompt_tokens','prompt_sha256','prompt_ids_sha256','image_hashes','images','action_tokens','body_tokens']:assert metrics[k]==old[k],(sid,k)
                labels=feature['batch']['labels'][0];n=metrics['prompt_tokens']
                assert labels[:n-1].eq(-100).all() and labels[-1].item()==-100
                assert int((labels!=-100).sum())==metrics['target_tokens'] and metrics['prefix_equal'] and metrics['parser_equal']
                del feature
                candidate=derived_root/name;candidate.mkdir(parents=True,exist_ok=True)
                dump(candidate/'packing_validation.json',dict(passed=True,metrics=metrics,prefix_equal=True,
                    images_equal=True,action_body_equal=True,loss_masks_recomputed=True,
                    semantic_reviewed=bool(dec),semantic_accepted=dec.get('accepted',False),training_release=False))
                entry.update(packing_passed=True,new_cot_mask_tokens=metrics['cot_tokens'])
                if not dec or dec.get('accepted') and dec.get('source_action_eligibility')!='pending':
                    with gzip.GzipFile(filename=str(candidate/'record.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(derived,ensure_ascii=False).encode())
                    if dec.get('accepted'):
                        accepted_index.append(dict(sample_id=sid,record=str(candidate/'record.json.gz'),record_sha256=sha(candidate/'record.json.gz'),training_release=False))
            if validation.get('schema_valid_review_flag') or dec.get('source_action_eligibility')=='pending' or dec and not dec.get('accepted'):
                flag_index.append(dict(sample_id=sid,state=obj['status'],reason=obj['audit_sidecar'].get('flag_reason'),review=dec))
        elif selected:
            entry.update(state='failed',failure=selected.get('reason'))
        chunks.append('<section id="'+name+'"><h2>'+sid+' / '+packet['route_type']+' / '+item['group']+'</h2>')
        chunks.append('<pre>'+html.escape(json.dumps(dict(state=entry['state'],review=dec or 'not Agent reviewed yet',training_release=False),ensure_ascii=False,indent=2))+'</pre>')
        if obj:
            chunks.append('<h3>Qwen short CoT</h3><pre>'+html.escape(obj.get('short_cot') or 'needs_human_review: '+str(obj['audit_sidecar'].get('flag_reason')))+'</pre>')
            chunks.append('<details><summary>Claims / checks</summary><pre>'+html.escape(json.dumps(dict(sidecar=obj['audit_sidecar'],validation=validation),ensure_ascii=False,indent=2))+'</pre></details>')
        chunks.append('<div class="images">')
        for image in packet['images']:
            dst=review/'images'/(image['sha256']+Path(image['path']).suffix)
            if not dst.exists():shutil.copy2(image['path'],dst)
            assert sha(dst)==image['sha256']
            chunks.append('<figure><figcaption>'+html.escape(str(image.get('label')))+'</figcaption><img src="images/'+dst.name+'"></figure>')
        chunks.extend(['</div><details><summary>Immutable current tool call</summary><pre>'+html.escape(json.dumps(packet['current_action'],ensure_ascii=False,indent=2))+'</pre></details>',
            '<details><summary>Original Teacher current CoT</summary><pre>'+html.escape(packet['teacher_current_raw_cot'])+'</pre></details>',
            '<p><a href="../packages/'+name+'/step_context_pack.json">Full pre-decision messages/tools and image provenance</a> · <a href="../packages/'+name+'/input_receipt.json">Frozen input receipt</a></p></section>'])
        rows.append(entry)
    (review/'index.html').write_text('\n'.join(chunks))
    dump(OUT/'review_summary.json',dict(rows=rows));dump(OUT/'usage_calls.json',usage)
    stats=dict(total=manifest['total'],main_count=76,extra_count=manifest['extra_count'],states=dict(Counter(r['state'] for r in rows)),
        ok_contract=sum(bool(r.get('contract_passed')) for r in rows),packing_passed=sum(bool(r.get('packing_passed')) for r in rows),
        model_requested_review=sum(bool(r.get('schema_valid_review_flag')) for r in rows),
        first_api_raw_format_valid=sum(c['raw_format_valid'] for c in usage if '/attempt_01_network_01' in c['path']),
        first_api_local_repaired=sum(c['local_cleanup'] and c['effective_format_valid'] for c in usage if '/attempt_01_network_01' in c['path']),
        content_retry_cases=sum(r.get('content_attempt',1)>1 for r in rows),calls=len(usage),
        total_input_tokens=sum(x.get('input_tokens') or 0 for x in usage),total_output_tokens=sum(x.get('output_tokens') or 0 for x in usage),
        total_reasoning_tokens=sum(x.get('reasoning_tokens') or 0 for x in usage),total_cached_tokens=sum(x.get('cached_tokens') or 0 for x in usage),
        missing_usage=sum(x.get('input_tokens') is None for x in usage),response_models=dict(Counter(x.get('response_model') for x in usage)),
        semantic_reviewed=sum(bool(r['semantic_reviewed']) for r in rows),
        semantic_accepted=sum(bool(r['semantic_review'].get('accepted')) for r in rows),
        semantic_accepted_ok_labels=sum(r['state']=='ok' and bool(r['semantic_review'].get('accepted')) and
            r['semantic_review'].get('source_action_eligibility')!='pending' for r in rows),
        semantic_accepted_review_flags=sum(r['state']=='needs_human_review' and bool(r['semantic_review'].get('accepted')) for r in rows),
        first_candidate_semantic_accepted=sum(bool(r['semantic_review'].get('first_candidate_accepted')) for r in rows),
        source_qualification_pending=sum(r['semantic_review'].get('source_action_eligibility')=='pending' for r in rows),
        main_semantic_reviewed=sum(bool(r['semantic_reviewed']) for r in rows if r['group']=='main76'),
        extras_semantic_reviewed=sum(bool(r['semantic_reviewed']) for r in rows if r['group']=='recovery_extra'),
        original_cot_mask_tokens=sum(r['source_cot_mask_tokens'] for r in rows if r.get('packing_passed')),
        new_cot_mask_tokens=sum(r.get('new_cot_mask_tokens',0) for r in rows),
        by_route={route:dict(n=sum(r['route']==route for r in rows),ok=sum(r['route']==route and bool(r.get('contract_passed')) for r in rows),
            tokens=[r.get('new_cot_tokens') for r in rows if r['route']==route and r.get('new_cot_tokens') is not None]) for route in CONFIG['budgets']},
        thinking_budget=2048,low_budget_experiment=False,human_reviewed=0,monetary_cost=None,training_started=False,training_release=False)
    dump(OUT/'metrics_summary.json',stats);dump(OUT/'reviewed_candidate_index.json',dict(training_release=False,rows=accepted_index));dump(OUT/'qualification_queue.json',dict(rows=flag_index))
    paths=set(p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.json','.txt'])
    for directory in ['packages','review','rewrites','review_repairs','candidate_records','source_snapshot','recovery_audit','postprocess_source']:
        paths.update(p for p in (OUT/directory).rglob('*') if p.is_file() and p.name not in ['request.json.gz','response.sse'])
    archive=OUT/'review_bundle.tar.gz'
    with tarfile.open(archive,'w:gz') as t:
        for p in sorted(paths):t.add(p,arcname=str(p.relative_to(OUT)))
    print(json.dumps(dict(states=stats['states'],packing=stats['packing_passed'],reviewed=stats['semantic_reviewed'],bundle_bytes=archive.stat().st_size,bundle_sha256=sha(archive))))

if __name__=='__main__':main()
