"""Candidate label checks and movable review; no training-data promotion."""
from collections import Counter
import copy
import gzip
import html
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
import tarfile

from common import ROOT, DATA, OUT, CONFIG, dump, read, sha, digest
from validate import validate


def summary_stats(values):
    if not values:return None
    values=sorted(values)
    return dict(n=len(values),p50=statistics.median(values),p95=values[max(0,__import__('math').ceil(len(values)*.95)-1)],max=max(values),sum=sum(values))


def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(DATA/'source_context_v2'))
    from pack_raw_cot import setup,tensor_features
    processor=setup(DATA/'runtime_context_v2','raw_cot_context_v2')
    manifest=read(OUT/'pilot_manifest.json');ids=manifest['small_batch']['ids'];rows=[]
    decisions=read(OUT/'semantic_review.json') if (OUT/'semantic_review.json').exists() else {'rows':[]}
    decisions_by_id={x['sample_id']:x for x in decisions['rows']}
    review=OUT/'review';review.mkdir(exist_ok=True)
    (review/'images').mkdir(exist_ok=True)
    chunks=['<!doctype html><meta charset="utf-8"><title>Short CoT pilot</title><style>body{font:15px system-ui;max-width:1500px;margin:24px auto;background:#f6f7f9;color:#18202b}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:14px}.images{display:flex;flex-wrap:wrap;gap:8px}.images img{max-width:350px;max-height:270px}section{border-top:2px solid #9ba;padding:18px 0}summary{cursor:pointer}table{border-collapse:collapse}td,th{border:1px solid #bbc;padding:6px}</style><h1>Short CoT: 11-step interface pilot</h1><p>Only the current Teacher reasoning is rewritten. All images below are STUDENT-VISIBLE BEFORE that decision. No next-step or final image is included. Contract pass and semantic acceptance are separate. This is candidate data, not a training release.</p>']
    copied=[];cost_calls=[]
    for sid in ids:
        name=sid.replace(':','_');package=OUT/'packages'/name
        packet=read(package/'step_context_pack.json');receipt=read(package/'input_receipt.json')
        selected=read(OUT/'rewrites'/name/'selection.json') if (OUT/'rewrites'/name/'selection.json').exists() else {}
        decision=decisions_by_id.get(sid,{})
        entry=dict(sample_id=sid,route=packet['route_type'],contract_passed=bool(selected.get('accepted_contract')),
                   semantic_accepted=decision.get('accepted',False),semantic_review=decision,
                   source_cot_tokens=receipt['eligible_row']['cot_tokens'],
                   load_proxy=receipt['load_proxy_including_output_reserve'],images=len(packet['images']))
        snippets=[]
        for attempt in sorted((OUT/'rewrites'/name).glob('attempt_*')):
            if (attempt/'metadata.json').exists():cost_calls.append(dict(sample_id=sid,path=str(attempt),**read(attempt/'metadata.json')))
        for attempt in sorted((OUT/'review_repairs'/name).glob('revision_*')):
            if attempt.is_dir() and (attempt/'metadata.json').exists():cost_calls.append(dict(sample_id=sid,path=str(attempt),review_revision=True,**read(attempt/'metadata.json')))
        chunks.append('<section id="'+name+'"><h2>'+sid+' / '+packet['route_type']+'</h2>')
        if selected.get('accepted_contract'):
            first_attempt=Path(selected['attempt'])
            attempt=Path(decision.get('selected_attempt') or selected['attempt']);obj=read(attempt/'rewrite_output.json')
            validation=validate(obj,packet,processor.tokenizer)
            assert validation['passed'],('Latest offline contract check failed',sid,validation['errors'])
            dump(attempt/'validation_latest.json',validation)
            original=json.load(gzip.open(str(package/'original_record.json.gz'),'rt'))
            derived=copy.deepcopy(original);derived['target']['reasoning_content']=obj['short_cot']
            assert derived['messages']==original['messages'] and derived['images']==original['images']
            assert {k:v for k,v in derived['target'].items() if k!='reasoning_content'}=={k:v for k,v in original['target'].items() if k!='reasoning_content'}
            assert digest(derived['target']['tool_calls'])==receipt['action_sha256']
            feature,metrics,_=tensor_features(processor,derived)
            old=receipt['eligible_row']
            for key in ['prompt_tokens','prompt_sha256','prompt_ids_sha256','image_hashes','images','action_tokens','body_tokens']:
                assert metrics[key]==old[key],(sid,key)
            labels=feature['batch']['labels'][0];n=metrics['prompt_tokens']
            assert labels[:n-1].eq(-100).all() and labels[-1].item()==-100
            assert int((labels!=-100).sum())==metrics['target_tokens']
            assert metrics['parser_equal'] and metrics['prefix_equal']
            candidate=OUT/('reviewed_candidate_records' if decisions['rows'] else 'candidate_records')/name;candidate.mkdir(parents=True,exist_ok=True)
            with gzip.GzipFile(filename=str(candidate/'record.json.gz'),mode='wb',mtime=0) as f:f.write(json.dumps(derived,ensure_ascii=False).encode())
            dump(candidate/'packing_validation.json',dict(passed=True,prefix_equal=True,action_bytes_equal=True,
                normal_body_equal=True,image_order_hashes_equal=True,parser_equal=True,loss_masks_recomputed=True,
                metrics=metrics,semantic_accepted=decision.get('accepted',False),training_release=False,
                selected_attempt=str(attempt)))
            entry.update(short_cot_tokens=validation['student_cot_tokens'],new_cot_mask_tokens=metrics['cot_tokens'],
                old_target_tokens=old['target_tokens'],new_target_tokens=metrics['target_tokens'],
                warnings=validation['warnings'],content_attempt=selected['content_attempt'],packing_passed=True,
                short_cot=obj['short_cot'],claims=obj['audit_sidecar']['claims'],dropped=obj['audit_sidecar']['dropped_ungrounded_raw_cot'],
                action=packet['current_action'],attempt=str(attempt))
            if decision:
                chunks.append('<h3>Semantic review: '+('ACCEPTED' if decision.get('accepted') else 'PENDING / REJECTED')+'</h3><pre>'+html.escape(json.dumps(decision,ensure_ascii=False,indent=2))+'</pre>')
            if attempt!=first_attempt:
                chunks.append('<details><summary>Immutable first-pass candidate before review</summary><pre>'+html.escape(json.dumps(read(first_attempt/'rewrite_output.json'),ensure_ascii=False,indent=2))+'</pre></details>')
            chunks.extend(['<h3>Qwen short CoT</h3><pre>'+html.escape(obj['short_cot'])+'</pre>',
                '<p>Original supervised CoT tokens: '+str(old['cot_tokens'])+'; new: '+str(metrics['cot_tokens'])+'; packing passed; semantic accepted: '+str(decision.get('accepted',False))+'.</p>',
                '<details><summary>Audit claims and automatic checks</summary><pre>'+html.escape(json.dumps(dict(audit=obj['audit_sidecar'],validation=validation),ensure_ascii=False,indent=2))+'</pre></details>'])
        else:
            entry.update(selection=selected)
            chunks.append('<pre>Not contract-accepted: '+html.escape(json.dumps(selected,ensure_ascii=False))+'</pre>')
        chunks.append('<h3>Decision-before visible images, original order</h3><div class="images">')
        for image in packet['images']:
            target=review/'images'/(image['sha256']+Path(image['path']).suffix)
            if not target.exists():shutil.copy2(image['path'],target)
            assert sha(target)==image['sha256']
            chunks.append('<figure><figcaption>'+html.escape(image['image_id']+' '+str(image.get('label')))+'</figcaption><img src="images/'+target.name+'"></figure>')
        chunks.append('</div>')
        chunks.extend(['<details><summary>Current immutable action</summary><pre>'+html.escape(json.dumps(packet['current_action'],ensure_ascii=False,indent=2))+'</pre></details>',
            '<details><summary>Original Teacher current Raw-CoT</summary><pre>'+html.escape(packet['teacher_current_raw_cot'])+'</pre></details>',
            '<details><summary>Full pre-decision public messages and tool schemas</summary><pre>'+html.escape(json.dumps(dict(messages=packet['student_messages'],tools=packet['student_tools']),ensure_ascii=False,indent=2))+'</pre></details></section>'])
        rows.append(entry)
    chunks.append('<p>Reviewer decisions are stored separately in semantic_review.json. Candidate records are not promoted automatically.</p>')
    (review/'index.html').write_text('\n'.join(chunks))
    dump(OUT/'review_summary.json',dict(rows=rows))
    passed=[x for x in rows if x['contract_passed']]
    metrics=dict(total=11,contract_passed=len(passed),packing_passed=sum(bool(x.get('packing_passed')) for x in rows),
        first_attempt_passed=sum(x.get('content_attempt')==1 for x in passed),
        content_retry_cases=sum(x.get('content_attempt',1)>1 for x in passed),
        requested_model=CONFIG['model'],response_models=dict(Counter(x.get('response_model') for x in cost_calls)),
        total_billed_input_tokens=sum(x.get('input_tokens') or 0 for x in cost_calls),
        total_billed_output_tokens=sum(x.get('output_tokens') or 0 for x in cost_calls),
        total_reported_cached_tokens=sum(x.get('cached_tokens') or 0 for x in cost_calls),
        total_reported_reasoning_tokens=sum(x.get('reasoning_tokens') or 0 for x in cost_calls),
        missing_usage_calls=sum(x.get('input_tokens') is None for x in cost_calls),
        calls=len(cost_calls),request_seconds=summary_stats([x['seconds'] for x in cost_calls]),
        by_route={t:dict(original_cot=summary_stats([x['source_cot_tokens'] for x in passed if x['route']==t]),
            short_cot=summary_stats([x['short_cot_tokens'] for x in passed if x['route']==t])) for t in CONFIG['budgets']},
        semantic_accepted=sum(bool(x['semantic_accepted']) for x in rows),
        semantic_first_pass_accepted=sum(bool(x.get('first_pass_accepted')) for x in decisions['rows']),
        semantic_repair_cases=sum(bool(x.get('repair_requested')) for x in decisions['rows']),
        semantic_review_pending=any(not x['semantic_accepted'] for x in rows),training_started=False,
        monetary_cost=None,cost_note='Gateway reported usage retained; no verified provider monetary tariff/charges available. Do not equate student tokens to billable API cost.')
    metrics['original_cot_mask_tokens']=sum(x['source_cot_tokens'] for x in passed)
    metrics['new_cot_mask_tokens']=sum(x['new_cot_mask_tokens'] for x in passed)
    metrics['cot_token_reduction_fraction']=1-metrics['new_cot_mask_tokens']/metrics['original_cot_mask_tokens']
    metrics['review_revision_calls']=sum(bool(x.get('review_revision')) for x in cost_calls)
    accepted_rows=[x for x in passed if x['semantic_accepted']]
    metrics['accepted_cot_tokens']=dict(original=sum(x['source_cot_tokens'] for x in accepted_rows),
        rewritten=sum(x['new_cot_mask_tokens'] for x in accepted_rows))
    metrics['manual_cot_edits']=sum(bool(x.get('manual_cot_edit')) for x in decisions['rows'])
    metrics['quarantined']=sum(not x['semantic_accepted'] for x in rows)
    if decisions['rows']:
        dump(OUT/'reviewed_index.json',dict(training_release=False,
            rows=[dict(sample_id=x['sample_id'],record=str(OUT/'reviewed_candidate_records'/x['sample_id'].replace(':','_')/'record.json.gz'),
                record_sha256=sha(OUT/'reviewed_candidate_records'/x['sample_id'].replace(':','_')/'record.json.gz')) for x in accepted_rows]))
        dump(OUT/'quarantine_index.json',dict(training_release=False,rows=[x for x in decisions['rows'] if not x['accepted']]))
    v1_calls=[read(p) for p in (OUT.parent/'rewrites').glob('*/attempt_*/metadata.json')]
    metrics['excluded_v1_smoke']=dict(calls=len(v1_calls),input_tokens=sum(x.get('input_tokens') or 0 for x in v1_calls),
        output_tokens=sum(x.get('output_tokens') or 0 for x in v1_calls),
        reasoning_tokens=sum(x.get('reasoning_tokens') or 0 for x in v1_calls),accepted=0)
    dump(OUT/'metrics_summary.json',metrics);dump(OUT/'usage_calls.json',cost_calls)
    # A small movable review/evidence bundle. Full wire requests and SSE remain remote.
    files=[OUT/n for n in ['pilot_manifest.json','rewrite_config.json','rewrite_system.txt','small_batch_results.json','metrics_summary.json','review_summary.json','usage_calls.json']]
    files.extend(p for p in OUT.glob('*review*.json') if p.is_file())
    files.extend(p for p in OUT.glob('*_index.json') if p.is_file())
    for directory in ['review_repairs','review_annotations','reviewed_candidate_records']:
        files.extend(p for p in (OUT/directory).rglob('*') if p.is_file() and p.name not in ['request.json.gz','response.sse'])
    files.extend(p for p in review.rglob('*') if p.is_file())
    for sid in ids:
        name=sid.replace(':','_')
        files.extend(p for p in (OUT/'packages'/name).glob('*') if p.is_file())
        for p in (OUT/'rewrites'/name).rglob('*'):
            if p.is_file() and p.name not in ['request.json.gz','response.sse']:files.append(p)
        files.extend(p for p in (OUT/'candidate_records'/name).rglob('*') if p.is_file())
    archive=OUT/'small_batch_review_bundle.tar.gz'
    with tarfile.open(str(archive),'w:gz') as t:
        for p in sorted(set(files)):t.add(str(p),arcname=str(p.relative_to(OUT)))
    print(json.dumps(dict(cases=len(rows),contract_passed=len(passed),packing_passed=metrics['packing_passed'],
                         review_bundle_bytes=archive.stat().st_size,review_bundle_sha256=sha(archive))))


if __name__=='__main__':main()
