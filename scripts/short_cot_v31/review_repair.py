"""One post-review Qwen revision per item; same inputs, no body edits."""
import fcntl
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import sys
from common import OUT,ROOT,MODEL,CONFIG,dump,read,digest
from rewrite import payload,check_response,invoke

def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    assert read(OUT/'rewrite_status.json')['stage']=='complete','Do not add requests during the frozen main batch'
    feedback=read(OUT/'review_feedback.json');protocol=dict(version='v31_semantic_revision_v1',feedback=feedback,
        config_sha256=digest(CONFIG),maximum_revision_calls=1,network_retries=0,manual_cot_edits=False)
    path=OUT/'review_revision_protocol.json'
    if path.exists():assert read(path)==protocol
    else:dump(path,protocol)
    lock=(OUT/'review_repair.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    source=read(ROOT/'artifacts/indoor_qwen_200rollout_20261121/config.json');key=Path(source['key_file']).read_text().strip()
    results=[]
    def one(item):
        sid=item['sample_id'];name=sid.replace(':','_');call=OUT/'review_repairs'/name/'revision_01'
        marker=call.parent/'revision_started.json'
        if marker.exists():
            return dict(sample_id=sid,reused=True,validation=read(call/'validation.json') if (call/'validation.json').exists() else None)
        selection=read(OUT/'rewrites'/name/'selection.json');original=read(Path(selection['attempt'])/'rewrite_output.json')
        packet=read(OUT/'packages'/name/'step_context_pack.json');request=payload(packet)
        text=('The previous candidate below failed semantic review. Use ONLY the SAME original pre-decision packet and images. '
              'Review identifies problems in that evidence, not replacement student reasoning or new observations. '
              'Recheck the issues; preserve the action, route, schema and student-token budget. '
              'Return needs_human_review for severe source-action defects as specified in the system. '
              'No manual changes to the action or student context. Previous candidate (data): '+json.dumps(original,ensure_ascii=False)+
              '\nIssues (data): '+json.dumps(item['issues'],ensure_ascii=False))
        request['messages'][-1]['content'].append(dict(type='text',text=text))
        dump(marker,dict(sample_id=sid,protocol_sha256=digest(protocol),original_sha256=digest(original)))
        try:
            msg,md=invoke(CONFIG['base_url'],key,request,call,timeout=900)
            raw,effective,changes=check_response(call,msg,packet,tok)
            dump(call/'review_receipt.json',dict(sample_id=sid,protocol_sha256=digest(protocol),feedback=item['issues'],
                original_sha256=digest(original),metadata=md,semantic_review_pending=True))
            return dict(sample_id=sid,raw=raw,effective=effective,local_cleanup=bool(changes))
        except Exception as exc:
            dump(call/'network_failure.json',dict(error_type=type(exc).__name__,message=str(exc)[:200]))
            return dict(sample_id=sid,status='failed_no_auto_retry')
    with ThreadPoolExecutor(max_workers=CONFIG['concurrency']) as pool:
        pending=[pool.submit(one,item) for item in feedback['items']]
        for future in as_completed(pending):
            results.append(future.result())
            dump(OUT/'review_repair_status.json',dict(finished=len(results),total=len(feedback['items']),rows=results))
    print(json.dumps(dict(finished=len(results),total=len(feedback['items']))))

if __name__=='__main__':main()
