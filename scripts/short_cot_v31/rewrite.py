"""80-item bounded same-Qwen run; raw/effective/schema-review states stay separate."""
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from common import ROOT,OUT,MODEL,CONFIG,SYSTEM,dump,read,sha,digest
from validate import strict_json,validate,narrow_cleanup

sys.path.insert(0,str(ROOT))
from v2s_integration.agent.api_transport import invoke

def payload(packet,feedback=None):
    parts=[dict(type='text',text=(OUT/'packages'/packet['sample_id'].replace(':','_')/'api_text.txt').read_text())]
    for image in packet['images']:
        assert sha(image['path'])==image['sha256']
        raw=Path(image['path']).read_bytes();mime='image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg'
        parts.extend([dict(type='text',text='Attached '+image['image_id']+'; role='+str(image.get('label'))),
            dict(type='image_url',image_url=dict(url='data:'+mime+';base64,'+base64.b64encode(raw).decode(),detail='high'))])
    if feedback:parts.append(dict(type='text',text='Previous candidate failed contract checks. Use the SAME packet only; no new task evidence. Issues: '+json.dumps(feedback)))
    return dict(model=CONFIG['model'],messages=[dict(role='system',content=SYSTEM),dict(role='user',content=parts)],
        response_format=CONFIG['response_format'],max_tokens=8192,stream=True,stream_options=dict(include_usage=True),
        temperature=.2,top_p=.95,enable_thinking=True,thinking_budget=2048,preserve_thinking=True)

def check_response(call,message,packet,tokenizer):
    (call/'native_reasoning.txt').write_text(message.get('reasoning_content') or message.get('reasoning') or '')
    (call/'content.txt').write_text(message.get('content') or '')
    try:
        obj=strict_json(message.get('content') or '');raw=validate(obj,packet,tokenizer)
        dump(call/'rewrite_output_raw.json',obj)
        cleaned,changes=narrow_cleanup(obj)
        result=validate(cleaned,packet,tokenizer)
        assert cleaned.get('short_cot')==obj.get('short_cot')
        dump(call/'rewrite_output.json',cleaned)
        if changes:dump(call/'local_cleanup.json',dict(whitelist=CONFIG['null_cleanup_whitelist'],changes=changes,
            original_sha256=digest(obj),effective_sha256=digest(cleaned),short_cot_changed=False,
            raw_validation=raw,effective_validation=result))
    except Exception as exc:
        raw=result=dict(passed=False,status='invalid_json_or_schema',errors=[type(exc).__name__+':'+str(exc)[:220]],warnings=[])
        changes=[]
    dump(call/'validation_raw.json',raw);dump(call/'validation.json',result)
    return raw,result,changes

def one(sid,tokenizer,key):
    packet=read(OUT/'packages'/sid.replace(':','_')/'step_context_pack.json')
    identity=digest(dict(sample_id=sid,packet=digest(packet),config=CONFIG))
    target=OUT/'rewrites'/sid.replace(':','_');receipt=target/'selection.json'
    if receipt.exists():
        old=read(receipt);assert old['idempotency_key']==identity;return old
    feedback=None;calls=[]
    for content in range(1,CONFIG['content_retries']+2):
        for network in range(1,CONFIG['network_retries']+2):
            call=target/('attempt_%02d_network_%02d'%(content,network))
            if (call/'validation.json').exists():
                raw=read(call/'validation_raw.json');result=read(call/'validation.json')
                changes=read(call/'local_cleanup.json')['changes'] if (call/'local_cleanup.json').exists() else []
            elif call.exists():
                calls.append(str(call));continue  # Partial calls consume the network allowance.
            else:
                try:
                    message,metadata=invoke(CONFIG['base_url'],key,payload(packet,feedback),call,timeout=900)
                except Exception as exc:
                    dump(call/'network_failure.json',dict(error_type=type(exc).__name__,message=str(exc)[:250]))
                    calls.append(str(call));continue
                raw,result,changes=check_response(call,message,packet,tokenizer)
                dump(call/'request_receipt.json',dict(sample_id=sid,idempotency_key=identity,config_sha256=digest(CONFIG),
                    packet_sha256=digest(packet),image_order=[dict(image_id=x['image_id'],sha256=x['sha256'],size=x['size']) for x in packet['images']],
                    response_content_only_parsed=True,usage=metadata,thinking_budget=2048))
            calls.append(str(call))
            if result.get('passed') or result.get('schema_valid_review_flag'):
                review=result.get('schema_valid_review_flag',False)
                choice=dict(sample_id=sid,idempotency_key=identity,attempt=str(call),calls=calls,
                    accepted_contract=bool(result.get('passed')),model_requested_review=review,
                    raw_format_valid=bool(raw.get('passed') or raw.get('schema_valid_review_flag')),
                    effective_format_valid=True,local_cleanup=bool(changes),content_attempt=content,network_attempt=network,
                    semantic_accepted=False,training_release=False)
                dump(receipt,choice);return choice
            feedback=result.get('errors') or [result.get('status')]
            break
        else:
            failure=dict(sample_id=sid,idempotency_key=identity,accepted_contract=False,reason='network_exhausted',calls=calls)
            dump(receipt,failure);return failure
    failure=dict(sample_id=sid,idempotency_key=identity,accepted_contract=False,reason='content_retries_exhausted',calls=calls)
    dump(receipt,failure);return failure

def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    manifest=read(OUT/'pilot_manifest.json');assert manifest['config_sha256']==digest(CONFIG)
    assert manifest['main_count']==76 and manifest['extra_count']<=4
    for name,h in manifest['source_files'].items():assert sha(Path(__file__).with_name(name))==h,(name,'Frozen source changed')
    lock=(OUT/'rewrite.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    source=read(ROOT/'artifacts/indoor_qwen_200rollout_20261121/config.json')
    assert source['model']==CONFIG['model'] and source['base_url']==CONFIG['base_url']
    key=Path(source['key_file']).read_text().strip()
    started=time.monotonic();results=[]
    def status(stage):
        value=dict(stage=stage,total=manifest['total'],finished=len(results),
            ok_contract=sum(bool(x.get('accepted_contract')) for x in results),
            model_requested_review=sum(bool(x.get('model_requested_review')) for x in results),
            failures=sum(not x.get('effective_format_valid') for x in results),
            local_cleanup_cases=sum(bool(x.get('local_cleanup')) for x in results),seconds=time.monotonic()-started)
        dump(OUT/'rewrite_status.json',value);return value
    status('running')
    with ThreadPoolExecutor(max_workers=2) as pool:
        fs={pool.submit(one,r['sample_id'],tokenizer,key):r['sample_id'] for r in manifest['rows']}
        for f in as_completed(fs):
            try:result=f.result()
            except Exception as exc:result=dict(sample_id=fs[f],accepted_contract=False,reason=type(exc).__name__,error=str(exc)[:180])
            results.append(result);status('running')
    dump(OUT/'rewrite_results.json',dict(rows=sorted(results,key=lambda x:x['sample_id']),seconds=time.monotonic()-started,
        semantic_review_pending=True,training_started=False,low_budget_experiment=False))
    print(json.dumps(status('complete')))

if __name__=='__main__':main()
