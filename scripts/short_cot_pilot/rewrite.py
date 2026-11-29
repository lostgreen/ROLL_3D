"""Bounded Qwen same-source multimodal calls; no tools, no training, no GPU."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import json
import os
from pathlib import Path
import sys
import time

from common import ROOT, DATA, OUT, MODEL, CONFIG, SYSTEM, dump, read, sha, digest
from validate import strict_json, validate

sys.path.insert(0,str(ROOT))
from v2s_integration.agent.api_transport import invoke


def payload_for(packet,feedback=None):
    folder=OUT/'packages'/packet['sample_id'].replace(':','_')
    text=(folder/'api_text.txt').read_text()
    parts=[dict(type='text',text=text)]
    for image in packet['images']:
        assert sha(image['path'])==image['sha256']
        raw=Path(image['path']).read_bytes()
        mime='image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg'
        parts.extend([dict(type='text',text='Attached '+image['image_id']+'; role='+str(image.get('label'))),
            dict(type='image_url',image_url=dict(url='data:'+mime+';base64,'+base64.b64encode(raw).decode(),detail='high'))])
    if feedback:
        parts.append(dict(type='text',text='Prior candidate failed contract checks. Rewrite from the SAME evidence; no new facts are supplied. Issues: '+json.dumps(feedback)))
    return dict(model=CONFIG['model'],messages=[dict(role='system',content=SYSTEM),dict(role='user',content=parts)],
        response_format=CONFIG['response_format'],max_tokens=CONFIG['max_tokens'],stream=True,
        stream_options=dict(include_usage=True),temperature=CONFIG['temperature'],top_p=CONFIG['top_p'],
        enable_thinking=CONFIG['enable_thinking'],thinking_budget=CONFIG['thinking_budget'],
        preserve_thinking=CONFIG['preserve_thinking'])


def rewrite_one(sid,tokenizer,key):
    folder=OUT/'packages'/sid.replace(':','_');packet=read(folder/'step_context_pack.json')
    assert packet['route_status']=='routed',('Route review required',sid)
    identity=digest(dict(sample_id=sid,packet=digest(packet),config=CONFIG))
    target=OUT/'rewrites'/sid.replace(':','_');target.mkdir(parents=True,exist_ok=True)
    receipt=target/'selection.json'
    if receipt.exists():
        chosen=read(receipt);assert chosen['idempotency_key']==identity
        return dict(sample_id=sid,reused=True,**chosen)
    feedback=None;attempts=[]
    for retry in range(CONFIG['content_retries']+1):
        for network in range(CONFIG['network_retries']+1):
            call=target/('attempt_%02d_network_%02d'%(retry+1,network+1))
            if (call/'validation.json').exists():
                result=read(call/'validation.json');attempts.append(str(call))
                if result.get('passed'):
                    choice=dict(sample_id=sid,accepted_contract=True,semantic_accepted=False,
                        idempotency_key=identity,attempt=str(call),content_attempt=retry+1,
                        config_sha256=digest(CONFIG),packet_sha256=digest(packet))
                    dump(receipt,choice);return choice
                feedback=result.get('errors') or [result.get('reason','needs_review')];break
            if call.exists():
                # Previous network interruption is retained and consumes one network attempt.
                continue
            payload=payload_for(packet,feedback)
            try:
                message,usage=invoke(CONFIG['base_url'],key,payload,call,timeout=900)
            except Exception as exc:
                dump(call/'network_failure.json',dict(error_type=type(exc).__name__,
                    message=str(exc)[:350],content_attempt=retry+1,network_attempt=network+1))
                attempts.append(str(call))
                if network==CONFIG['network_retries']:
                    failure=dict(sample_id=sid,accepted_contract=False,semantic_accepted=False,
                        idempotency_key=identity,reason='network_retries_exhausted',attempts=attempts)
                    dump(receipt,failure);return failure
                time.sleep(2);continue
            attempts.append(str(call))
            native=message.get('reasoning_content') or message.get('reasoning') or ''
            (call/'native_reasoning.txt').write_text(native)
            (call/'content.txt').write_text(message.get('content') or '')
            try:
                obj=strict_json(message.get('content') or '')
                result=validate(obj,packet,tokenizer)
                dump(call/'rewrite_output.json',obj)
                if isinstance(obj,dict) and isinstance(obj.get('audit_sidecar'),dict):dump(call/'audit_sidecar.json',obj['audit_sidecar'])
            except Exception as exc:
                result=dict(passed=False,status='invalid_json_or_schema',errors=[type(exc).__name__+':'+str(exc)[:180]],warnings=[])
            dump(call/'validation.json',result)
            dump(call/'request_receipt.json',dict(sample_id=sid,idempotency_key=identity,config_sha256=digest(CONFIG),
                packet_sha256=digest(packet),image_order=[{k:x[k] for k in ['image_id','sha256','size','label']} for x in packet['images']],
                source_and_response_model=read(call/'response.json').get('model'),
                json_mode='provider json_object + strict local schema (not provider json_schema guarantee)',
                native_reasoning_chars=len(native),content_chars=len(message.get('content') or ''),
                response_content_only_parsed=True,usage=usage))
            if result.get('passed'):
                choice=dict(sample_id=sid,accepted_contract=True,semantic_accepted=False,idempotency_key=identity,
                    attempt=str(call),content_attempt=retry+1,config_sha256=digest(CONFIG),packet_sha256=digest(packet))
                dump(receipt,choice);return choice
            if result.get('status')=='needs_human_review':
                failure=dict(sample_id=sid,accepted_contract=False,semantic_accepted=False,idempotency_key=identity,
                    reason='model_requested_review',attempt=str(call),attempts=attempts)
                dump(receipt,failure);return failure
            feedback=result.get('errors',[])
            break
    failure=dict(sample_id=sid,accepted_contract=False,semantic_accepted=False,idempotency_key=identity,
                 reason='content_retries_exhausted',attempts=attempts)
    dump(receipt,failure);return failure


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--ids');args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    manifest=read(OUT/'pilot_manifest.json');assert manifest['config_sha256']==digest(CONFIG)
    ids=args.ids.split(',') if args.ids else manifest['small_batch']['ids']
    assert set(ids)<=set(manifest['small_batch']['ids']),'Only frozen small batch authorized by this entrypoint'
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
    # The key is read only for Authorization; never stored in artifacts or command text.
    source=read(ROOT/'artifacts/indoor_qwen_200rollout_20261121/config.json')
    assert source['model']==CONFIG['model'] and source['base_url']==CONFIG['base_url']
    key=Path(source['key_file']).read_text().strip()
    started=time.monotonic();results=[]
    with ThreadPoolExecutor(max_workers=CONFIG['concurrency']) as pool:
        futures={pool.submit(rewrite_one,sid,tokenizer,key):sid for sid in ids}
        for future in as_completed(futures):
            try:row=future.result()
            except Exception as exc:row=dict(sample_id=futures[future],accepted_contract=False,reason=type(exc).__name__,message=str(exc)[:180])
            results.append(row)
            dump(OUT/'small_batch_status.json',dict(stage='running',requested=len(ids),finished=len(results),
                contract_passed=sum(x.get('accepted_contract',False) for x in results),latest=row['sample_id'],seconds=time.monotonic()-started))
    dump(OUT/'small_batch_results.json',dict(config_sha256=digest(CONFIG),rows=sorted(results,key=lambda x:x['sample_id']),
         seconds=time.monotonic()-started,semantic_review_pending=True,full_76_rewrite_started=False,training_started=False))
    dump(OUT/'small_batch_status.json',dict(stage='complete',requested=len(ids),finished=len(results),
        contract_passed=sum(x.get('accepted_contract',False) for x in results),seconds=time.monotonic()-started))
    print(json.dumps(read(OUT/'small_batch_status.json')))


if __name__=='__main__':main()
