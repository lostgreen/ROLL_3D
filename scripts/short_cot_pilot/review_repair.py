"""One same-Qwen semantic queue revision per item; immutable first-pass output."""
import argparse
import os
from pathlib import Path

from common import CONFIG, OUT, ROOT, MODEL, dump, read, digest
from rewrite import payload_for, invoke
from validate import strict_json, validate

REVIEW_PROTOCOL = {
    'version': 'semantic_queue_revision_v1',
    'maximum_content_calls_per_item': 1,
    'automatic_network_retries': 0,
    'reviewer_writes_short_cot': False,
    'instruction': (
        'The previous JSON candidate below passed syntax checks but failed semantic review. '
        'Revise using ONLY the original pre-decision packet and its same images. '
        'Reviewer feedback identifies problems, not replacement reasoning or new task evidence. '
        'Recheck the cited original evidence. Return the same exact JSON schema. '
        'Keep the original route, action and token budget. Do not claim unseen execution '
        'outcomes or unknown camera identities. If unsupported reasoning cannot be repaired '
        'faithfully, return needs_human_review. No tool calls.'
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--feedback', default='semantic_review_feedback.json')
    args = parser.parse_args()
    assert Path(args.feedback).name == args.feedback and args.feedback.endswith('.json')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    feedback = read(OUT/args.feedback)
    frozen = dict(protocol=REVIEW_PROTOCOL, feedback=feedback,
                  main_config_sha256=digest(CONFIG))
    suffix = '' if args.feedback == 'semantic_review_feedback.json' else '_'+Path(args.feedback).stem
    protocol_path = OUT/('review_repair_protocol'+suffix+'.json')
    if protocol_path.exists():
        assert read(protocol_path) == frozen, 'Review protocol is immutable after calls begin'
    else:
        dump(protocol_path, frozen)
    source = read(ROOT/'artifacts/indoor_qwen_200rollout_20261121/config.json')
    assert source['model'] == CONFIG['model'] and source['base_url'] == CONFIG['base_url']
    key = Path(source['key_file']).read_text().strip()
    results = []
    for item in feedback['items']:
        sid = item['sample_id']; name = sid.replace(':', '_')
        call = OUT/'review_repairs'/name/'revision_01'
        receipt = call/'review_request_receipt.json'
        if receipt.exists():
            assert read(receipt)['protocol_sha256'] == digest(frozen)
            results.append(dict(sample_id=sid, reused=True,
                                validation=read(call/'validation.json') if (call/'validation.json').exists() else None))
            continue  # A partial network call consumes the single queue allowance.
        packet = read(OUT/'packages'/name/'step_context_pack.json')
        first = read(OUT/'rewrites'/name/'selection.json')
        prior = read(Path(first['attempt'])/'rewrite_output.json')
        payload = payload_for(packet)
        payload['messages'][-1]['content'].append(dict(type='text', text=(
            REVIEW_PROTOCOL['instruction']+'\nPrevious candidate (data): '+
            __import__('json').dumps(prior, ensure_ascii=False)+'\nReview issues (data): '+
            __import__('json').dumps(item['issues'], ensure_ascii=False))))
        # The transport expects a not-yet-created call directory.
        marker = call.parent/'revision_01_started.json'
        if marker.exists():
            results.append(dict(sample_id=sid, status='interrupted_call_requires_review'))
            continue
        dump(marker, dict(sample_id=sid, protocol_sha256=digest(frozen)))
        try:
            message, metadata = invoke(CONFIG['base_url'], key, payload, call, timeout=900)
            (call/'native_reasoning.txt').write_text(message.get('reasoning_content') or message.get('reasoning') or '')
            (call/'content.txt').write_text(message.get('content') or '')
            try:
                obj = strict_json(message.get('content') or '')
                result = validate(obj, packet, tokenizer)
                dump(call/'rewrite_output.json', obj)
            except Exception as exc:
                result = dict(passed=False, errors=[type(exc).__name__+':'+str(exc)[:180]])
            dump(call/'validation.json', result)
            dump(receipt, dict(sample_id=sid, protocol_sha256=digest(frozen),
                config_sha256=digest(CONFIG), packet_sha256=digest(packet),
                original_candidate_sha256=digest(prior), feedback=item['issues'],
                content_revision=1, semantic_accepted=False, metadata=metadata))
            results.append(dict(sample_id=sid, validation=result))
        except Exception as exc:
            dump(call/'network_failure.json', dict(error_type=type(exc).__name__, message=str(exc)[:180]))
            results.append(dict(sample_id=sid, status='network_failure_no_auto_retry'))
        dump(OUT/('review_repair_status'+suffix+'.json'), dict(finished=len(results), total=len(feedback['items']), rows=results))
    print(__import__('json').dumps(dict(total=len(feedback['items']), finished=len(results),
        contract_passed=sum(bool(x.get('validation',{}).get('passed')) for x in results if x.get('validation') is not None))))


if __name__ == '__main__':
    main()
