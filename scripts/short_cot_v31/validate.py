"""Closed schema plus catalog leakage gate and one narrow metadata cleanup."""
import copy
import re
from base_validate import strict_json,span_locations,numerical_mentions,validate as base_validate

def private_aliases(text,packet):
    if not isinstance(text,str):return []
    hits=set()
    for entry in packet.get('evidence_catalog',[]):
        key=entry['id']
        if re.search(r'(?<![\w:])'+re.escape(key)+r'(?![\w:])',text):hits.add(key)
    hits.update(m.group() for m in re.finditer(
        r'(?<![\w:])(?:image:\d+|msg:\d+|state:current|action:(?:current|L\d+)|tools:public|raw_cot:current)(?![\w:])',text))
    return sorted(hits)

def validate(obj,packet,tokenizer):
    result=base_validate(obj,packet,tokenizer)
    if isinstance(obj,dict):
        aliases=private_aliases(obj.get('short_cot'),packet)
        result['private_aliases']=aliases
        if aliases:
            result['errors'].append('private_catalog_keys_in_student_cot:'+','.join(aliases))
            result.update(passed=False,status='contract_failed')
    result['schema_valid_review_flag']=bool(isinstance(obj,dict) and obj.get('status')=='needs_human_review'
        and result.get('status')=='needs_human_review' and not result.get('errors'))
    return result

def narrow_cleanup(obj):
    result=copy.deepcopy(obj);changes=[]
    if not isinstance(result,dict):return result,changes
    side=result.get('audit_sidecar')
    if not isinstance(side,dict) or not isinstance(side.get('claims'),list):return result,changes
    for i,c in enumerate(side['claims']):
        if isinstance(c,dict) and 'derivation_note' in c and c['derivation_note'] is None:
            del c['derivation_note'];changes.append('audit_sidecar.claims[%d].derivation_note:null'%i)
    return result,changes
