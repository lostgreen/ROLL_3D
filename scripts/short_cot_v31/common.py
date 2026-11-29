"""Versioned v3.1 CPU/API experiment; never imports the H800 runtime."""
import hashlib
import json
from pathlib import Path

ROOT=Path('/m2v_intern/xuboshen/zgw/ROLL')
DATA=ROOT/'artifacts/raw_cot_sft_preflight_20261121'
BASE=ROOT/'artifacts/raw_cot_short_plan_pilot_20261123'
OUT=BASE/'prompt_v31'
MODEL=Path('/m2v_intern/xuboshen/models/Qwen3.5-9B')
VERSION='short_cot_rewrite_v1'
BUDGETS={'A':600,'B':350,'C':250,'D1':100,'D2':150}
PROMPT=ROOT/'artifacts/raw_cot_short_plan_design_20261123/review_v31_20261124/system_prompt_v31_draft.txt'
PROMPT_HASH='c4a354be2a8fb7a908f60a5331c1fa19792b734a19dde483bd5a29247b1a9120'
SYSTEM=Path(__file__).with_name('system_prompt.txt').read_text()
assert hashlib.sha256(SYSTEM.encode()).hexdigest()==PROMPT_HASH
CONFIG=dict(protocol_version=VERSION,prompt_version='short_cot_prompt_v31',model='qwen3.8-max@alibaba_bailian',
    base_url='http://klink.internal',source_provider='alibaba_bailian',response_format={'type':'json_object'},
    max_tokens=8192,enable_thinking=True,thinking_budget=2048,preserve_thinking=True,
    temperature=.2,top_p=.95,content_retries=2,network_retries=2,queue_revision_budget=1,
    concurrency=2,budgets=BUDGETS,system_sha256=PROMPT_HASH,service_revision=None,
    private_id_gate='all actual catalog keys + known private namespaces; short_cot only',
    null_cleanup_whitelist=['audit_sidecar.claims[*].derivation_note:null'],
    machine='A800/100004879',low_budget_experiment=False)

def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def cpu_processor():
    import os,sys
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path[:0]=[str(ROOT),str(DATA/'source_context_v2')]
    from pack_raw_cot import setup,tensor_features
    return setup(DATA/'runtime_context_v2','raw_cot_context_v2'),tensor_features
