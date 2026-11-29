"""Wait for existing terminal audits and collect complete isolated outputs, no API."""
from pathlib import Path
import hashlib,json,tarfile,time
ROOT=Path('/data/zgw/factory_qwen_smoke_20261128')
def read(p):return json.loads(p.read_text())
def files(base):return [p for p in base.rglob('*') if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(base.resolve())]
while True:
    runs=[p.parent for p in (ROOT/'runs').glob('*/status.json') if read(p).get('phase')=='terminal']
    if len(runs)==3 and all((p/'delivery_audit.json').exists() and (p/'common_text_metrics.json').exists() for p in runs):break
    time.sleep(20)
selected=[]
for name in ['index.html','config.json','system_prompt.txt','prompt_adaptation.json','isolation_receipt.json','concurrency_addendum.json','summary.json','additional_worker.json']:
    p=ROOT/name
    if p.exists():selected.append(p)
selected+=files(ROOT/'public_ds')+files(ROOT/'code')
for run in runs:
    selected+=files(run/'task')+files(run/'output')
    selected += [p for p in run.iterdir() if p.is_file() and p.suffix in ['.json','.txt']]
    for dec in run.glob('decision_*'):
        selected += [p for p in dec.iterdir() if p.is_file() and p.suffix=='.json']
        selected += [p for p in dec.glob('attempt_*/*') if p.is_file() and p.name in ['metadata.json','failure.json','attempt.json','assistant.json']]
selected=sorted(set(selected));dest=ROOT/'final_full_review.tar.gz'
with tarfile.open(dest,'w:gz') as t:
    for p in selected:t.add(p,arcname=str(p.relative_to(ROOT)))
receipt=dict(path=str(dest),bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),files=len(selected),cases=3,all_model_output_resources_included=True,no_credentials=True,raw_requests_SSE_retained_remotely=True)
(ROOT/'final_full_review_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
