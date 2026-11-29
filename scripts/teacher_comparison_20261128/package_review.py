"""Portable review bundle: images, native reasoning, receipts, final blend, metrics."""
from pathlib import Path
import hashlib,json,tarfile,time
ROOT=Path('/data/zgw/teacher_comparison_20261128')
files=[]
for name in ['index.html','paired_metrics.json','paired_metrics.csv','protocol.json','frozen_tasks.json','capability_results.json','ds_thinking_probe.json','ds_nonstream_probe.json','batch_status.json','compact_status.json','source_render_audit.json','source_binding_audit.json','engineering_usage.json','historical_qwen_sources.json','provider_transport_addendum.json','qwen_scene001_transport_recovery.json','qwen_transport_transition_gate.json']:
    p=ROOT/name
    if p.exists():files.append((p,name))
for p in (ROOT/'comparison').glob('**/*'):
    if p.is_file() and p.suffix in ['.jpg','.png','.json','.txt']:files.append((p,str(p.relative_to(ROOT))))
for p in (ROOT/'code').glob('*.py'):files.append((p,str(p.relative_to(ROOT))))
for label in ['ds','qwen']:
    for p in ([Path(x['status_path']) for x in json.loads((ROOT/'historical_qwen_sources.json').read_text()).values()] if label=='qwen' and (ROOT/'historical_qwen_sources.json').exists() else (ROOT/label/'runs').glob('*/status.json')):
        s=json.loads(p.read_text());sid=p.parent.name
        files.append((p,f'run_receipts/{label}/{sid}/status.json'))
        if s.get('phase')=='terminal' and s.get('episode'):
            blend=Path(s['episode'])/'scene.blend'
            if blend.exists():files.append((blend,f'final_blends/{label}/{sid}.blend'))
summary=[]
for pre_name in ['protocol_preliminary_16step','protocol_preliminary_sse_reasoning_missing']:
    pre=ROOT/pre_name
    for label in ['ds','qwen']:
        for p in (pre/label/'runs').glob('*/status.json'):
            s=json.loads(p.read_text());rs=s.get('records',[])
            if rs:summary.append(dict(preliminary=pre_name,model=label,id=s['id'],decisions=len(rs),input_tokens=sum(x.get('input_tokens') or 0 for x in rs),output_tokens=sum(x.get('output_tokens') or 0 for x in rs),api_seconds=sum(x.get('seconds') or 0 for x in rs),termination=s.get('termination_reason'),excluded_from_comparison=True))
    if (pre/'invalidation_receipt.json').exists():files.append((pre/'invalidation_receipt.json',pre_name+'/invalidation_receipt.json'))
(ROOT/'preliminary_usage.json').write_text(json.dumps(summary,indent=2)+'\n');files.append((ROOT/'preliminary_usage.json','preliminary_usage.json'))
dest=ROOT/'review_bundle.tar.gz'
with tarfile.open(dest,'w:gz') as archive:
    for p,name in files:archive.add(p,arcname=name)
receipt=dict(path=str(dest),bytes=dest.stat().st_size,files=len(files),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),at=time.time(),raw_requests_responses_retained_remotely=True,credentials_in_bundle=False)
(ROOT/'review_bundle_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
