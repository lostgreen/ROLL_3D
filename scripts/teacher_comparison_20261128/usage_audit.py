"""Count distinct HTTP attempt artifacts by purpose; never print bodies or secrets."""
from pathlib import Path
import json,tarfile
ROOT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
groups={}
for model in ['ds','qwen']:
    groups['current_DS_primary' if model=='ds' else 'extra_old_Qwen_not_primary']=(ROOT/model/'runs','*/decision_*/attempt_*/metadata.json','*/decision_*/attempt_*/failure.json')
    for name in ['protocol_preliminary_16step','protocol_preliminary_sse_reasoning_missing']:
        groups[name+'_'+model]=(ROOT/name/model/'runs','*/decision_*/attempt_*/metadata.json','*/decision_*/attempt_*/failure.json')
for label in ['ds','ds_enable','qwen']:
    groups['capability_'+label]=(ROOT/'capability'/label,'call_*/metadata.json','call_*/failure.json')
groups['old_Qwen_nonstream_failures']=(ROOT/'transport_failures/qwen_scene001_nonstream','decision_*/attempt_*/metadata.json','decision_*/attempt_*/failure.json')
rows=[]
for name,(base,success_glob,failure_glob) in groups.items():
    success=[read(p) for p in base.glob(success_glob)];failures=[read(p) for p in base.glob(failure_glob)];gates=[x for x in failures if x.get('type')=='LocalTransportTransitionGate'];real=[x for x in failures if x not in gates]
    rows.append(dict(purpose=name,successful_HTTP=len(success),failed_HTTP_usage_unknown=len(real),local_gates_zero_HTTP=len(gates),input_tokens=sum(x.get('input_tokens') or 0 for x in success),cached_tokens=sum(x.get('cached_tokens') or 0 for x in success),output_tokens=sum(x.get('output_tokens') or 0 for x in success),api_seconds=sum(x.get('seconds') or 0 for x in success),failed_seconds=sum(x.get('seconds') or 0 for x in real)))
x=read(ROOT/'ds_nonstream_probe.json');usage=x.get('usage') or {};rows.append(dict(purpose='capability_ds_nonstream',successful_HTTP=int(x.get('http_status')==200),failed_HTTP_usage_unknown=int(x.get('http_status')!=200),local_gates_zero_HTTP=0,input_tokens=usage.get('prompt_tokens'),output_tokens=usage.get('completion_tokens'),api_seconds=x.get('seconds')))
dest=ROOT/'engineering_usage.json';dest.write_text(json.dumps(dict(rows=rows,prices_unverified=True,extra_old_Qwen_excluded_from_quality=True,external_three_tasks_separate=True),indent=2)+'\n')
bundle=ROOT/'accounting_receipts.tar.gz'
with tarfile.open(bundle,'w:gz') as t:
    for name in ['engineering_usage.json','source_binding_audit.json']:t.add(ROOT/name,arcname=name)
print(json.dumps({'rows':len(rows),'success_HTTP':sum(x['successful_HTTP'] for x in rows),'unknown_usage_HTTP':sum(x['failed_HTTP_usage_unknown'] for x in rows),'zero_HTTP_gates':sum(x['local_gates_zero_HTTP'] for x in rows),'output':str(dest)}))
