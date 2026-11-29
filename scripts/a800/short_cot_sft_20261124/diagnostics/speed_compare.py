"""Read-only CPU aggregation of archived H800 and current A800 timings."""
import json,statistics,hashlib,time,os
from pathlib import Path
ROOT=Path('/data/zgw/short_cot_sft_20261124')
OLD=Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/raw_cot_sft_preflight_20261121')

def read(p):return json.loads(p.read_text())
def lines(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def mean(rr,key):return statistics.mean(x[key] for x in rr) if rr and key in rr[0] else None

def compact(rr):
    rr=[r for r in rr if r['actual_effective_batch']==32]
    if not rr:return {}
    wall=sum(x['wall_seconds'] for x in rr)
    return dict(updates=len(rr),mean_wall=mean(rr,'wall_seconds'),median_wall=statistics.median(x['wall_seconds'] for x in rr),
        mean_collate=mean(rr,'collate_seconds'),mean_rpc=mean(rr,'rpc_seconds'),
        mean_input=mean(rr,'actual_input_tokens'),mean_target=mean(rr,'supervised_tokens'),
        maxlen_mean=mean(rr,'padded_length'),input_per_second=sum(x['actual_input_tokens'] for x in rr)/wall,
        mean_ga=mean(rr,'ga_steps_per_rank'))

h={}
for name in ['raw_cot_r64_context_v2_3ep_001','raw_cot_r64_context_v2_3ep_resume103_001']:
    for x in lines(OLD/'runs'/name/'metrics.jsonl'):h[x['global_step']]=x
h=[h[k] for k in sorted(h)]
chain=read(ROOT/'chain_status.json');current=Path(chain['run']);a=lines(current/'metrics.jsonl')
maxstep=a[-1]['global_step']
h_early=[r for r in h if 3<=r['global_step']<=maxstep]
a_early=[r for r in a if 3<=r['global_step']<=maxstep]
ids=list({sid for r in a_early for sid in r['sample_ids']})
h_index=lines(OLD/'all_body_clean_context_v2/lengths.jsonl')
a_index=lines(ROOT/'train_data/lengths.jsonl')
hmap={x['sample_id']:x for x in h_index};amap={x['sample_id']:x for x in a_index}
common=[sid for sid in ids if sid in hmap and sid in amap]
paired={}
for key in ['total_tokens','prompt_tokens','target_tokens','cot_tokens','action_tokens']:
    if common and key in hmap[common[0]] and key in amap[common[0]]:
        paired[key]=dict(h800_mean=statistics.mean(hmap[s][key] for s in common),
                        a800_mean=statistics.mean(amap[s][key] for s in common))
actual=read(current/'resolved_roll_config.json')
hroot=OLD/'runs/raw_cot_r64_context_v2_3ep_resume103_001'
report=dict(at=time.time(),active_attempt=str(current),latest_step=maxstep,
    h800_early=compact(h_early),a800_early=compact(a_early),a800_last5=compact(a[-5:]),
    h800_all_full=compact(h),paired_sample_count=len(common),paired_lengths=paired,
    h800_versions=read(OLD/'runs/raw_cot_r64_context_v2_3ep_001/kernel_audit_rank_0.json')['versions'],
    a800_versions=read(current/'kernel_audit_rank_0.json')['versions'],
    a800_determinism=read(current/'determinism_rank_0.json'),
    h800_determinism=read(hroot/'determinism_rank_0.json') if (hroot/'determinism_rank_0.json').exists() else None,
    h800_steps=[dict(step=r['global_step'],wall=r['wall_seconds'],input=r['actual_input_tokens'],target=r['supervised_tokens']) for r in h_early[:15]],
    a800_steps=[dict(step=r['global_step'],wall=r['wall_seconds'],input=r['actual_input_tokens'],target=r['supervised_tokens']) for r in a_early[-15:]],
    a800_strategy=actual.get('sft_train',{}).get('strategy_args'),
    a800_model=actual.get('sft_train',{}).get('model_args'))
dest=ROOT/'diagnostics';dest.mkdir(exist_ok=True)
(dest/'speed_compare.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['h800_steps','a800_steps','a800_model','a800_strategy']},ensure_ascii=False))
