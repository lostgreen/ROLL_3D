"""Aggregate the locally delivered, reviewed task family labels and full-call audit."""
import collections
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]/'artifacts'/'3dcodefactory_domain_tools_20261128'
TAGS = ['crop','batch_crop','ref_crop','ref_batch_crop','ref_color','project','raycast','material_inspect',
        'spatial_check','ref_overlay','ref_diff','image_diff','gray_mask']
DOMAINS = ['indoor','outdoor_arch','product_mech','nature_bio','other','unknown']


def compute(rows):
    totals=collections.Counter()
    token=collections.defaultdict(collections.Counter)
    tags=collections.Counter()
    per_task=collections.defaultdict(list)
    task_flags=collections.Counter()
    for c in rows:
        m=c['metrics']
        tags.update(k for k in TAGS if c['tags'].get(k,0)>0)
        totals.update({k:v for k,v in m.items() if isinstance(v,int)})
        for k,d in m['token_counts'].items():token[k].update(d)
        for key in ['diagnostic_calls','diagnostic_error_calls','cross_segment_runs','cross_segment_writes','recovery_segments']:
            task_flags[key]+=bool(m[key])
        for a,b in [('diagnostic_calls','calls'),('pure_diagnostic_decisions','decisions'),('diagnostic_error_calls','diagnostic_result_calls')]:
            if m[b]:per_task[a].append(m[a]/m[b])
        all_tokens=m['token_counts']['all'].get('total',0)
        if all_tokens:per_task['pure_target_tokens'].append(m['token_counts']['pure'].get('total',0)/all_tokens)
    call_counts = {tag:sum(r['tags'].get(tag,0) for r in rows) for tag in TAGS}
    typical = {tag:statistics.median([r['tags'][tag] for r in rows if r['tags'].get(tag)]) for tag in TAGS if tags[tag]}
    return dict(n=len(rows),tags=tags,tag_call_counts=call_counts,median_calls_when_present=typical,
                metrics=totals,token_counts=token,task_flags=task_flags,
                mean_task_ratio={k:statistics.mean(v) for k,v in per_task.items() if v})


if __name__=='__main__':
    rows=json.loads((ROOT/'case_metrics.json').read_text())
    labels=json.loads((ROOT/'domain_labels.json').read_text())
    assert all(r['family'] in labels for r in rows)
    grouped=collections.defaultdict(list)
    for r in rows:grouped[labels[r['family']]['domain']].append(r)
    summary={'all':compute(rows),'by_domain':{d:compute(grouped[d]) for d in DOMAINS}}
    (ROOT/'tool_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    prior=Path(__file__).resolve().parents[2]/'artifacts'/'3dcodefactory_audit_20261128'/'results'/'sample_manifest.json'
    old={v['family'] for v in json.loads(prior.read_text())['samples'] if v['backend']=='blender'}
    with (ROOT/'domain_tool_cases.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow(['family','group','domain','basis','prior_blender60']+TAGS+['decisions','diagnostic_calls'])
        for r in rows:
            label=labels[r['family']]
            w.writerow([r['family'],r['group'],label['domain'],label['basis'],int(r['family'] in old)]+
                       [r['tags'].get(t,0) for t in TAGS]+[r['metrics'][t] for t in ['decisions','diagnostic_calls']])
    print('families',len(rows),'old',sum(r['family'] in old for r in rows))
    for d,g in grouped.items():print(d,len(g),dict(summary['by_domain'][d]['tags']))
