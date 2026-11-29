"""Check real control results, not generated labels or desired rankings.

JSON: kind=rendered_state_controls, case_id, camera_hash,
controls=[{condition,score,state_hash,render_hash,execution_receipt_hash}].
"""
import argparse,json
from pathlib import Path

def check(d):
    errors=[];rows={r['condition']:r for r in d.get('controls',[])}
    if d.get('kind')!='rendered_state_controls':errors.append('not real rendered controls')
    if set(rows)!={'no-op','oracle-correct','worse-edit'}:errors.append('three actual controls required')
    if not d.get('camera_hash'):errors.append('frozen camera required')
    for r in rows.values():
        if not all(r.get(x) for x in ['state_hash','render_hash','execution_receipt_hash']):errors.append('control evidence missing')
    if not errors and not rows['oracle-correct']['score']>rows['no-op']['score']>rows['worse-edit']['score']:errors.append('strict ordering failed')
    return {'case_id':d.get('case_id'),'status':'failed' if errors else 'passed','kind':d.get('kind'),'errors':errors}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('results');args=a.parse_args();r=check(json.loads(Path(args.results).read_text()));print(json.dumps(r));raise SystemExit(r['status']!='passed')
