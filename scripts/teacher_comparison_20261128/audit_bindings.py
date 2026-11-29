"""Verify historical and current public inputs without opening model responses."""
from pathlib import Path
import json
ROOT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
historical=read(ROOT/'historical_qwen_sources.json');rows={}
for task in read(ROOT/'frozen_tasks.json')['rows']:
    sid=task['id'];p=Path(historical[sid]['run_root'])/'binding.json';b=read(p)
    rows[sid]=dict(initial_S0_hash_match=b.get('initial_blend_sha256')==task.get('initial_blend_sha256'),reference_hashes_match=b.get('reference_sha256')==task.get('reference_sha256'),historical_binding=str(p))
(ROOT/'source_binding_audit.json').write_text(json.dumps(rows,indent=2)+'\n')
assert all(x['initial_S0_hash_match'] and x['reference_hashes_match'] for x in rows.values())
print(json.dumps({'source_binding_count':len(rows),'all_initial_S0_and_reference_hashes_match':True}))
