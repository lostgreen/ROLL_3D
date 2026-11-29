"""Invalidate a whole budget-pretrial before quality review; preserve all calls."""
from pathlib import Path
import json,os,shutil,time
ROOT=Path('/data/zgw/teacher_comparison_20261128')
pid=int((ROOT/'official_pairs.pid').read_text().strip())
try:
    os.kill(pid,0)
    stat=Path(f'/proc/{pid}/stat').read_text().split()[2]
    if stat != 'Z': raise SystemExit('PRELIMINARY_STILL_RUNNING')
except ProcessLookupError:pass
out=ROOT/'protocol_preliminary_sse_reasoning_missing';out.mkdir(exist_ok=False)
for name in ['ds','qwen','protocol.json','frozen_tasks.json','batch_status.json','compact_status.json','first_three_receipt.json','official_pairs.log','official_pairs.pid','comparison','index.html','paired_metrics.json','paired_metrics.csv','export_done.json','export_watch.log','export_watch.pid','summarize.log']:
    p=ROOT/name
    if p.exists():shutil.move(str(p),str(out/name))
receipt=dict(reason='DS nonstream same-setting probe exposed native reasoning_content while SSE omitted it. Invalidate the whole SSE pair before quality review; both models restart from S0 in uniform nonstream transport. No selected model failure resampling.',all_pretrial_results_excluded=True,retain_usage=True,quality_reviewed_before_invalidation=False,at=time.time())
(out/'invalidation_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(archived=True,path=str(out))))
