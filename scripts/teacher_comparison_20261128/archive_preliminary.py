"""Invalidate a whole budget-pretrial before quality review; preserve all calls."""
from pathlib import Path
import json,os,shutil,time
ROOT=Path('/data/zgw/teacher_comparison_20261128')
pid=int((ROOT/'pairs.pid').read_text().strip())
try:
    os.kill(pid,0)
    stat=Path(f'/proc/{pid}/stat').read_text().split()[2]
    if stat != 'Z': raise SystemExit('PRELIMINARY_STILL_RUNNING')
except ProcessLookupError:pass
out=ROOT/'protocol_preliminary_16step';out.mkdir(exist_ok=False)
for name in ['ds','qwen','protocol.json','frozen_tasks.json','batch_status.json','compact_status.json','first_three_receipt.json','pairs.log','pairs.pid']:
    p=ROOT/name
    if p.exists():shutil.move(str(p),str(out/name))
receipt=dict(reason='Parent review corrected unauthorized budget reduction from original 25steps/32768 output/Qwen16384 thinking to 16steps/16384/8192. All pretrial calls invalidated before visual quality review.',all_pretrial_results_excluded=True,retain_usage=True,quality_reviewed_before_invalidation=False,at=time.time())
(out/'invalidation_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(archived=True,path=str(out))))
