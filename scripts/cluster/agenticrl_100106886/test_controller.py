"""Control-contract tests; no GPU or remote process is loaded."""
import importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('guard',Path(__file__).with_name('gpu_util_guard.py'))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
from datetime import datetime,timezone
def utc(s):return datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()
assert not g.hourly_boost(utc('2026-11-28T02:54:59'))
assert g.hourly_boost(utc('2026-11-28T02:55:00'))
assert g.hourly_boost(utc('2026-11-28T03:00:00'))
assert g.hourly_boost(utc('2026-11-28T03:04:59'))
assert not g.hourly_boost(utc('2026-11-28T03:05:00'))
assert g.hourly_boost(utc('2026-11-28T15:59:59'))
assert g.hourly_boost(utc('2026-11-28T16:00:00'))
assert g.control_mode(utc('2026-11-28T03:20:00'),True,True)=='training_no_filler'
assert g.control_mode(utc('2026-11-28T03:00:00'),True,True)=='training_hourly_full'
assert g.control_mode(utc('2026-11-28T03:20:00'),False,True)=='idle_full'
assert g.control_mode(utc('2026-11-28T03:20:00'),True,False)=='handover_full'
print('11 schedule contracts passed')
