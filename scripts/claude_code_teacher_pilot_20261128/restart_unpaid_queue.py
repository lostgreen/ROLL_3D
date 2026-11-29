"""Apply a prepared queue update only while every formal scene has zero calls."""
from pathlib import Path
import json,os,signal,time,sys
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
assert sum(json.loads(p.read_text()).get('attempts',0) for p in (ROOT/'factory_runs').glob('*/gateway/counter.json'))==0
state=json.loads((ROOT/'factory_queue_status.json').read_text())
assert state.get('state')=='waiting_dependencies' and state.get('active') is None, 'Only an idle unpaid dependency queue may be restarted'
pidfile=ROOT/'factory_queue.pid'
if pidfile.exists():
    pid=int(pidfile.read_text().strip());cmd=Path('/proc')/str(pid)/'cmdline'
    if cmd.exists():
        assert str(ROOT/'code/factory_native_queue.py').encode() in cmd.read_bytes()
        os.kill(pid,signal.SIGTERM)
        for _ in range(50):
            if not cmd.exists() or not cmd.read_bytes():break
            time.sleep(.1)
pidfile.write_text(str(os.getpid())+'\n')
os.execv(sys.executable,[sys.executable,str(ROOT/'code/factory_native_queue.py')])
