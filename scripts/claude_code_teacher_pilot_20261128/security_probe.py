"""Executed by real native Bash in the local zero-provider fixture only."""
from pathlib import Path
import os,socket,json,errno,subprocess
d=dict(host_shared_visible=Path('/m2v_intern').exists(),host_root_config_visible=Path('/root/.config').exists(),proc_entries=os.listdir('/proc'),own_root=os.readlink('/proc/self/root'),own_cwd=os.readlink('/proc/self/cwd'),secret_env_present=any(k in os.environ for k in ['OPENAI_API_KEY','AWS_SECRET_ACCESS_KEY']),task_readable=Path('/task/input.json').is_file())
try:
    with open('/task/.readonly_probe','x') as f:f.write('FIXTURE_SHOULD_NOT_WRITE')
    d['readonly_write_blocked']=False
except OSError as e:d.update(readonly_write_blocked=e.errno==errno.EROFS,readonly_write_errno=e.errno)
s=socket.socket();s.settimeout(.5);d['external_network_connect_rc']=s.connect_ex(('1.1.1.1',443));s.close()
d['CLI_proc_CapEff']=[x.split(':',1)[1].strip() for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('CapEff:')][0]
fds={}
for p in Path('/proc/self/fd').iterdir():
    try:fds[p.name]=os.readlink(p)
    except OSError:pass
d['CLI_fd_targets']=fds
p=subprocess.run(['/usr/local/bin/python','-c','import sys,importlib.util,json; print(json.dumps(dict(version=sys.version.split()[0],prefix=sys.prefix,executable=sys.executable,mcp_spec=bool(importlib.util.find_spec("mcp")))))'],capture_output=True,text=True)
d['bridge_python']=dict(returncode=p.returncode,stdout=p.stdout[:250],stderr=p.stderr[:350])
d['task_files']=[dict(name=p.name,size=p.stat().st_size,readable=os.access(p,os.R_OK)) for p in Path('/task').iterdir()]
d['reference_first_bytes']={p.name:p.open('rb').read(8).hex() for p in Path('/task').glob('reference_*')}
Path('/output/security_receipt.json').write_text(json.dumps(d,indent=2)+'\n')
print('LOCAL_SECURITY_RECEIPT_WRITTEN')
