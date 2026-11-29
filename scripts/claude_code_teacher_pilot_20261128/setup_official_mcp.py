"""Install the exact public BlenderWorld MCP dependencies in a private venv; no model API."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');venv=ROOT/'runtime/factory_mcp';log=ROOT/'official_mcp_install.log'
with log.open('ab') as f:
    if not (venv/'bin/python').exists():subprocess.run([sys.executable,'-m','venv',str(venv)],check=True,stdout=f,stderr=f)
    p=subprocess.run([str(venv/'bin/python'),'-m','pip','install','--disable-pip-version-check','mcp-for-blender==2.1.3','mcp==1.30.0'],stdout=f,stderr=f)
    if p.returncode:
        (ROOT/'official_mcp_receipt.json').write_text(json.dumps(dict(state='install_failed',exit_code=p.returncode,log=str(log),no_model_API=True)));raise SystemExit(p.returncode)
code='''from importlib.resources import files
from importlib.metadata import version
from pathlib import Path
import json,hashlib,sys
p=Path(sys.argv[1]);p.write_bytes(files('blender_mcp').joinpath('bundled/addon.py').read_bytes());print(json.dumps({'mcp-for-blender':version('mcp-for-blender'),'mcp':version('mcp'),'addon_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))'''
data=json.loads(subprocess.check_output([str(venv/'bin/python'),'-c',code,str(venv/'addon.py')],text=True));data.update(state='installed',python=str(venv/'bin/python'),command=str(venv/'bin/mcp-for-blender'),addon=str(venv/'addon.py'),source='QwenLM/BlenderWorld dd4f3571faed4ed45cc720ac94835534b9f67836 Dockerfile.agent exact package pins',no_model_API=True)
(ROOT/'official_mcp_receipt.json').write_text(json.dumps(data,indent=2)+'\n');print(json.dumps(data),flush=True)
