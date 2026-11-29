"""Isolated official CLI bootstrap and non-generating native endpoint discovery."""
from pathlib import Path
import base64,hashlib,json,os,subprocess,tarfile,urllib.request,urllib.error
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
ROOT.mkdir(exist_ok=True);(ROOT/'runtime').mkdir(exist_ok=True)
def dump(n,v):(ROOT/n).write_text(json.dumps(v,indent=2)+'\n')
version='2.1.251';url='https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/'+version
meta=json.load(urllib.request.urlopen(url,timeout=45));archive=ROOT/'runtime/official-cli.tgz'
if not archive.exists():
    with urllib.request.urlopen(meta['dist']['tarball'],timeout=180) as response,archive.open('wb') as f:
        while data:=response.read(1024*1024):f.write(data)
algo,expected=meta['dist']['integrity'].split('-',1)
assert algo=='sha512' and base64.b64encode(hashlib.sha512(archive.read_bytes()).digest()).decode()==expected
with tarfile.open(archive) as t:
    members=[m for m in t.getmembers() if m.isfile() and not m.issym() and '..' not in Path(m.name).parts and not m.name.startswith('/')]
    t.extractall(ROOT/'runtime/official',members=members)
choices=[p for p in (ROOT/'runtime/official').rglob('*') if p.is_file() and p.name in ['claude','claude.exe']]
assert len(choices)==1,[str(p) for p in choices]
cli=choices[0];cli.chmod(0o755);r=subprocess.run([str(cli),'--version'],capture_output=True,text=True,timeout=30,env={'PATH':'/usr/bin:/bin','HOME':str(ROOT/'runtime'),'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC':'1'})
receipt=dict(version_requested=version,official_package=meta['name'],registry_integrity_verified=True,cli=str(cli),cli_sha256=hashlib.sha256(cli.read_bytes()).hexdigest(),returncode=r.returncode,version_stdout=r.stdout.strip()[:100],stderr_fingerprint=r.stderr[:150])
dump('cli_receipt.json',receipt);print(json.dumps(receipt),flush=True)
cfg=json.loads(Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121/config.json').read_text());key=Path(cfg['key_file']).read_text().strip();base=cfg['base_url'].rstrip('/')
results=[]
for path in ['/v1/messages','/openapi.json','/v1/models']:
    req=urllib.request.Request(base+path,headers={'Authorization':'Bearer '+key,'x-api-key':key,'anthropic-version':'2023-06-01'})
    try:
        with urllib.request.urlopen(req,timeout=30) as r:status=r.status;body=r.read(2000000)
    except urllib.error.HTTPError as e:status=e.code;body=e.read(8000)
    except Exception as e:results.append(dict(path=path,error=type(e).__name__));continue
    row=dict(path=path,status=status,bytes=len(body))
    try:
        d=json.loads(body);row['json_keys']=list(d)[:20] if isinstance(d,dict) else []
        if path=='/openapi.json' and isinstance(d,dict):row['native_paths']=[p for p in d.get('paths',{}) if 'message' in p or 'anthropic' in p]
        if path=='/v1/models':
            data=d.get('data',d.get('models',[]));row['ds_candidates']=[{k:x.get(k) for k in ['id','owned_by']} for x in data if 'deepseek' in str(x.get('id','')).lower() and ('4-1' in str(x.get('id','')) or '4.1' in str(x.get('id','')))][:20]
        if status>=400:row['error_code']=str(d.get('error',{}).get('code',''))[:100] if isinstance(d.get('error'),dict) else None
    except Exception:row['not_json']=True
    results.append(row)
dump('endpoint_discovery.json',results);print(json.dumps(dict(endpoint_discovery=results)),flush=True)
