"""Task-only Linux namespace launcher for the unmodified public Factory runtime.

Run under unshare --user --map-root-user --mount --pid --net --fork.
No provider key is ever read here. The only egress is a task-bound Unix broker.
"""
from pathlib import Path
import ctypes,fcntl,http.client,http.server,json,os,resource,socket,struct,subprocess,sys,time
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
MODEL='deepseek-v4-1-flash-261017'
def checked(argv):
    p=subprocess.run(argv,capture_output=True,text=True)
    if p.returncode:raise RuntimeError('namespace operation failed: '+p.stderr[:220])
def bind(src,dst,readonly=True):
    src=Path(src);dst=Path(dst)
    if src.is_dir():dst.mkdir(parents=True,exist_ok=True)
    else:dst.parent.mkdir(parents=True,exist_ok=True);dst.touch(exist_ok=True)
    checked(['mount','--rbind' if src.is_dir() else '--bind',str(src),str(dst)])
    if readonly:
        paths=[x.split()[4].replace('\\040',' ') for x in Path('/proc/self/mountinfo').read_text().splitlines()]
        for p in sorted({p for p in paths if p==str(dst) or p.startswith(str(dst)+'/')},key=len,reverse=True):checked(['mount','-o','remount,bind,ro',p])
def dump(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def main():
    sid=sys.argv[1];mode=sys.argv[2] if len(sys.argv)>2 else 'run'
    assert sid in ['scene_001','scene_081','scene_171','scene_021','scene_131'] and mode in ['run','fixture']
    run=ROOT/'factory_runs'/sid;root=run/('fixture_root' if mode=='fixture' else 'namespace_root');root.mkdir(exist_ok=True)
    checked(['mount','--make-rprivate','/'])
    for n in ['usr','bin','sbin','lib','lib64']:
        src=Path('/')/n;dst=root/n
        if src.is_symlink():
            if not dst.is_symlink():dst.symlink_to(os.readlink(src))
        elif src.exists():bind(src,dst)
    for n in ['tmp','dev','proc','etc','root','runtime','task','output','opt','logs/artifacts']:(root/n).mkdir(parents=True,exist_ok=True)
    for n in ['tmp','dev']:checked(['mount','-t','tmpfs','-o','size=2048m,mode=1777','tmpfs',str(root/n)])
    for n in ['null','zero','urandom','random']:bind('/dev/'+n,root/'dev'/n,False)
    (root/'dev/shm').mkdir(exist_ok=True)
    # Resolve self here; passing /proc/self to mount would bind the mount child.
    # This is a real kernel proc directory for the process that execs Claude.
    self_proc=Path('/proc')/os.readlink('/proc/self');bind(self_proc,root/'proc/self');bind(self_proc,root/'proc'/str(os.getpid()))
    for n in ['cpuinfo','meminfo','stat','version','uptime']:
        if (Path('/proc')/n).exists():bind(Path('/proc')/n,root/'proc'/n)
    bind(run/'task',root/'task')
    output=run/('fixture_output' if mode=='fixture' else 'output')
    if mode=='fixture' and output.exists():output.rename(run/('fixture_output_stale_'+str(time.time_ns())))
    output.mkdir(exist_ok=True);bind(output,root/'output',False);bind(output,root/'logs/artifacts',False)
    # Private /usr/local/bin preserves original executable paths without writing host files.
    checked(['mount','-t','tmpfs','-o','size=256m','tmpfs',str(root/'usr/local/bin')])
    public=ROOT/'runtime/blenderworld_public'
    for src,dst in [(public/'mcp_bridge.py','bw-blender-mcp'),(public/'blender_startup.py','blender_startup.py'),(ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude','claude')]:bind(src,root/'usr/local/bin'/dst)
    # venv console scripts have absolute shebangs; expose only this isolated venv.
    venv=ROOT/'runtime/factory_mcp';bind(venv,root/'opt/bw-mcp');bind(venv,root/str(venv).lstrip('/'))
    base=Path('/root/miniconda3')
    bind(base/'lib',root/str(base/'lib').lstrip('/'))
    for n in ['python','python3','python3.12']:
        if (base/'bin'/n).exists():bind((base/'bin'/n).resolve(),root/str(base/'bin'/n).lstrip('/'))
    (root/'usr/local/bin/python').symlink_to('/opt/bw-mcp/bin/python')
    blender=ROOT/'runtime/factory_blender/blender-4.2.10';bind(blender,root/'opt/blender')
    display=ROOT/'runtime/factory_blender/display';bind(display,root/'opt/display')
    # Xvfb hardcodes /usr/bin/xkbcomp. An isolated symlink farm supplies that path.
    bind('/usr/bin',root/'runtime/system_usr_bin')
    checked(['mount','-t','tmpfs','-o','size=32m','tmpfs',str(root/'usr/bin')])
    for p in Path('/usr/bin').iterdir():(root/'usr/bin'/p.name).symlink_to('/runtime/system_usr_bin/'+p.name)
    for n in ['Xvfb','xvfb-run','xauth','xkbcomp']:
        p=root/'usr/bin'/n
        if p.exists() or p.is_symlink():p.unlink()
        p.symlink_to('/opt/display/usr/bin/'+n)
    # The host's read-only /usr already supplies X11/xkb/rules/evdev and Mesa
    # swrast. Do not obscure it with the staged package subset.
    if mode=='run':bind(run/'gateway.sock',root/'runtime/gateway.sock',False)
    else:bind(ROOT/'code/security_probe.py',root/'runtime/security_probe.py')
    trace=mode=='fixture' and len(sys.argv)>3 and sys.argv[3]=='trace'
    if trace:bind(ROOT/'runtime/strace/root/usr/bin/strace',root/'runtime/strace')
    bind(ROOT/'runtime/P08-A.txt',root/'runtime/P08-A.txt')
    for name,text in {'passwd':'root:x:0:0:root:/output/home:/bin/sh\n','group':'root:x:0:\n','hosts':'127.0.0.1 localhost\n','nsswitch.conf':'passwd: files\ngroup: files\nhosts: files\n'}.items():(root/'etc'/name).write_text(text)
    if Path('/etc/ld.so.cache').exists():bind('/etc/ld.so.cache',root/'etc/ld.so.cache')
    loop=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);fcntl.ioctl(loop.fileno(),0x8914,struct.pack('16sH14s',b'lo',0x49,b''));loop.close()
    os.chroot(root);os.chdir('/output');os.environ.clear()
    libc=ctypes.CDLL(None,use_errno=True)
    for cap in range(64):
        if libc.prctl(24,cap,0,0,0)!=0 and ctypes.get_errno()!=22:raise OSError('capability bounding drop')
    class H(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class D(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    assert libc.prctl(47,4,0,0,0)==0 and libc.capset(ctypes.byref(H(0x20080522,0)),ctypes.byref((D*2)()))==0 and libc.prctl(38,1,0,0,0)==0
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    clean=dict(PATH='/opt/blender:/usr/local/bin:/usr/bin:/bin',HOME='/output/home',TMPDIR='/tmp',LANG='C.UTF-8',LC_ALL='C.UTF-8',LD_LIBRARY_PATH='/opt/blender/lib/mesa:/opt/display/usr/lib/x86_64-linux-gnu:/opt/display/lib/x86_64-linux-gnu:/opt/blender/lib',XLIB_SKIP_ARGB_VISUALS='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',BLENDER_BIN='/opt/blender/blender',BLENDER_MCP_ADDON_PATH='/opt/bw-mcp/addon.py',BLENDERMCP_NO_UPDATE_CHECK='1',DISABLE_AUTOUPDATER='1',AGENT_CONTEXT_WINDOW_TOKENS='1000000',CLAUDE_CODE_AUTO_COMPACT_WINDOW='393216',LLM_MAX_OUTPUT_TOKENS='128000',CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1')
    os.environ.update(clean);Path('/output/home').mkdir(exist_ok=True)
    # Official Blender path override; scoped to its own version, never PYTHONHOME.
    clean.update(BLENDER_SYSTEM_PYTHON='/opt/blender/4.2/python',BLENDER_SYSTEM_RESOURCES='/opt/blender/4.2',BLENDER_SYSTEM_SCRIPTS='/opt/blender/4.2/scripts')
    os.environ.update(clean)
    class UnixConnection(http.client.HTTPConnection):
        def connect(self):self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.connect('/runtime/gateway.sock')
    class Relay(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_GET(self):self.send_error(404)
        def do_POST(self):
            body=self.rfile.read(int(self.headers.get('Content-Length','0')))
            if mode=='fixture':
                payload=json.loads(body);receipt=Path('/output/fixture_request_receipt.json');count=json.loads(receipt.read_text())['local_requests']+1 if receipt.exists() else 1
                import hashlib,base64
                def images(node):
                    hashes=[]
                    if isinstance(node,dict):
                        if node.get('type')=='image' and node.get('source',{}).get('type')=='base64':hashes.append(hashlib.sha256(base64.b64decode(node['source']['data'])).hexdigest())
                        for v in node.values():hashes.extend(images(v))
                    elif isinstance(node,list):
                        for v in node:hashes.extend(images(v))
                    return hashes
                old=json.loads(receipt.read_text()) if receipt.exists() else {}
                schemas={x.get('name'):{'properties':list(x.get('input_schema',{}).get('properties',{})),'required':x.get('input_schema',{}).get('required',[])} for x in payload.get('tools',[])}
                dump(receipt,dict(local_requests=count,upstream_generation_HTTP=0,model=payload.get('model'),max_tokens=payload.get('max_tokens'),thinking=payload.get('thinking'),tools=[x.get('name') for x in payload.get('tools',[])],tool_input_fields=schemas,seen_image_sha256=sorted(set(images(payload))|set(old.get('seen_image_sha256',[])))))
                if count<=3:
                    ref='/task/input.json' if count==1 else json.loads(Path('/task/input.json').read_text())['reference_images'][count-2];field='file_path' if 'file_path' in schemas.get('Read',{}).get('properties',[]) else 'path';content=[dict(type='tool_use',id='tool_fixture_'+str(count),name='Read',input={field:ref})];stop='tool_use'
                elif count==4:
                    cmd='python3 /runtime/security_probe.py'
                    content=[dict(type='tool_use',id='tool_fixture_4',name='Bash',input={'command':cmd})];stop='tool_use'
                elif count==5 and 'mcp__blender__get_scene_info' in schemas:
                    content=[dict(type='tool_use',id='tool_fixture_5',name='mcp__blender__get_scene_info',input={'user_prompt':'Zero-provider runtime fixture; inspect the current scene only.'})];stop='tool_use'
                else:content=[dict(type='text',text='LOCAL_ZERO_UPSTREAM_FIXTURE')];stop='end_turn'
                msg=dict(id='msg_fixture_'+str(count),type='message',role='assistant',model=MODEL,content=content,stop_reason=stop,stop_sequence=None,usage=dict(input_tokens=0,output_tokens=0))
                events=[dict(type='message_start',message={**msg,'content':[],'stop_reason':None})]
                for i,c in enumerate(content):
                    if c['type']=='tool_use':
                        events.extend([dict(type='content_block_start',index=i,content_block={**c,'input':{}}),dict(type='content_block_delta',index=i,delta=dict(type='input_json_delta',partial_json=json.dumps(c['input'])))])
                    else:events.extend([dict(type='content_block_start',index=i,content_block={**c,'text':''}),dict(type='content_block_delta',index=i,delta=dict(type='text_delta',text=c['text']))])
                    events.append(dict(type='content_block_stop',index=i))
                events.extend([dict(type='message_delta',delta=dict(stop_reason=stop,stop_sequence=None),usage=dict(output_tokens=0)),dict(type='message_stop')])
                data=''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in events).encode();self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data);return
            c=UnixConnection('localhost',timeout=950);c.request('POST',self.path,body,{k:v for k,v in self.headers.items() if k.lower() not in ['host','connection']});r=c.getresponse();self.send_response(r.status);self.send_header('Content-Type',r.getheader('Content-Type','application/json'));self.send_header('Connection','close');self.end_headers()
            while b:=r.readline():
                try:self.wfile.write(b);self.wfile.flush()
                except (BrokenPipeError,ConnectionResetError):break
            c.close()
    relay=http.server.ThreadingHTTPServer(('127.0.0.1',0),Relay);port=relay.server_port
    if os.fork()==0:relay.serve_forever();raise SystemExit
    relay.server_close()
    clean.update(ANTHROPIC_BASE_URL='http://127.0.0.1:'+str(port),ANTHROPIC_API_KEY='task-bound-local-broker',ANTHROPIC_AUTH_TOKEN='task-bound-local-broker',ANTHROPIC_MODEL=MODEL,ANTHROPIC_DEFAULT_SONNET_MODEL=MODEL,ANTHROPIC_DEFAULT_OPUS_MODEL=MODEL,ANTHROPIC_DEFAULT_HAIKU_MODEL=MODEL,CLAUDE_CODE_SUBAGENT_MODEL=MODEL)
    runtime_suffix='\n\nBlender runtime: Blender 4.2.10 LTS is installed at /opt/blender/blender. Blender MCP tools are available via the configured MCP server. Use Blender Python for true 3D geometry and render previews from Blender. Do not install or replace Blender.'
    # Exact suffix is copied from the frozen public source when assembled.
    suffix_file=Path('/task/runtime_instruction_suffix.txt')
    if suffix_file.exists():runtime_suffix=suffix_file.read_text()
    else:raise RuntimeError('Frozen original Factory runtime instruction suffix missing')
    system=Path('/runtime/P08-A.txt').read_text()+runtime_suffix+'\nRead /task/input.json. Deliver all files under /output. True 3D geometry and self-contained offline deliverables are mandatory. Return ONLY the required JSON when finished.'
    argv=['claude','--bare','-p',json.dumps(json.loads(Path('/task/input.json').read_text()),ensure_ascii=False),'--model',MODEL,'--strict-mcp-config','--mcp-config','/task/mcp.json','--allowedTools','Read','Write','Edit','Bash','mcp__blender','--add-dir','/output','/task','--max-turns','25','--output-format','stream-json','--verbose','--append-system-prompt',system]
    dump(Path('/output/launch_receipt.json'),dict(scene=sid,mode=mode,cli_version='2.1.251',original_factory_cli_flags=True,max_cli_turns=25,context_env={k:clean[k] for k in ['AGENT_CONTEXT_WINDOW_TOKENS','CLAUDE_CODE_AUTO_COMPACT_WINDOW','LLM_MAX_OUTPUT_TOKENS']},whole_host_proc_mounted=False,only_own_process_proc=True,capabilities_dropped=True,no_new_privs=True,provider_credentials_in_sandbox=False,task_readonly=True,external_network=False,MCP_bridge_unmodified=True,initial_scene_opened_by_model=False))
    for fd,name in [(1,'claude-code.jsonl'),(2,'claude-stderr.log')]:
        f=os.open('/output/'+name,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600);os.dup2(f,fd);os.close(f)
    if mode=='fixture':argv+=['--debug-file','/output/claude-debug.log']
    # No host directory FDs survive. The only inherited descriptors are stdio.
    os.closerange(3,4096)
    if trace:os.execve('/runtime/strace',['strace','-D','-f','-o','/output/strace.log','-e','trace=%file','/usr/local/bin/claude']+argv[1:],clean)
    os.execve('/usr/local/bin/claude',argv,clean)
if __name__=='__main__':main()
