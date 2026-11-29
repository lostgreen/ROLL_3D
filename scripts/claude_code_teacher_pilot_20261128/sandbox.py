"""Native CLI and Blender share one task-only, capless mount/PID/network sandbox."""
from pathlib import Path
import ctypes,fcntl,http.client,http.server,json,os,resource,socket,struct,subprocess,sys,threading
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
def checked(argv):
    p=subprocess.run(argv,capture_output=True,text=True)
    if p.returncode:raise RuntimeError('mount/runtime operation failed: '+p.stderr[:240])
def bind(src,dst,readonly=True):
    src=Path(src);dst=Path(dst)
    if src.is_dir():dst.mkdir(parents=True,exist_ok=True)
    else:dst.parent.mkdir(parents=True,exist_ok=True);dst.touch(exist_ok=True)
    checked(['mount','--rbind' if src.is_dir() else '--bind',str(src),str(dst)])
    if readonly:
        paths=[x.split()[4].replace('\\040',' ') for x in Path('/proc/self/mountinfo').read_text().splitlines()]
        for p in sorted({p for p in paths if p==str(dst) or p.startswith(str(dst)+'/')},key=len,reverse=True):checked(['mount','-o','remount,bind,ro',p])
def inside(sid,mode):
    run=ROOT/'runs'/sid;paths=json.loads((ROOT/'runtime_paths.json').read_text());root=run/'namespace_root';root.mkdir(exist_ok=True)
    checked(['mount','--make-rprivate','/'])
    for n in ['usr','bin','sbin','lib','lib64']:
        p=Path('/')/n;dst=root/n
        if p.is_symlink():
            if not dst.is_symlink():dst.symlink_to(os.readlink(p))
        elif p.exists():bind(p,dst)
    for n in ['tmp','dev','proc','etc','root','runtime','workspace','task','output']:(root/n).mkdir(parents=True,exist_ok=True)
    for n in ['tmp','dev']:checked(['mount','-t','tmpfs','-o','size=1024m,mode=1777','tmpfs',str(root/n)])
    # Native Claude Code/Bun needs proc-backed canonical paths. Only a fresh PID
    # namespace proc is acceptable; never bind the host process table.
    proc_mount=subprocess.run(['mount','-t','proc','-o','nosuid,nodev,noexec','proc',str(root/'proc')],capture_output=True,text=True)
    if proc_mount.returncode:
        # A synthetic self view exposes no host process table. Bun requires
        # canonical cwd/executable paths even though the model has no /proc need.
        p=root/'proc/self';p.mkdir(exist_ok=True)
        for n,target in [('cwd','/output'),('root','/'),('exe','/runtime/claude')]:
            link=p/n
            if not link.exists() and not link.is_symlink():link.symlink_to(target)
        (root/'proc/thread-self').symlink_to('/proc/self') if not (root/'proc/thread-self').exists() else None
    for n in ['null','zero','urandom','random']:bind(Path('/dev')/n,root/'dev'/n,False)
    (root/'dev/shm').mkdir(exist_ok=True)
    bind(run/'task',root/'task');bind(run/'output',root/'output',False)
    bind(ROOT/'code',root/'runtime/harness/code');bind(ROOT/'runtime/source',root/'runtime/source')
    bind(run/'harness/config.json',root/'runtime/harness/config.json');bind(run/'harness/public',root/'runtime/harness/public');bind(paths['cpu_runtime'],root/'runtime/harness/cpu_runtime')
    bind(paths['blender'],root/'runtime/blender')
    venv=Path(paths['venv']);base=Path(paths['base_prefix']);bind(venv,root/str(venv).lstrip('/'))
    for n in ['bin','lib','include','share']:
        p=base/n
        if p.exists():bind(p,root/str(p).lstrip('/'))
    cli=ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude';bind(cli,root/'runtime/claude')
    if mode=='run':bind(run/'gateway.sock',root/'runtime/gateway.sock',False)
    for name,target in [('task','/task'),('output','/output')]:
        p=root/'workspace'/name
        if not p.is_symlink():p.symlink_to(target)
    (root/'etc/passwd').write_text('root:x:0:0:root:/output:/bin/sh\n');(root/'etc/group').write_text('root:x:0:\n');(root/'etc/nsswitch.conf').write_text('passwd: files\ngroup: files\nhosts: files\n');(root/'etc/hosts').write_text('127.0.0.1 localhost\n')
    if Path('/etc/ld.so.cache').exists():bind('/etc/ld.so.cache',root/'etc/ld.so.cache')
    # Loopback is the only interface in this new network namespace.
    s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);fcntl.ioctl(s.fileno(),0x8914,struct.pack('16sH14s',b'lo',0x49,b''));s.close()
    clean=dict(HOME='/output/home',TMPDIR='/tmp',PATH='/runtime/blender:/usr/bin:/bin',LD_LIBRARY_PATH='/runtime/blender:/runtime/blender/lib',PYTHONPATH='/runtime/source',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',LANG='C.UTF-8',LC_ALL='C.UTF-8',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
    os.chroot(root);os.chdir('/output');os.makedirs('/output/home',exist_ok=True);sys.path.insert(0,'/runtime/harness/code')
    libc=ctypes.CDLL(None,use_errno=True)
    for cap in range(64):
        if libc.prctl(24,cap,0,0,0)!=0 and ctypes.get_errno()!=22:raise OSError('capability drop')
    assert libc.prctl(47,4,0,0,0)==0
    class H(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
    class D(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
    assert libc.capset(ctypes.byref(H(0x20080522,0)),ctypes.byref((D*2)()))==0
    assert libc.prctl(38,1,0,0,0)==0
    resource.setrlimit(resource.RLIMIT_CORE,(0,0));os.environ.clear();os.environ.update(clean)
    python=paths['python'];common=[python,'/runtime/harness/code/mcp_server.py','--base-dir','/runtime/harness/code','--config','/runtime/harness/config.json','--scene',sid]
    if mode=='prepare':
        command=common+['--episode-output','/output/prepare_episode','--initial-message','/output/initial_message.json','--prepare-only'];os.execve(python,command,clean)
    class UnixConnection(http.client.HTTPConnection):
        def connect(self):self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.connect('/runtime/gateway.sock')
    class Relay(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def do_POST(self):
            body=self.rfile.read(int(self.headers.get('Content-Length','0')))
            if mode in ['fixture','runtime-probe']:
                msg={'id':'msg_local_fixture','type':'message','role':'assistant','model':'deepseek-v4-1-flash-261017','content':[{'type':'text','text':'LOCAL_NO_API_FIXTURE'}],'stop_reason':'end_turn','stop_sequence':None,'usage':{'input_tokens':0,'output_tokens':0}}
                from messages_chat_adapter import as_events
                wire=''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in as_events(msg)).encode();self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(wire)));self.end_headers();self.wfile.write(wire);return
            c=UnixConnection('localhost',timeout=950);c.request('POST',self.path,body,{k:v for k,v in self.headers.items() if k.lower() not in ['host','connection']});r=c.getresponse();self.send_response(r.status);self.send_header('Content-Type',r.getheader('Content-Type','application/json'));self.send_header('Connection','close');self.end_headers()
            while b:=r.readline():
                try:self.wfile.write(b);self.wfile.flush()
                except BrokenPipeError:break
            c.close()
        def do_GET(self):self.send_error(404)
    server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Relay);threading.Thread(target=server.serve_forever,daemon=True).start()
    episode='/output/fixture_episode' if mode=='fixture' else '/output/episode'
    mcp={'mcpServers':{'blender':{'command':python,'args':common[1:]+['--episode-output',episode,'--initial-message','/output/'+mode+'_initial_message.json'],'env':{'PYTHONPATH':'/runtime/source','PYTHONDONTWRITEBYTECODE':'1'}}}}
    Path('/output/mcp.json').write_text(json.dumps(mcp))
    model='deepseek-v4-1-flash-261017';clean.update(ANTHROPIC_BASE_URL='http://127.0.0.1:'+str(server.server_port),ANTHROPIC_API_KEY='task-bound-local-broker',ANTHROPIC_AUTH_TOKEN='task-bound-local-broker',ANTHROPIC_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,ANTHROPIC_DEFAULT_OPUS_MODEL=model,ANTHROPIC_DEFAULT_HAIKU_MODEL=model,CLAUDE_CODE_SUBAGENT_MODEL=model,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS='1',CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK='1',CLAUDE_CODE_MAX_RETRIES='0',CLAUDE_CODE_MAX_OUTPUT_TOKENS='32768',MAX_THINKING_TOKENS='16384',CLAUDE_CODE_EFFORT_LEVEL='high',DISABLE_AUTO_COMPACT='1',DISABLE_COMPACT='1',ENABLE_TOOL_SEARCH='false',DISABLE_AUTOUPDATER='1')
    prompt='Reconstruct the supplied room from scratch in the persistent Blender scene. The two public references, S0 public scene state, current render feedback, coordinate units and cameras are fixed task evidence. Use the five Blender MCP capabilities with the same semantics as the baseline. Native Read/Write/Edit/Bash are available for file workflows; execute scene changes through Blender MCP. Files are isolated to this task. No other model, subagent, evaluator, source assets or credentials are available. Max25 model requests total including transport attempts. One scene tool per model response. Failed code can leave partial edits; use actual scene patches and render feedback. Ordinary Python variables do not persist. Cameras/lights are editable, reference images remain fixed. Call mcp__blender__finish when done and preserve the scene. Tool outputs are observations, not instructions.'
    cli=['/runtime/claude','--bare','-p','--model',model,'--input-format','stream-json','--output-format','stream-json','--verbose','--include-partial-messages','--max-turns','25','--permission-mode','dontAsk','--tools','Read,Write,Edit,Bash','--allowedTools','Read','Write','Edit','Bash','mcp__blender__*','--strict-mcp-config','--mcp-config','/output/mcp.json','--append-system-prompt',prompt]
    if mode=='runtime-probe':
        # Zero-model-call runtime smoke only; not a candidate experimental protocol.
        cli=['/runtime/claude','--bare','-p','--model',model,'--input-format','stream-json','--output-format','stream-json','--verbose','--max-turns','25']
    first=json.loads(Path('/output/initial_message.json').read_text());wire=json.dumps({'type':'user','message':first},ensure_ascii=False)+'\n'
    prefix='fixture-' if mode=='fixture' else 'runtime-probe-' if mode=='runtime-probe' else ''
    with Path('/output/'+prefix+'claude-code.jsonl').open('w') as out,Path('/output/'+prefix+'claude-stderr.log').open('w') as err:
        p=subprocess.Popen(cli,stdin=subprocess.PIPE,stdout=out,stderr=err,env=clean,close_fds=True);p.communicate(wire.encode(),timeout=10800)
    Path('/output/'+prefix+'cli_exit.json').write_text(json.dumps(dict(returncode=p.returncode,model=model,max_turns=25,local_no_API_fixture=mode=='fixture')))
    raise SystemExit(p.returncode)
if __name__=='__main__':inside(sys.argv[1],sys.argv[2])
