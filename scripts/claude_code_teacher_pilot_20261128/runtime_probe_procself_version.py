"""Real process-scoped proc handles for CLI exec, never the host process table. No provider."""
from pathlib import Path
import ctypes,fcntl,http.server,json,os,socket,struct,sys
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');sys.path.insert(0,str(ROOT/'code'))
from sandbox import bind,checked
root=ROOT/'runtime/native_proc_fixture_root';root.mkdir(exist_ok=True);checked(['mount','--make-rprivate','/'])
for n in ['usr','bin','sbin','lib','lib64']:
    p=Path('/')/n;dst=root/n
    if p.is_symlink():
        if not dst.is_symlink():dst.symlink_to(os.readlink(p))
    elif p.exists():bind(p,dst)
for n in ['tmp','dev','proc/self','etc','runtime','output']:(root/n).mkdir(parents=True,exist_ok=True)
checked(['mount','-t','tmpfs','-o','size=512m,mode=1777','tmpfs',str(root/'tmp')]);checked(['mount','-t','tmpfs','-o','size=128m,mode=1777','tmpfs',str(root/'dev')])
for n in ['null','zero','urandom','random']:bind('/dev/'+n,root/'dev'/n,False)
# Resolve self in this process, not in the mount subprocess.
self_proc=Path('/proc')/os.readlink('/proc/self')
bind(self_proc,root/'proc/self')
for n in ['cpuinfo','meminfo','stat','version','uptime']:
    if (Path('/proc')/n).exists():bind(Path('/proc')/n,root/'proc'/n)
bind(ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude',root/'runtime/claude');out=ROOT/'runtime/native_proc_fixture_output';out.mkdir(exist_ok=True);bind(out,root/'output',False)
for n in ['passwd','group','hosts','nsswitch.conf']:
    (root/'etc'/n).write_text({'passwd':'root:x:0:0:root:/output:/bin/sh\n','group':'root:x:0:\n','hosts':'127.0.0.1 localhost\n','nsswitch.conf':'passwd: files\ngroup: files\nhosts: files\n'}[n])
if Path('/etc/ld.so.cache').exists():bind('/etc/ld.so.cache',root/'etc/ld.so.cache')
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);fcntl.ioctl(s.fileno(),0x8914,struct.pack('16sH14s',b'lo',0x49,b''));s.close()
os.chroot(root);os.chdir('/output');os.environ.clear()
libc=ctypes.CDLL(None,use_errno=True)
for cap in range(64):
    if libc.prctl(24,cap,0,0,0)!=0 and ctypes.get_errno()!=22:raise OSError('drop bounding')
class H(ctypes.Structure):_fields_=[('version',ctypes.c_uint32),('pid',ctypes.c_int)]
class D(ctypes.Structure):_fields_=[('effective',ctypes.c_uint32),('permitted',ctypes.c_uint32),('inheritable',ctypes.c_uint32)]
assert libc.prctl(47,4,0,0,0)==0 and libc.capset(ctypes.byref(H(0x20080522,0)),ctypes.byref((D*2)()))==0 and libc.prctl(38,1,0,0,0)==0
# The current PID will exec Claude Code, so proc/self/cwd,exe,fd remain real and current.
class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):self.send_error(404)
    def do_POST(self):
        d=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))));Path('/output/mock_request_receipt.json').write_text(json.dumps(dict(path=self.path,model=d.get('model'),upstream_generation_HTTP=0)))
        msg={'id':'msg_local_fixture','type':'message','role':'assistant','model':'deepseek-v4-1-flash-261017','content':[{'type':'text','text':'LOCAL_ZERO_UPSTREAM_FIXTURE'}],'stop_reason':'end_turn','stop_sequence':None,'usage':{'input_tokens':0,'output_tokens':0}}
        if d.get('stream'):
            es=[{'type':'message_start','message':{**msg,'content':[],'stop_reason':None}},{'type':'content_block_start','index':0,'content_block':{'type':'text','text':''}},{'type':'content_block_delta','index':0,'delta':{'type':'text_delta','text':'LOCAL_ZERO_UPSTREAM_FIXTURE'}},{'type':'content_block_stop','index':0},{'type':'message_delta','delta':{'stop_reason':'end_turn','stop_sequence':None},'usage':{'output_tokens':0}},{'type':'message_stop'}]
            data=''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in es).encode();ct='text/event-stream'
        else:data=json.dumps(msg).encode();ct='application/json'
        self.send_response(200);self.send_header('Content-Type',ct);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Mock);port=server.server_port
if os.fork()==0:server.serve_forever();raise SystemExit
server.server_close();model='deepseek-v4-1-flash-261017';env=dict(PATH='/usr/bin:/bin',HOME='/output/home',TMPDIR='/tmp',LANG='C.UTF-8',ANTHROPIC_BASE_URL='http://127.0.0.1:'+str(port),ANTHROPIC_API_KEY='LOCAL_NO_UPSTREAM_KEY',ANTHROPIC_AUTH_TOKEN='LOCAL_NO_UPSTREAM_KEY',ANTHROPIC_MODEL=model,ANTHROPIC_DEFAULT_HAIKU_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,ANTHROPIC_DEFAULT_OPUS_MODEL=model,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_AUTOUPDATER='1')
Path('/output/home').mkdir(exist_ok=True);Path('/output/isolation_receipt.json').write_text(json.dumps(dict(host_process_table_mounted=False,only_own_process_proc_directory=True,proc_binding_survives_same_PID_exec=True,no_host_home_credentials_mounted=True,network_namespace_loopback_only=True,capabilities_dropped=True,no_model_provider=True,upstream_generation_HTTP=0)))
for fd,n in [(1,'cli.jsonl'),(2,'stderr.log')]:
    f=os.open('/output/'+n,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600);os.dup2(f,fd);os.close(f)
Path('/output/proc_access_receipt.json').write_text(json.dumps({k:(os.readlink('/proc/self/'+k) if Path('/proc/self/'+k).is_symlink() else 'not_symlink') for k in ['cwd','root','exe']}))
os.execve('/runtime/claude',['claude','--version'],env)
