"""Compare genuine Read against a deterministic mock, outside chroot, ZERO provider."""
from pathlib import Path
import http.server,json,os,subprocess,threading,sys,hashlib,base64
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');sys.path.insert(0,str(ROOT/'code'))
from messages_chat_adapter import as_events
hits=[];images=set()
def walk(x):
    if isinstance(x,dict):
        if x.get('type')=='image' and x.get('source',{}).get('type')=='base64':images.add(hashlib.sha256(base64.b64decode(x['source']['data'])).hexdigest())
        for v in x.values():walk(v)
    elif isinstance(x,list):
        for v in x:walk(v)
class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_POST(self):
        d=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))));walk(d);hits.append(1)
        content=[dict(type='tool_use',id='local_read',name='Read',input={'file_path':str(ROOT/'factory_runs/scene_001/task/reference_0.jpg')})] if len(hits)==1 else [dict(type='text',text='LOCAL_NO_PROVIDER')]
        msg=dict(id='msg_fixture',type='message',role='assistant',model='deepseek-v4-1-flash-261017',content=content,stop_reason='tool_use' if len(hits)==1 else 'end_turn',stop_sequence=None,usage=dict(input_tokens=0,output_tokens=0))
        data=''.join('event: '+x['type']+'\ndata: '+json.dumps(x)+'\n\n' for x in as_events(msg)).encode();self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):self.send_error(404)
s=http.server.ThreadingHTTPServer(('127.0.0.1',0),Mock);threading.Thread(target=s.serve_forever,daemon=True).start()
home=ROOT/'runtime/read_outside_home';home.mkdir(exist_ok=True);model='deepseek-v4-1-flash-261017';env=dict(PATH='/usr/bin:/bin',HOME=str(home),LANG='C.UTF-8',ANTHROPIC_BASE_URL='http://127.0.0.1:'+str(s.server_port),ANTHROPIC_API_KEY='LOCAL_NO_PROVIDER',ANTHROPIC_AUTH_TOKEN='LOCAL_NO_PROVIDER',ANTHROPIC_MODEL=model,ANTHROPIC_DEFAULT_HAIKU_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,ANTHROPIC_DEFAULT_OPUS_MODEL=model,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_AUTOUPDATER='1')
with (home/'cli.jsonl').open('w') as out,(home/'stderr.log').open('w') as err:
    p=subprocess.run([str(ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude'),'--bare','-p','LOCAL NO PROVIDER FIXTURE','--model',model,'--allowedTools','Read','--add-dir',str(ROOT/'factory_runs/scene_001/task'),'--max-turns','25','--output-format','stream-json','--verbose'],cwd=home,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=120)
result=[]
for line in (home/'cli.jsonl').read_text().splitlines():
    e=json.loads(line);c=e.get('message',{}).get('content',[])
    if not isinstance(c,list):continue
    for x in c:
        if x.get('type')=='tool_result':result.append(dict(error=x.get('is_error',False),content_kind=type(x.get('content')).__name__,error_text=str(x.get('content'))[:150] if x.get('is_error') else None))
d=dict(returncode=p.returncode,local_mock_requests=len(hits),upstream_generation_HTTP=0,image_sha256=sorted(images),read_results=result);(ROOT/'native_read_outside_receipt.json').write_text(json.dumps(d,indent=2)+'\n');print(json.dumps(d))
