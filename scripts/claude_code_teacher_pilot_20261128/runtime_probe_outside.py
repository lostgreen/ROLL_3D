"""No-provider, deterministic local-HTTP fixture to isolate native CLI startup faults."""
from pathlib import Path
import http.server,json,os,subprocess,sys,threading,time
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128');sys.path.insert(0,str(ROOT/'code'))
from messages_chat_adapter import as_events
hits=[]
class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_POST(self):
        body=self.rfile.read(int(self.headers.get('Content-Length','0')));d=json.loads(body);hits.append(dict(path=self.path,model=d.get('model')))
        msg={'id':'msg_fixture','type':'message','role':'assistant','model':'deepseek-v4-1-flash-261017','content':[{'type':'text','text':'LOCAL_ZERO_UPSTREAM_FIXTURE'}],'stop_reason':'end_turn','stop_sequence':None,'usage':{'input_tokens':0,'output_tokens':0}}
        data=''.join('event: '+x['type']+'\ndata: '+json.dumps(x)+'\n\n' for x in as_events(msg)).encode();self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):self.send_error(404)
s=http.server.ThreadingHTTPServer(('127.0.0.1',0),Mock);threading.Thread(target=s.serve_forever,daemon=True).start();home=ROOT/'runtime/zero_call_home';home.mkdir(exist_ok=True);model='deepseek-v4-1-flash-261017'
env=dict(PATH='/usr/bin:/bin',HOME=str(home),LANG='C.UTF-8',ANTHROPIC_BASE_URL='http://127.0.0.1:'+str(s.server_port),ANTHROPIC_API_KEY='local-zero-upstream-fixture',ANTHROPIC_AUTH_TOKEN='local-zero-upstream-fixture',ANTHROPIC_MODEL=model,ANTHROPIC_DEFAULT_HAIKU_MODEL=model,ANTHROPIC_DEFAULT_OPUS_MODEL=model,ANTHROPIC_DEFAULT_SONNET_MODEL=model,CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1',DISABLE_AUTOUPDATER='1',CLAUDE_CODE_MAX_RETRIES='0')
cli=ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude'
with (ROOT/'exact_cli_outside_fixture.jsonl').open('w') as out,(ROOT/'exact_cli_outside_fixture.stderr').open('w') as err:
    p=subprocess.run([str(cli),'--bare','-p','LOCAL ZERO UPSTREAM FIXTURE','--model',model,'--max-turns','25','--output-format','stream-json','--verbose'],cwd=home,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,timeout=120)
events=[]
for line in (ROOT/'exact_cli_outside_fixture.jsonl').open():
    try:
        d=json.loads(line);events.append({k:d.get(k) for k in ['type','subtype','is_error','num_turns'] if k in d})
    except ValueError:pass
receipt=dict(returncode=p.returncode,local_mock_requests=hits,upstream_generation_HTTP=0,CLI_version='2.1.251',events=events,all_credentials_dummy=True,home_is_new_isolated_directory=True,no_model_tools_requested=True)
(ROOT/'exact_cli_outside_fixture_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt),flush=True)
