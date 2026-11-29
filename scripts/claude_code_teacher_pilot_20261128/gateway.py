"""Credential-owning UNIX broker: exact native Anthropic forwarding, DS-only, hard25 HTTP."""
from pathlib import Path
from collections import Counter
import fcntl,gzip,hashlib,http.server,json,socketserver,threading,time,urllib.request,urllib.error
from urllib.parse import urlsplit,parse_qsl
MODEL='deepseek-v4-1-flash-261017';LIMIT=25
class UnixHTTP(socketserver.ThreadingMixIn,socketserver.UnixStreamServer):daemon_threads=True
def dump(p,x):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def start(root,run):
    root=Path(root);run=Path(run);cfg=json.loads(Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121/config.json').read_text());key=Path(cfg['key_file']).read_text().strip();base=cfg['base_url'].rstrip('/');lock=threading.Lock();folder=run/'gateway';folder.mkdir(exist_ok=True);sock=run/'gateway.sock'
    if sock.exists():sock.unlink()
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def reply(self,code,obj):
            b=json.dumps(obj).encode();self.send_response(code);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
        def do_GET(self):self.reply(404,{'error':{'type':'not_found_error','message':'Only task-bound generation is allowed'}})
        def do_POST(self):
            parsed=urlsplit(self.path);query=parse_qsl(parsed.query)
            if parsed.path!='/v1/messages' or any(k!='beta' or v not in ['true','false'] for k,v in query):return self.reply(403,{'error':{'type':'permission_error','message':'Endpoint disabled; no upstream call'}})
            try:payload=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
            except Exception:return self.reply(400,{'error':{'type':'invalid_request_error','message':'Invalid JSON'}})
            if payload.get('model')!=MODEL:return self.reply(403,{'error':{'type':'permission_error','message':'Model differs from frozen DS binding'}})
            with lock, (folder/'counter.lock').open('a+') as f:
                fcntl.flock(f,fcntl.LOCK_EX);countpath=folder/'counter.json';state=json.loads(countpath.read_text()) if countpath.exists() else dict(attempts=0,limit=LIMIT)
                if state['attempts']>=LIMIT or (root/'STOP').exists() or (run/'STOP').exists():return self.reply(429,{'error':{'type':'rate_limit_error','message':'Hard task budget reached; no upstream request'}})
                state['attempts']+=1;state['updated_at']=time.time();dump(countpath,state);index=state['attempts']
            requestdir=folder/('request_%02d'%index);requestdir.mkdir(exist_ok=False);original=payload.copy()
            # Keep native Messages API and fields, pin the authorized output/thinking controls.
            payload['max_tokens']=32768;payload['thinking']={'type':'enabled','budget_tokens':16384};payload['reasoning_effort']='high'
            raw=json.dumps(payload,ensure_ascii=False).encode();(requestdir/'request.json.gz').write_bytes(gzip.compress(raw));dump(requestdir/'request_metadata.json',dict(index=index,model=MODEL,path='/v1/messages',max_tokens=payload['max_tokens'],thinking=payload['thinking'],reasoning_effort='high',stream=payload.get('stream'),original_max_tokens=original.get('max_tokens'),original_thinking=original.get('thinking'),message_count=len(payload.get('messages',[])),tools=len(payload.get('tools',[])),upstream_endpoint_sha256=hashlib.sha256((base+'/v1/messages').encode()).hexdigest()))
            headers={'Authorization':'Bearer '+key,'x-api-key':key,'anthropic-version':self.headers.get('anthropic-version','2023-06-01'),'Content-Type':'application/json'}
            if self.headers.get('anthropic-beta'):headers['anthropic-beta']=self.headers['anthropic-beta']
            started=time.time();req=urllib.request.Request(base+'/v1/messages',data=raw,headers=headers)
            try:
                response=urllib.request.urlopen(req,timeout=900);status=response.status
            except urllib.error.HTTPError as e:response=e;status=e.code
            except Exception as e:
                dump(requestdir/'result.json',dict(status='transport_failure',type=type(e).__name__,seconds=time.time()-started,usage_unknown=True));return self.reply(502,{'error':{'type':'api_error','message':'Bound gateway transport failed; attempt counted'}})
            content_type=response.headers.get('Content-Type','application/json');self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Connection','close');self.end_headers();types=Counter();models=set();reasoning_chars=0;usage={};body=bytearray();client_closed=False
            with (requestdir/'response.raw').open('wb') as out:
                while True:
                    data=response.readline()
                    if not data:break
                    out.write(data);out.flush();body.extend(data)
                    if not client_closed:
                        try:self.wfile.write(data);self.wfile.flush()
                        except (BrokenPipeError,ConnectionResetError):client_closed=True
                    line=data.strip()
                    if line.startswith(b'data:'):
                        try:
                            d=json.loads(line[5:]);types[d.get('type','unknown')]+=1
                            if d.get('message',{}).get('model'):models.add(d['message']['model'])
                            delta=d.get('delta',{});reasoning_chars+=len(delta.get('thinking',''));usage.update(d.get('usage',{}));usage.update(d.get('message',{}).get('usage',{}))
                        except Exception:pass
            if 'event-stream' not in content_type:
                try:
                    d=json.loads(body);models.add(d.get('model',''));usage=d.get('usage',{});types.update(x.get('type') for x in d.get('content',[]));reasoning_chars=sum(len(x.get('thinking','')) for x in d.get('content',[]) if x.get('type')=='thinking')
                except Exception:pass
            models.discard('');valid=bool(models) and models<={'deepseek-v4.1-flash-1017','deepseek-v4-1-flash-261017'}
            if status<400 and not valid:(run/'STOP').write_text('Upstream model not positively verified; no further requests')
            dump(requestdir/'result.json',dict(http_status=status,seconds=time.time()-started,response_bytes=len(body),event_types=dict(types),response_models=sorted(models),response_model_matches_binding=valid,reasoning_chars=reasoning_chars,usage=usage,client_closed=client_closed,upstream_attempt_counted=True))
    server=UnixHTTP(str(sock),Handler);sock.chmod(0o666);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();return server
