"""Offline deterministic budget/model guard checks. ZERO upstream HTTP."""
from pathlib import Path
import io,json,tempfile,http.client,socket,time
from unittest.mock import patch
import native_gateway as g
def main():
    real_read=Path.read_text;calls=[]
    def read(p,*a,**kw):
        if str(p)=='/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121/config.json':return json.dumps(dict(key_file='/LOCAL_FIXTURE_FAKE_KEY',base_url='https://fixture.invalid'))
        if str(p)=='/LOCAL_FIXTURE_FAKE_KEY':return 'LOCAL_FIXTURE_FAKE_KEY'
        return real_read(p,*a,**kw)
    class R(io.BytesIO):status=200;headers={'Content-Type':'text/event-stream'}
    def upstream(req,**kw):
        calls.append(req.full_url)
        data={'type':'message_start','message':{'model':'deepseek-v4.1-flash-1017','usage':{'input_tokens':0}}}
        return R(('data: '+json.dumps(data)+'\n\ndata: '+json.dumps({'type':'message_stop'})+'\n\n').encode())
    class C(http.client.HTTPConnection):
        def connect(self):self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.connect(str(sock))
    def post(body,path='/v1/messages?beta=true'):
        c=C('localhost',timeout=4);c.request('POST',path,json.dumps(body),{'Content-Type':'application/json'});r=c.getresponse();code=r.status;r.read();c.close();return code
    with tempfile.TemporaryDirectory(prefix='factory-budget-zero-http-') as temp,patch.object(Path,'read_text',read),patch.object(g.urllib.request,'urlopen',upstream):
        root=Path(temp);run=root/'scene';run.mkdir();sock=run/'gateway.sock';server=g.start(root,run)
        try:
            denied=post({'model':'not-bound-model'});wrongpath=post({'model':g.MODEL},'/v1/chat/completions')
            statuses=[post({'model':g.MODEL,'max_tokens':128000,'stream':True,'messages':[]}) for _ in range(26)]
            count=json.loads((run/'gateway/counter.json').read_text())['attempts']
            assert denied==403 and wrongpath==403 and statuses==[200]*25+[429] and count==25 and len(calls)==25
            for i in range(25):
                meta=json.loads((run/'gateway'/('request_%02d'%(i+1))/'request_metadata.json').read_text());assert meta['max_tokens']==128000 and meta['inference_fields_modified'] is False
            result=dict(zero_upstream_HTTP=True,simulated_calls=len(calls),wrong_model_denied=denied,wrong_endpoint_denied=wrongpath,accepted_simulated_attempts=25,attempt_26_blocked=statuses[-1],persisted_attempt_count=count,native_inference_fields_preserved=True)
        finally:server.shutdown();server.server_close()
    print(json.dumps(result))
if __name__=='__main__':main()
