"""Isolated native Chat transport preserving provider reasoning without SSE."""
from pathlib import Path
import copy,gzip,hashlib,json,time,urllib.request,urllib.error
def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def invoke(base_url,key,payload,folder,timeout=900):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    payload=copy.deepcopy(payload);assert 'input' not in payload
    payload['stream']=False;payload.pop('stream_options',None)
    wire=json.dumps(payload,ensure_ascii=False).encode();digest=hashlib.sha256(wire).hexdigest()
    with gzip.open(folder/'request.json.gz','wb') as f:f.write(wire)
    started=time.monotonic();dump(folder/'attempt.json',dict(started_at=time.time(),request_sha256=digest,transport='native_chat_nonstream_v1'))
    request=urllib.request.Request(base_url.rstrip('/')+'/v1/chat/completions',data=wire,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request,timeout=timeout) as response:native=json.load(response)
        if native.get('error'):raise RuntimeError(str(native['error'])[:250])
        choice=native['choices'][0];message=choice['message'];usage=native.get('usage') or {}
        assert message.get('role')=='assistant'
        dump(folder/'response.json',native);dump(folder/'assistant.json',message)
        details=usage.get('prompt_tokens_details') or {}
        record=dict(http_status=200,response_model=native.get('model'),finish_reason=choice.get('finish_reason'),seconds=round(time.monotonic()-started,3),first_event_seconds=None,first_content_delta_seconds=None,input_tokens=usage.get('prompt_tokens'),cached_tokens=details.get('cached_tokens'),output_tokens=usage.get('completion_tokens'),reasoning_tokens=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens'),usage=usage,request_sha256=digest,transport='native_chat_nonstream_v1')
        dump(folder/'metadata.json',record);return message,record
    except Exception as exc:
        if isinstance(exc,urllib.error.HTTPError):(folder/'http_error.txt').write_text(exc.read().decode(errors='replace').replace(key,'[redacted]'))
        dump(folder/'failure.json',dict(type=type(exc).__name__,message=str(exc).replace(key,'[redacted]')[:350],http_status=getattr(exc,'code',None),seconds=time.monotonic()-started,usage_known=False,automatic_retries=0))
        raise RuntimeError(str(exc).replace(key,'[redacted]')[:350]) from None
