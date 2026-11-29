"""Small redacted deployment evidence, no raw responses or credential reads."""
from pathlib import Path
import json,hashlib,time,os
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
def read(p):return json.loads(p.read_text()) if p.exists() else None
def main():
    protocol=read(ROOT/'factory_protocol.json');scenes=[]
    for row in protocol['rows']:
        sid=row['id'];run=ROOT/'factory_runs'/sid;results=[]
        for p in sorted((run/'gateway').glob('request_*/result.json')):
            d=read(p);results.append({k:d.get(k) for k in ['http_status','status','seconds','response_models','response_model_matches_binding','reasoning_chars','usage','usage_unknown'] if k in d})
        count=(read(run/'gateway/counter.json') or {}).get('attempts',0)
        scenes.append(dict(id=sid,state=read(run/'status.json'),upstream_generation_HTTP=count,inflight_requests=len(list((run/'gateway').glob('request_*')))-len(results),responses=results,native_observations=read(run/'native_observation_receipt.json'),input_sha256=row['input_sha256'],initial_blend_sha256=hashlib.sha256((run/'task/initial.blend').read_bytes()).hexdigest(),initial_blend_equals_frozen_source=(run/'task/initial.blend').read_bytes()==(ROOT/'runs'/sid/'task/initial.blend').read_bytes()))
    result=dict(snapshot_at=time.time(),instance='100004879',remote_root=str(ROOT),queue=read(ROOT/'factory_queue_status.json'),components=read(ROOT/'factory_components_receipt.json'),model=protocol['model'],CLI_version=protocol['cli_version'],max_cli_turns=25,max_total_upstream_HTTP_attempts_per_task=25,transport=protocol['transport'],chat_fallback=False,new_Qwen_calls=0,old_baselines_reused=True,scenes=scenes,upstream_generation_HTTP=sum(x['upstream_generation_HTTP'] for x in scenes),private_author_image_digest_verified=False,code_sha256={n:hashlib.sha256((ROOT/'code'/n).read_bytes()).hexdigest() for n in ['factory_native_queue.py','factory_sandbox.py','native_gateway.py','collect_native_evidence.py']})
    p=ROOT/'deployment_public_receipt.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(path=str(p),queue_state=result['queue'].get('state'),active=result['queue'].get('active'),controller_pid=result['queue'].get('controller_pid'),ready=result['components'].get('ready'),upstream_generation_HTTP=result['upstream_generation_HTTP'],scenes=[dict(id=x['id'],attempts=x['upstream_generation_HTTP'],state=(x['state'] or {}).get('state'),images=(x['native_observations'] or {}).get('both_reference_images_received'),MCP=(x['native_observations'] or {}).get('official_blender_tool_roundtrip')) for x in scenes])))
if __name__=='__main__':main()
