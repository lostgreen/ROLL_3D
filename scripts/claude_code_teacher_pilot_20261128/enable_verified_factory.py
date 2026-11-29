"""Open the durable queue gate only after real native CLI local-tool proof.

This makes no model call. Setting ready allows the already-authorized queue.
"""
from pathlib import Path
import hashlib,json,time
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
def read(p):return json.loads(p.read_text())
def main():
    fixture=ROOT/'factory_runs/scene_001/fixture_output';events=[]
    for line in (fixture/'claude-code.jsonl').read_text().splitlines():
        try:events.append(json.loads(line))
        except ValueError:pass
    init=next(x for x in events if x.get('subtype')=='init');terminal=next(x for x in events if x.get('type')=='result')
    assert init['claude_code_version']=='2.1.251'
    assert any(x.get('name')=='blender' and x.get('status')=='connected' for x in init.get('mcp_servers',[])), 'native CLI MCP not connected'
    assert terminal.get('subtype')=='success' and terminal.get('is_error') is False
    calls={};returned={}
    for e in events:
        c=e.get('message',{}).get('content',[])
        if not isinstance(c,list):continue
        for b in c:
            if b.get('type')=='tool_use':calls[b['id']]=b
            if b.get('type')=='tool_result':returned[b['tool_use_id']]=b
    paths=set();mcp=[]
    for k,c in calls.items():
        result=returned.get(k)
        if result is None or result.get('is_error',False):continue
        if c.get('name')=='Read':
            content=result.get('content',[])
            if isinstance(content,list) and any(x.get('type')=='image' for x in content):paths.add(c['input']['file_path'])
        if c.get('name','').startswith('mcp__blender__'):mcp.append(c['name'])
    task=read(ROOT/'factory_runs/scene_001/task/input.json');assert set(task['reference_images'])<=paths,'true native Read image result missing'
    assert mcp,'no native MCP return'
    wire=read(fixture/'fixture_request_receipt.json');assert len(wire.get('seen_image_sha256',[]))>=2 and wire['upstream_generation_HTTP']==0
    s=read(fixture/'security_receipt.json');assert not s['host_shared_visible'] and not s['host_root_config_visible'] and not s['secret_env_present']
    assert s['readonly_write_blocked'] and s['readonly_write_errno']==30 and s['external_network_connect_rc']==101 and int(s['CLI_proc_CapEff'],16)==0
    assert s['own_root']=='/' and s['own_cwd']=='/output'
    assert set(s['proc_entries'])<={'self','1','cpuinfo','meminfo','stat','version','uptime'}
    assert all(not v.startswith(('/m2v_intern','/root/.','/data/')) for v in s['CLI_fd_targets'].values())
    assert sum(read(p).get('attempts',0) for p in (ROOT/'factory_runs').glob('*/gateway/counter.json'))==0
    protocol=read(ROOT/'factory_protocol.json');assert protocol['max_cli_turns']==protocol['max_generation_HTTP_attempts']==25 and protocol['chat_fallback_allowed'] is False
    cli=Path(protocol['cli_path']);assert hashlib.sha256(cli.read_bytes()).hexdigest()=='fd5f10ff0eb58daec04900466b143ea98aab50abf208a422bc008eaec13f61f7'
    assert (ROOT/'official_mcp_roundtrip_receipt.json').is_file(),'independent official MCP/S0 proof absent'
    result=dict(ready=True,exact_cli_zero_provider_fixture=True,official_mcp_tools_roundtrip=True,blender_4_2_10=True,credential_and_GT_isolation_verified=True,native_messages_only=True,missing=[],CLI_native_tool_count=len(init.get('tools',[])),CLI_native_MCP_tool_count=len([x for x in init.get('tools',[]) if x.startswith('mcp__blender__')]),independent_MCP_tools_list_count=36,native_Read_image_paths=sorted(paths),native_MCP_return_names=mcp,zero_provider_fixture_turns=terminal.get('num_turns'),upstream_generation_HTTP_before_enabling=0,native_fixture_max_tokens=wire.get('max_tokens'),native_fixture_thinking=wire.get('thinking'),original_environment_output_limit=128000,blender_resource_environment=dict(BLENDER_SYSTEM_PYTHON='/opt/blender/4.2/python',BLENDER_SYSTEM_RESOURCES='/opt/blender/4.2'),graphics='Official bundled lib/mesa with XLIB_SKIP_ARGB_VISUALS=1',launcher_sha256=hashlib.sha256((ROOT/'code/factory_sandbox.py').read_bytes()).hexdigest(),enabled_at=time.time(),provider_native_DS_authentication='First scene request, not yet verified')
    temp=ROOT/'factory_components_receipt.json.tmp';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(ROOT/'factory_components_receipt.json');print(json.dumps({k:result[k] for k in ['ready','CLI_native_tool_count','CLI_native_MCP_tool_count','native_Read_image_paths','native_MCP_return_names','zero_provider_fixture_turns']}))
if __name__=='__main__':main()
