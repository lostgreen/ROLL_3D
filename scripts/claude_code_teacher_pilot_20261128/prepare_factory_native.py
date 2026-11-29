"""Assemble public Factory-native inputs/configuration, without ROLL MCP or model calls."""
from pathlib import Path
import hashlib,json,shutil,tarfile
ROOT=Path('/data/zgw/claude_code_teacher_pilot_20261128')
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
src=ROOT/'runtime/blenderworld_public';src.mkdir(exist_ok=True)
with tarfile.open(ROOT/'blenderworld_public_runtime.tar.gz') as t:
    assert all(m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts for m in t.getmembers());t.extractall(src)
assert sha(src/'mcp_bridge.py')=='de31d51e489cda3a54fb226db0107604682c038f7b58f67e1dc708c25690c046'
assert sha(src/'blender_startup.py')=='600e5f3c0e5c7504673bb43f0f1e31a17253d9cd9b03886a35b730ab92d60703'
(src/'mcp_bridge.py').chmod(0o755)
rows=[]
for row in json.loads((ROOT/'manifest.json').read_text())['rows']:
    sid=row['id'];task=ROOT/'factory_runs'/sid/'task';out=task.parent/'output';task.mkdir(parents=True,exist_ok=True);out.mkdir(exist_ok=True)
    old=ROOT/'runs'/sid/'task';source=json.loads((old/'public_task.json').read_text());shutil.copyfile(old/'initial.blend',task/'initial.blend')
    refs=[]
    for item in row['reference_images']:
        p=old/Path(item['path']).name;shutil.copyfile(p,task/p.name);assert sha(task/p.name)==item['sha256'];refs.append({'path':'/task/'+p.name,'sha256':item['sha256']})
    public={'backend':'blender','task_prompt':source['instruction'],'reference_images':[x['path'] for x in refs],'initial_blend':'/task/initial.blend','public_camera_protocol':source['public_camera_protocol'],'initial_scene_instruction':'Open /task/initial.blend in Blender before modifying or querying the scene. It is the frozen empty-geometry S0 with the public cameras/lights. Read both reference image files. Preserve the task evidence; final output should remain editable and renderable.'}
    dump(task/'input.json',public);dump(task/'mcp.json',{'mcpServers':{'blender':{'command':'/usr/local/bin/bw-blender-mcp','args':[],'env':{'BLENDER_MCP_DISABLE_TELEMETRY':'1'}}}})
    (task/'runtime_instruction_suffix.txt').write_text('\n\nPreinstalled Blender runtime: Blender 4.2.10 LTS and Blender-MCP are installed. Use the `mcp__blender` tools and Python (`bpy`) scripts to construct geometry, inspect the scene hierarchy, and render views.')
    rows.append({**row,'task_root':str(task),'output_root':str(out),'input_sha256':sha(task/'input.json'),'mcp_config_sha256':sha(task/'mcp.json'),'original_bridge_unmodified':True,'ROLL_MCP_or_context_injected':False})
config=dict(protocol='two_native_harnesses_v1',model='deepseek-v4-1-flash-261017',response_model_required='deepseek-v4.1-flash-1017',cli_version='2.1.251',cli_path=str(ROOT/'runtime/sdk_2_1_251/claude_agent_sdk/_bundled/claude'),blender_version='4.2.10',blender_source_commit='dd4f3571faed4ed45cc720ac94835534b9f67836',factory_source_commit='a4e50136f4b971c00cac5fb7fbe1d481fe0d1f07',image_digest_verified=False,image_note='Public configuration reconstruction; author private image digest is not published in configs/paper.toml.',max_cli_turns=25,max_generation_HTTP_attempts=25,inference_body_modifications=False,allowed_tools=['Read','Write','Edit','Bash','mcp__blender'],extra_tools_whitelist_flag=False,transport='native_Anthropic_Messages_only',chat_fallback_allowed=False,env={'AGENT_CONTEXT_WINDOW_TOKENS':'1000000','CLAUDE_CODE_AUTO_COMPACT_WINDOW':'393216','LLM_MAX_OUTPUT_TOKENS':'128000','CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC':'1'},removed_stale_overrides=['DISABLE_AUTO_COMPACT','DISABLE_COMPACT','CLAUDE_CODE_MAX_OUTPUT_TOKENS','MAX_THINKING_TOKENS','CLAUDE_CODE_EFFORT_LEVEL','ENABLE_TOOL_SEARCH'],system_prompt_source='P08-A + original runtime_instruction_suffix + original delivery suffix',no_new_qwen=True,baseline='Reuse historical ROLL DS5/Qwen only',rows=rows)
dump(ROOT/'factory_protocol.json',config);dump(ROOT/'factory_queue_status.json',dict(state='assembled_waiting_validated_dependencies',queued=[x['id'] for x in rows],completed=[],active=None,generation_HTTP_attempts=0));print(json.dumps(dict(prepared=len(rows),protocol=config['protocol'],native_MCP_source_verified=True,no_model_calls=True)))
