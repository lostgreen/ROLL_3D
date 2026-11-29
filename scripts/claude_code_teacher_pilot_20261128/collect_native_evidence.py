"""Read-only aggregation of native CLI events and broker image receipts."""
from pathlib import Path
import json
def collect(run):
    run=Path(run);expected={ref['sha256'] for row in json.loads((run.parents[1]/'factory_protocol.json').read_text())['rows'] if row['id']==run.name for ref in row['reference_images']}
    expected_paths=set(json.loads((run/'task/input.json').read_text())['reference_images']);read_paths=set()
    seen=set();requests=list((run/'gateway').glob('request_*/native_image_receipt.json'))
    for p in requests:
        try:
            d=json.loads(p.read_text());seen.update(d.get('image_sha256',[]));read_paths.update(x['path'] for x in d.get('successful_native_Read_image_results',[]))
        except (OSError,ValueError):pass
    calls={};returned=set();images_returned=set();terminal=None;turns=0
    stream=run/'output/claude-code.jsonl'
    if stream.exists():
        with stream.open() as f:
            for line in f:
                try:event=json.loads(line)
                except ValueError:continue
                if event.get('type')=='result':terminal={k:event.get(k) for k in ['subtype','is_error','num_turns']}
                if event.get('type')=='assistant':turns+=1
                msg=event.get('message',{});content=msg.get('content',[])
                if not isinstance(content,list):continue
                for c in content:
                    if not isinstance(c,dict):continue
                    if c.get('type')=='tool_use':calls[c['id']]={'name':c.get('name'),'file_path':c.get('input',{}).get('file_path')}
                    if c.get('type')=='tool_result' and not c.get('is_error',False):
                        returned.add(c.get('tool_use_id'))
                        if isinstance(c.get('content'),list) and any(isinstance(i,dict) and i.get('type')=='image' for i in c['content']):images_returned.add(c.get('tool_use_id'))
    mcp=[calls[k]['name'] for k in returned if k in calls and calls[k]['name'].startswith('mcp__blender__')]
    return dict(both_reference_images_received=bool(expected_paths) and (expected_paths<=read_paths or expected<=seen),reference_paths_received=sorted(expected_paths&read_paths),reference_hashes_expected=len(expected),reference_hashes_received=len(expected&seen),native_image_encoding='CLI may reencode; path/tool-ID association retained',native_read_images=[calls[k]['file_path'] for k in images_returned if k in calls],official_blender_tool_roundtrip=bool(mcp),successful_MCP_tool_names=mcp,assistant_events=turns,upstream_requests=len(requests),terminal=terminal)
if __name__=='__main__':
    import sys
    print(json.dumps(collect(Path(sys.argv[1])),indent=2))
