#!/usr/bin/env python3
"""Extract public observed DS render images for offline comparison only, never model input."""
import base64,hashlib,io,json,pathlib,tarfile
import zstandard
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'reference_outputs';O.mkdir(exist_ok=True)
old=R/'qwen_tasks/reference_outputs'
if old.exists():
 for p in old.iterdir():
  if not (O/p.name).exists():p.rename(O/p.name)
 if not list(old.iterdir()):old.rmdir()
manifest=json.loads((R/'qwen_tasks/manifest.json').read_text());inv=json.loads((R/'inventory/all_records.json').read_text());out=[]
def blocks(v):
 if isinstance(v,list):
  for x in v:yield from blocks(x)
 elif isinstance(v,dict):
  if v.get('type')=='image_url':
   u=v.get('image_url',{});u=u.get('url','') if isinstance(u,dict) else u
   if u.startswith('data:image/') and ';base64,' in u:yield u.split(';')[0][5:],base64.b64decode(u.split(',',1)[1])
  else:
   for x in v.values():yield from blocks(x)
for task in manifest:
 group=task['source_group'];rows=[x for x in inv if x['group']==group and x['kind']!='task'];byshard={}
 for x in rows:byshard.setdefault(x['shard'],{})[x['row']]=x
 observed=[]
 for shard,targets in byshard.items():
  with (R/'shards'/shard).open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,io.TextIOWrapper(z) as txt:
   for n,line in enumerate(txt):
    if n not in targets:continue
    j=json.loads(line);calls={}
    for mi,m in enumerate(j['messages']):
     for c in m.get('tool_calls',[]):
      a=c.get('function',{}).get('arguments',{})
      try:a=json.loads(a) if isinstance(a,str) else a
      except:a={}
      p=a.get('file_path','') if isinstance(a,dict) else ''
      if c.get('function',{}).get('name')=='Read' and p.startswith('/workspace/output/') and p.endswith(('.png','.jpg','.jpeg')):calls[c['id']]=(p,mi)
     if m['role']=='tool' and m.get('tool_call_id') in calls:
      bs=list(blocks(m.get('content')))
      if len(bs)==1:
       p,ai=calls[m['tool_call_id']];observed.append({'record':j['id'],'message_index':mi,'Read_assistant_index':ai,'path':p,'tool_call_id':m['tool_call_id'],'mime':bs[0][0],'raw':bs[0][1]})
 selected=next((x for x in reversed(observed) if pathlib.Path(x['path']).name=='final.png'),observed[-1] if observed else None);d=O/task['task_id'];d.mkdir(exist_ok=True)
 if selected:
  raw=selected.pop('raw');ext='jpg' if selected['mime']=='image/jpeg' else 'png';name='public_ds_observed.'+ext;(d/name).write_bytes(raw);info={'task_id':task['task_id'],'source_group':group,**selected,'file':name,'sha256':hashlib.sha256(raw).hexdigest(),'observed_output_Read_images':len(observed),'status':'Public selected winner trajectory; observed Read image only. A final.png path is evidence of a named render, not independent verification of final correctness. Never include in model inputs.'}
 else:info={'task_id':task['task_id'],'source_group':group,'status':'No unambiguous output image found; no replacement invented.'}
 (d/'observation_manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=2));out.append(info);print('REFERENCE_OUTPUT',task['task_id'],selected['path'] if selected else 'none',flush=True)
(O/'manifest.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
with tarfile.open(R/'public_ds_reference_outputs.tar.gz','w:gz') as tar:tar.add(O,arcname='reference_outputs')
print('DONE_REFERENCE_OUTPUTS',(R/'public_ds_reference_outputs.tar.gz').stat().st_size,flush=True)
