#!/usr/bin/env python3
"""Recover original task + first unambiguously linked reference Read only. Never executes source."""
import base64,collections,gzip,hashlib,io,json,pathlib,re,tarfile
import zstandard
from PIL import Image,ImageDraw
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'qwen_tasks';O.mkdir(exist_ok=True)
rows=json.loads((R/'qwen_candidate_tasks.json').read_text());inv=json.loads((R/'inventory/all_records.json').read_text())
choices=[(74,'01_single_brass_wall_sconce','单体壁灯：柱形玻璃罩、黄铜支架与护杆，较简单产品对象；按原始需求选取，未查看Teacher质量'),(69,'02_interior_future_bedroom','卧室围护+床/家具/照明的室内空间组合；按原始需求选取，未查看Teacher质量'),(54,'03_complex_chinese_restaurant','餐厅多层室内、密集家具和装饰组合；按原始需求选取，未查看Teacher质量')]
def sha(b):return hashlib.sha256(b).hexdigest()
def args(c):
 a=c.get('function',{}).get('arguments',{})
 try:return json.loads(a) if isinstance(a,str) else a
 except:return {}
def image_blocks(v):
 if isinstance(v,list):
  for x in v:yield from image_blocks(x)
 elif isinstance(v,dict):
  if v.get('type')=='image_url':
   u=v.get('image_url',{});u=u.get('url') if isinstance(u,dict) else u
   if isinstance(u,str) and u.startswith('data:image/') and ';base64,' in u:yield u.split(';',1)[0][5:],base64.b64decode(u.split(',',1)[1])
  elif v.get('type')=='image':
   s=v.get('source',{})
   if s.get('type')=='base64':yield s.get('media_type'),base64.b64decode(s['data'])
  else:
   for x in v.values():yield from image_blocks(x)
manifest=[]
for ci,name,reason in choices:
 group,original_user=rows[ci]
 if ci==64:
  group='cc-ddb2m_ceab9371f4d1654a32f3-main-main'
  with gzip.open(R/'clean'/(group+'-compact_before-0.json.gz'),'rt') as f:original_user=next(m['content'] for m in json.load(f)['messages'] if m['role']=='user')
 rid=group+'-compact_before-0';meta=next(x for x in inv if x['id']==rid);raw=None
 with (R/'shards'/meta['shard']).open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,io.TextIOWrapper(z) as txt:
  for n,line in enumerate(txt):
   if n==meta['row']:raw=json.loads(line);break
 assert raw['id']==rid
 ms=raw['messages'];user=next(m['content'] for m in ms if m['role']=='user');assert user==original_user
 refs=[];call_ids={}
 for mi,m in enumerate(ms):
  for c in m.get('tool_calls',[]):
   a=args(c);path=a.get('file_path','') if isinstance(a,dict) else ''
   if c.get('function',{}).get('name')=='Read' and path.startswith('/workspace/task/reference-'):
    call_ids[c['id']]={'read_message_index':mi,'file_path':path,'tool_call_id':c['id']}
  if m.get('role')=='tool' and m.get('tool_call_id') in call_ids:
   cid=m['tool_call_id'];proof=call_ids[cid]
   if not any(x['source_file_path']==proof['file_path'] for x in refs):
    blocks=list(image_blocks(m.get('content')))
    if len(blocks)==1:refs.append({'source_file_path':proof['file_path'],'tool_call_id':cid,'assistant_message_index':proof['read_message_index'],'tool_result_message_index':mi,'mime':blocks[0][0],'raw':blocks[0][1]})
 required=sorted(set(re.findall(r'/workspace/task/reference-\d+\.(?:png|jpg|jpeg)',user)))
 assert not (set(re.findall(r'/workspace/task/[^\s]+',user))-set(required)), 'Unrecovered extra asset requirement'
 assert required and set(required)==set(x['source_file_path'] for x in refs),(rid,required,[x['source_file_path'] for x in refs])
 d=O/name;d.mkdir(exist_ok=True);images=[]
 for ref in refs:
  b=ref.pop('raw');im=Image.open(io.BytesIO(b));stem=pathlib.Path(ref['source_file_path']).stem
  ext='jpg' if ref['mime']=='image/jpeg' else 'png';(d/(stem+'.released.'+ext)).write_bytes(b)
  im.save(d/(stem+'.png'));converted=(d/(stem+'.png')).read_bytes();original_basename=pathlib.Path(ref['source_file_path']).name
  if original_basename.endswith(('.jpg','.jpeg')):(d/original_basename).write_bytes(b)
  images.append({**ref,'released_representation_file':stem+'.released.'+ext,'released_representation_sha256':sha(b),'input_file':original_basename if original_basename.endswith(('.jpg','.jpeg')) else stem+'.png','input_sha256':sha(b) if original_basename.endswith(('.jpg','.jpeg')) else sha(converted),'width':im.width,'height':im.height,'note':'Exact released initial Read-reference visual representation; original pre-Read PNG bytes/resolution unavailable. Input PNG is lossless re-encoding of released pixels.'})
 task=re.sub(r'<system-reminder>.*?</system-reminder>','',user,flags=re.S).strip()
 (d/'original_user_message.txt').write_text(user);(d/'task.txt').write_text(task)
 info={'task_id':name,'source_group':group,'source_record':rid,'hf_revision':'3e626fae85b9faece48b4e47e7a62d3c688d7244','source_shard':meta['shard'],'source_row_zero_based':meta['row'],'source_user_message_index':next(i for i,m in enumerate(ms) if m['role']=='user'),'source_user_sha256':sha(user.encode()),'selection_reason':reason,'selection_note':'Initial pan candidate rejected: extra_text required scene_spec.md and main had no reference image. Replaced with wall-sconce task with explicitly linked original reference Read.','selection_uses_teacher_outputs':False,'requirements':task,'C':None,'S':None,'F':None,'rubrics_status':'Separate C/S/F rubric fields are not present in published SFT rows; no rubrics invented. Full original user requirements preserved.','reference_images':images,'other_input_assets':'No other public input asset is required by this original user message. No saved camera or original blend file is available. Camera must be inferred from the reference as required by original task.','input_contents':'Original task text + initial reference images only; no Teacher reasoning, actions, code or output renders.','completeness':'Original user task and all referenced reference-N.png visual representations recovered and linked to first Read calls. Original asset PNG bytes before Read are unavailable.'}
 (d/'task.json').write_text(json.dumps(info,ensure_ascii=False,indent=2));manifest.append({k:v for k,v in info.items() if k!='requirements'})
 # Output-only metadata is isolated from Qwen input; no Teacher code is executed or supplied.
 rd=O/'reference_outputs'/name;rd.mkdir(parents=True,exist_ok=True)
 matched=[x for x in inv if x['group']==group and x['kind']!='task'];lastclaim='';code_meta=[]
 for x in matched:
  with gzip.open(R/'clean'/(x['id']+'.json.gz'),'rt') as f:j=json.load(f)
  for mi,m in enumerate(j['messages']):
   if m['role']=='assistant' and isinstance(m.get('content'),str) and m['content'].strip():lastclaim=m['content']
   for c in m.get('tool_calls',[]):
    a=args(c)
    if isinstance(a,dict) and c.get('function',{}).get('name')=='Write':
     content=str(a.get('content',''));code_meta.append({'record':x['id'],'message_index':mi,'file_path':a.get('file_path'),'content_chars':len(content),'content_sha256':sha(content.encode())})
 (rd/'metadata.json').write_text(json.dumps({'source_group':group,'status':'Public selected release; treated as filtered winner, no original verification verdict available. Output metadata only, excluded from input.','last_public_assistant_claim_excerpt':lastclaim[:1200],'Write_code_metadata':code_meta,'render_status':'Original final scene/GLB files are not distributed as separate assets in the audited SFT rows. Do not equate last observed image with a certified final render.'},ensure_ascii=False,indent=2))
 print('EXPORTED',name,group,[(x['width'],x['height'],x['released_representation_sha256']) for x in images],flush=True)
(O/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
with tarfile.open(R/'qwen_tasks_clean.tar.gz','w:gz') as tar:
 for p in O.rglob('*'):
  if p.is_file():tar.add(p,arcname='qwen_tasks/'+str(p.relative_to(O)))
print('DONE_QWEN_TASKS',str(R/'qwen_tasks_clean.tar.gz'),(R/'qwen_tasks_clean.tar.gz').stat().st_size,flush=True)
