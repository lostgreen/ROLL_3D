#!/usr/bin/env python3
"""Compact evidence cards and checks on reconstruction/compaction, without model calls."""
import collections,gzip,hashlib,json,pathlib,re,statistics,tarfile
from tokenizers import Tokenizer
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'results'
samples=json.loads((O/'summary_100.json').read_text()); inventory=json.loads((R/'inventory/all_records.json').read_text())
tok=Tokenizer.from_file(str(R/'tokenizer_qwen38_27b/tokenizer.json'));tok.no_truncation()
def nt(s):return len(tok.encode(s,add_special_tokens=False).ids) if s else 0
def text(v):
 if isinstance(v,str):return v
 if isinstance(v,list):return '\n'.join(text(x) for x in v)
 if isinstance(v,dict):return v.get('text','') if v.get('type')=='text' else text(v.get('content',[]))
 return ''
def imgs(v):
 if isinstance(v,list):return set().union(*(imgs(x) for x in v)) if v else set()
 if isinstance(v,dict):
  if v.get('type')=='image':return {v.get('sha256',v.get('encoded_sha256'))}
  return set().union(*(imgs(x) for x in v.values())) if v else set()
 return set()
def dump(name,j):(O/name).write_text(json.dumps(j,ensure_ascii=False,indent=2))
cards=[];details=[];deep=[];fileops=[]
for s in samples:
 recs=[]
 for rid in s['records']:
  with gzip.open(R/'clean'/(rid+'.json.gz'),'rt') as f:recs.append(json.load(f))
 callmap={};results=set(); mismatches=[];comp=[];prompt_saved=False;action_messages=[];seen=set()
 for rec in recs:
  kind=re.search(r'compact_(before|recovery|task)',rec['id']);kind=kind[1] if kind else 'whole'
  ms=rec['messages']
  if kind=='task':
   prompt=next((text(m.get('content')) for m in reversed(ms) if m['role']=='user'),'')
   if not (O/'compaction_prompt_example.txt').exists():(O/'compaction_prompt_example.txt').write_text(prompt)
   continue
  if kind=='recovery':
   fi=next((i for i,m in enumerate(ms) if m.get('role')=='assistant'),len(ms));pre=ms[:fi]
   u='\n'.join(text(m.get('content')) for m in pre if m['role']=='user')
   comp.append({'record':rec['id'],'prefix_messages':fi,'summary_user_text_tokens_27b':nt(u),'prefix_image_count':len(imgs(pre)),'summary_has_analysis_tag':'<analysis>' in u,'summary_has_summary_tag':'<summary>' in u,'summary_mentions_reread':bool(re.search(r'too large to include|read.{0,40}again|Use Read tool|read.{0,40}verbatim',u,re.I)),'prefix_tail_excerpt':u[-350:]})
  for mi,m in enumerate(ms):
   if m['role']=='tool':results.add(m.get('tool_call_id'))
   for c in m.get('tool_calls',[]):
    cid=c.get('id'); payload=json.dumps({'reasoning':m.get('reasoning_content'),'function':c.get('function')},sort_keys=True)
    if cid in callmap and payload!=callmap[cid]:mismatches.append(cid)
    callmap[cid]=payload
   key=(m['role'],','.join(c.get('id','') for c in m.get('tool_calls',[])) or m.get('tool_call_id') or hashlib.sha256((text(m.get('content'))+str(m.get('reasoning_content',''))).encode()).hexdigest())
   if key not in seen:action_messages.append((rec['id'],mi,m));seen.add(key)
 ops=collections.Counter(); paths=collections.Counter();readpaths=collections.Counter();write_sizes=[]
 for rid,mi,m in action_messages:
  for c in m.get('tool_calls',[]):
   fn=c.get('function',{});name=fn.get('name');args=fn.get('arguments','')
   try:a=json.loads(args) if isinstance(args,str) else args
   except Exception:a={}
   if not isinstance(a,dict):a={}
   if name=='Write':
    ops['Write']+=1;paths[str(a.get('file_path','unknown'))]+=1;write_sizes.append(len(str(a.get('content',''))))
   elif name=='Edit':ops['Edit']+=1
   elif name=='Read':ops['Read']+=1;readpaths[str(a.get('file_path','unknown'))]+=1
   elif name=='Bash':
    cmd=str(a.get('command',''));ops['Bash']+=1
    if re.search(r'write_text|write_bytes|open\(.{0,200}[\"\x27]w|cat\s*>|tee\s+',cmd,re.S):ops['Bash_write_candidate']+=1
    if re.search(r'sed\s+-i|perl\s+-[^ ]*i|\.replace\(|apply_patch|patch\s',cmd):ops['Bash_patch_candidate']+=1
    for path in re.findall(r'cat\s*>\s*([^\s;]+)',cmd):paths[path]+=1
 fileops.append({'sample':s['sample'],'tool_counts':dict(ops),'same_explicit_file_written_multiple':sum(v>1 for v in paths.values()),'max_writes_single_explicit_path':max(paths.values()) if paths else 0,'repeated_explicit_Read_paths':sum(v>1 for v in readpaths.values()),'write_content_chars':sum(write_sizes),'explicit_path_write_counts':dict(paths.most_common(8))})
 timeline=json.loads((O/'cases'/f'{s["sample"]:03d}_timeline.json').read_text()); assistants=[x for x in timeline if x['role']=='assistant']; mx=max(assistants,key=lambda x:x['reasoning_tokens']); errs=[x for x in timeline if x['error_tags']]
 user=s['user_excerpt'];user=re.sub(r'<system-reminder>.*?</system-reminder>','',user,flags=re.S).strip()
 cards.append({'sample':s['sample'],'backend':s['backend'],'stratum':s['length_stratum'],'tokens':s['unique_text_tokens_27b'],'calls':s['unique_calls'],'errors':s['error_result_candidates'],'task':user[:330],'longest_reasoning_tokens':mx['reasoning_tokens'],'reasoning_excerpt':mx['reasoning_excerpt'][:250],'reasoning_tail':mx['reasoning_tail'][-200:],'error_excerpt':errs[0]['body_excerpt'][:220] if errs else None,'final_claim':s['final_text_excerpt'][:240],'semantic_coverage':'bounded card; full reasoning not read'})
 details.append({'sample':s['sample'],'group':s['group'],'missing_tool_observation_ids':len(set(callmap)-results),'orphan_tool_observation_ids':len(results-set(callmap)),'duplicate_call_payload_mismatches':len(set(mismatches)),'compactions':comp,'source_record_kinds':dict(collections.Counter(re.search(r'compact_(before|recovery|task)',r['id'])[1] for r in recs)),'error_origin_assistant_trainable':s['error_origin_assistant_trainable'],'error_origin_assistant_masked':s['error_origin_assistant_masked']})
dump('file_operations_100.json',fileops);dump('review_cards_100.json',cards);dump('reconstruction_compaction_checks.json',details)
for b in ['blender','threejs']:
 pool=[s for s in samples if s['backend']==b]; ordered=sorted(pool,key=lambda x:x['unique_text_tokens_27b']);choices=[ordered[0],ordered[len(ordered)//2],ordered[-1]]
 err=sorted([s for s in pool if s['error_result_candidates']],key=lambda x:x['error_result_candidates'],reverse=True)
 for s in err:
  if s not in choices:choices.append(s)
  if len(choices)>=6:break
 for s in choices:
  timeline=json.loads((O/'cases'/f'{s["sample"]:03d}_timeline.json').read_text());idxs=set()
  errs=[i for i,t in enumerate(timeline) if t['error_tags']]
  for i in errs[:2]:idxs.update(range(max(0,i-1),min(len(timeline),i+4)))
  assistants=[(i,t) for i,t in enumerate(timeline) if t['role']=='assistant'];ix=max(assistants,key=lambda it:it[1]['reasoning_tokens'])[0];idxs.update(range(max(0,ix-1),min(len(timeline),ix+3)))
  idxs.add(assistants[-1][0]);steps=[dict(timeline[i],timeline_index=i) for i in sorted(idxs)]
  for step in steps:
   with gzip.open(R/'clean'/(step['record_id']+'.json.gz'),'rt') as f:rawrec=json.load(f)
   raw=rawrec['messages'][step['message_index']];body=text(raw.get('content'));rea=str(raw.get('reasoning_content') or '')
   match=re.search(r'Traceback \(most recent call last\)|\b\w*Error:|timed out|exited with code [1-9]|No such file',body,re.I)
   step['error_context']=body[max(0,match.start()-150):match.start()+600] if match else ''
   if raw.get('role')=='assistant':step['reasoning_review_excerpt']=rea[:1000]+'\n[...]\n'+rea[-700:] if len(rea)>1700 else rea
  deep.append({'sample':s['sample'],'backend':b,'tokens':s['unique_text_tokens_27b'],'calls':s['unique_calls'],'error_candidates':s['error_result_candidates'],'steps':steps,'quality':'unknown pending bounded semantic review'})
dump('deep_case_packets.json',deep)
receipt=json.loads((R/'metadata/download_receipt.json').read_text());sums={line.split()[-1].lstrip('*'):line.split()[0] for line in (R/'metadata/SHA256SUMS').read_text().splitlines() if len(line.split())==2}
checks=[]
for x in receipt['downloaded']:
 name='data/qwen-sft-6414/'+pathlib.Path(x['path']).name;checks.append({'name':name,'bytes':x['bytes'],'sha256':x['sha256'],'matches_lfs':x['verified'],'matches_SHA256SUMS':sums.get(name)==x['sha256']})
dump('download_receipt.json',{'hf_revision':receipt['hf_revision'],'github_commit':receipt['github_commit'],'seed':receipt['seed'],'selected_bytes':receipt['selected_bytes'],'downloaded_shards':checks,'jsonl_rows_downloaded':len(inventory),'source_groups_downloaded':len(set(x['group'] for x in inventory)),'task_families_downloaded':len(set(x['family'] for x in inventory))})
compact=[c for d in details for c in d['compactions']]
extra={'missing_observation_groups':sum(d['missing_tool_observation_ids']>0 for d in details),'orphan_observation_groups':sum(d['orphan_tool_observation_ids']>0 for d in details),'duplicate_call_payload_mismatch_groups':sum(d['duplicate_call_payload_mismatches']>0 for d in details),'compaction_recovery_records':len(compact),'recovery_prefix_with_images':sum(c['prefix_image_count']>0 for c in compact),'summary_user_text_tokens_27b':{'min':min(c['summary_user_text_tokens_27b'] for c in compact),'median':statistics.median(c['summary_user_text_tokens_27b'] for c in compact),'max':max(c['summary_user_text_tokens_27b'] for c in compact)},'error_origin_assistant_trainable':sum(d['error_origin_assistant_trainable'] for d in details),'error_origin_assistant_masked':sum(d['error_origin_assistant_masked'] for d in details),'all_checksum_matches':all(x['matches_SHA256SUMS'] for x in checks)}
dump('extra_aggregate.json',extra)
print('DONE_AUGMENT',json.dumps(extra),flush=True)

from PIL import Image,ImageDraw
contact=Image.new('RGB',(750,len(deep)*265),'white');draw=ImageDraw.Draw(contact)
for n,d in enumerate(deep):
 sample=next(x for x in samples if x['sample']==d['sample']); ims=sample['images'];draw.text((5,n*265+3),f"Case {d['sample']:03d} {d['backend']} | first and last observed image (not certified final)",fill='black')
 for col,im in enumerate([ims[0],ims[-1]] if ims else []):
  if im.get('thumbnail'):
   pic=Image.open(O/im['thumbnail']);pic.thumbnail((360,235));contact.paste(pic,(col*375,n*265+25))
contact.save(O/'deep_cases_contact.jpg',quality=85)
keep=set()
for s in samples:
 for im in s['images'][:1]+s['images'][-2:]:
  if im.get('thumbnail'):keep.add(im['thumbnail'])
with tarfile.open(R/'audit_evidence.tar.gz','w:gz') as tar:
 for p in O.rglob('*'):
  if p.is_file() and (p.parent.name!='images' or str(p.relative_to(O)) in keep):tar.add(p,arcname='results/'+str(p.relative_to(O)))
 for p in (R/'metadata').glob('*'):
  if p.is_file():tar.add(p,arcname='metadata/'+p.name)
print('BUNDLE',str(R/'audit_evidence.tar.gz'),(R/'audit_evidence.tar.gz').stat().st_size,flush=True)
