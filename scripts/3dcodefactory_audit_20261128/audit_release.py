#!/usr/bin/env python3
"""CPU-only inventory, provenance-aware sampling, exact-text token audit and case pages."""
import argparse, base64, collections, csv, gzip, hashlib, html, io, json, pathlib, random, re, statistics, time
import zstandard
P=argparse.ArgumentParser();P.add_argument('phase',choices=['inventory','analyze']);P.add_argument('--root',default='/data/zgw/3dcodefactory_audit_20261128');P.add_argument('--seed',type=int,default=20261128);A=P.parse_args();R=pathlib.Path(A.root)
for d in ['clean','inventory','results','results/cases','results/images']:(R/d).mkdir(parents=True,exist_ok=True)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
def split_id(s):
 m=re.match(r'(.+)-compact_(before|recovery|task)-(\d+)$',s)
 return (m[1],m[2],int(m[3])) if m else (s,'whole',0)
def family(s):
 m=re.match(r'(cc-[^_]+_[a-f0-9]+)',s);return m[1] if m else s
def clean_content(v,images):
 if isinstance(v,str):return v
 if isinstance(v,list):return [clean_content(x,images) for x in v]
 if isinstance(v,dict):
  if v.get('type')=='image_url':
   url=v.get('image_url',{});url=url.get('url','') if isinstance(url,dict) else str(url)
   if url.startswith('data:image/') and ';base64,' in url:
    b64=url.split(',',1)[1]; info={'type':'image','encoded_sha256':digest(b64),'base64_chars':len(b64)}
    try:
     from PIL import Image
     raw=base64.b64decode(b64); im=Image.open(io.BytesIO(raw));info.update(width=im.width,height=im.height,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
     thumb=R/'results/images'/(info['sha256'][:20]+'.jpg')
     if not thumb.exists():im.thumbnail((360,240));im.convert('RGB').save(thumb,quality=72)
     info['thumbnail']=str(thumb.relative_to(R/'results'))
    except Exception as e:info['image_error']=type(e).__name__
    images.append(info);return info
   return {'type':'image','external_url':url[:200]}
  return {k:clean_content(x,images) for k,x in v.items()}
 return v
def text(v):
 if isinstance(v,str):return v
 if isinstance(v,list):return '\n'.join(text(x) for x in v if not isinstance(x,dict) or x.get('type')!='image')
 if isinstance(v,dict):
  if v.get('type')=='image':return ''
  if v.get('type')=='text':return v.get('text','')
  return '\n'.join(text(v[k]) for k in ('content','text','thinking') if k in v)
 return ''
def action_text(m):return '\n'.join(str(c.get('function',{}).get('arguments','')) for c in m.get('tool_calls',[]))
def msg_key(m):
 if m.get('role')=='assistant' and m.get('tool_calls'):return 'a:'+','.join(c.get('id','') for c in m['tool_calls'])
 if m.get('role')=='tool':return 't:'+str(m.get('tool_call_id'))+':'+digest(text(m.get('content')))
 return m.get('role','')+':'+digest(text(m.get('content'))+'\n'+str(m.get('reasoning_content','')))
ERR={
 'python_exception':r'Traceback \(most recent call last\)|\b(?:SyntaxError|NameError|TypeError|AttributeError|IndentationError|KeyError|IndexError|ValueError):',
 'js_exception':r'\b(?:ReferenceError|SyntaxError|TypeError):|Uncaught \w*Error',
 'missing_file':r'No such file or directory|ENOENT|FileNotFoundError:',
 'timeout':r'TimeoutError:|timed out|timeout exceeded|TIMEOUT',
 'execution_nonzero':r'Exit code: [1-9]\d*|exited with code [1-9]|Process exited with code [1-9]|"exit_code"\s*:\s*[1-9]',
 'tool_protocol':r'InputValidationError|unknown tool|tool_use.*not found|Tool .* not found|is_error["\s:]+true',
 'render_device':r'CUDA error|OptiX.*error|No device found|failed to create.*context|Segmentation fault',
}
def tags(s):return [k for k,p in ERR.items() if re.search(p,s,re.I)]
def inventory():
 done=[]
 for shard in sorted((R/'shards').glob('*.jsonl.zst')):
  out=R/'inventory'/(shard.name+'.json')
  if out.exists():done.extend(json.loads(out.read_text()));continue
  rows=[]
  with shard.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z, io.TextIOWrapper(z) as fh:
   for row,line in enumerate(fh):
    j=json.loads(line);rid=j.get('id',shard.stem+'-'+str(row));group,kind,index=split_id(rid);imgs=[]
    clean={'id':rid,'messages':[clean_content(m,imgs) for m in j['messages']],'tools':j.get('tools',[])}
    ss='\n'.join(text(m.get('content'))+'\n'+str(m.get('reasoning_content',''))+'\n'+action_text(m) for m in clean['messages'])
    b=len(re.findall(r'\bblender\b|\bbpy\.',ss,re.I)); t=len(re.findall(r'\bthree\.?js\b|\bTHREE\.',ss,re.I))
    backend='blender' if b>max(2,t*2) else 'threejs' if t>max(2,b*2) else 'unknown'
    ms=clean['messages'];tail=next((text(m.get('content')) for m in reversed(ms) if m.get('role')=='assistant'),'')
    metric={'id':rid,'group':group,'family':family(group),'kind':kind,'index':index,'shard':shard.name,'row':row,'raw_bytes':len(line.encode()),'text_chars':len(ss),'backend':backend,'backend_evidence':{'blender':b,'threejs':t},'messages':len(ms),'assistant':sum(m.get('role')=='assistant' for m in ms),'trainable_assistant':sum(m.get('role')=='assistant' and m.get('loss_mask') is False for m in ms),'images':len(imgs),'last_assistant_chars':len(tail),'terminal_text_candidate':bool(tail.strip()) and not bool(ms[-1].get('tool_calls')),'message_keys':dict(collections.Counter(k for m in ms for k in m))}
    with gzip.open(R/'clean'/(rid+'.json.gz'),'wt',encoding='utf8') as outgz:json.dump(clean,outgz,ensure_ascii=False)
    rows.append(metric)
  dump(out,rows);done.extend(rows);print('INVENTORY',shard.name,'rows',len(rows),'groups',len(set(x['group'] for x in rows)),flush=True)
 dump(R/'inventory/all_records.json',done)
 groups=collections.defaultdict(list)
 for v in done:groups[v['group']].append(v)
 out=[]
 for group,vs in groups.items():
  act=[v for v in vs if v['kind']!='task']; kinds=collections.Counter(v['kind'] for v in vs);ri=sorted(v['index'] for v in vs if v['kind']=='recovery');ti=sorted(v['index'] for v in vs if v['kind']=='task')
  complete=kinds['before']>0 and ri==list(range(len(ri))) and ti==ri and any(v['terminal_text_candidate'] for v in act)
  backend=collections.Counter(v['backend'] for v in act).most_common(1)[0][0]
  out.append({'group':group,'family':family(group),'backend':backend,'text_chars_action_records':sum(v['text_chars'] for v in act),'record_count':len(vs),'kinds':dict(kinds),'recovery_indices':ri,'task_indices':ti,'structurally_complete_candidate':complete,'records':[v['id'] for v in sorted(vs,key=lambda v:({'before':0,'recovery':1,'task':2,'whole':0}[v['kind']],v['index']))]})
 dump(R/'inventory/groups.json',out)
 print('INVENTORY_DONE',json.dumps({'records':len(done),'groups':len(out),'families':len(set(v['family'] for v in out)),'backend':dict(collections.Counter(v['backend'] for v in out)),'complete_candidates':sum(v['structurally_complete_candidate'] for v in out)}),flush=True)

def analyze():
 gs=json.loads((R/'inventory/groups.json').read_text());rng=random.Random(A.seed);selected=[];used=set()
 for backend,target in [('blender',60),('threejs',40)]:
  pool=sorted([g for g in gs if g['backend']==backend and g['structurally_complete_candidate']],key=lambda g:g['text_chars_action_records'])
  bins=[pool[len(pool)*i//3:len(pool)*(i+1)//3] for i in range(3)]
  for i,vs in enumerate(bins):
   rng.shuffle(vs); n=target//3+(i<target%3)
   for g in vs:
    if n and g['family'] not in used:g['length_stratum']=['short','middle','long'][i];selected.append(g);used.add(g['family']);n-=1
  if len([g for g in selected if g['backend']==backend])<target:
   for g in pool:
    if g['family'] not in used and len([x for x in selected if x['backend']==backend])<target:g['length_stratum']='supplement';selected.append(g);used.add(g['family'])
 dump(R/'results/sample_manifest.json',{'seed':A.seed,'method':'12 uniformly permuted shards; structural-completeness candidates; one per task-family; within backend empirical text-length thirds, random without replacement; 60 Blender + 40 Three.js target. Complete only describes observed span, not original rollout guarantee.','population_groups':len(gs),'samples':selected})
 if len(selected)!=100:print('INSUFFICIENT_SAMPLES',len(selected),flush=True);return
 from tokenizers import Tokenizer
 tok=Tokenizer.from_file('/m2v_intern/xuboshen/models/Qwen3.5-9B/tokenizer.json');tok27=Tokenizer.from_file(str(R/'tokenizer_qwen38_27b/tokenizer.json'));cache={};cache27={}
 def nt(s):
  if not s:return 0
  h=digest(s)
  if h not in cache:
   cache[h]=len(tok.encode(s,add_special_tokens=False).ids);cache27[h]=len(tok27.encode(s,add_special_tokens=False).ids)
  return cache[h]
 def n27(s):
  nt(s);return cache27.get(digest(s),0) if s else 0
 summary=[]; all_records=[]
 for num,g in enumerate(selected,1):
  records=[]
  for rid in g['records']:
   with gzip.open(R/'clean'/(rid+'.json.gz'),'rt') as f:records.append(json.load(f))
  timeline=[];seen=set();uniq=[];record_metrics=[];all_call_ids=set();err_call_ids=set();rules=collections.Counter();images={};reasoning_hashes=collections.Counter();call_arg_hashes=collections.Counter();train_target_ids=set();target_repeats=0
  for rec in records:
   kind=split_id(rec['id'])[1];counts=collections.Counter();prefix=0;prefix27=0; replay=0;rec_calls=set()
   for mi,m in enumerate(rec['messages']):
    role=m.get('role');body=text(m.get('content'));rea=str(m.get('reasoning_content') or '');args=action_text(m);key=msg_key(m);isnew=key not in seen
    bt,rt,at=nt(body),nt(rea),nt(args);counts['body_tokens']+=bt;counts['reasoning_tokens']+=rt;counts['tool_argument_tokens']+=at;counts['messages']+=1
    if role=='assistant':replay+=prefix;counts['assistant']+=1
    if role=='assistant' and m.get('loss_mask') is False:counts['target_tokens']+=bt+rt+at;counts['trainable_assistant']+=1
    elif role=='assistant':counts['masked_assistant']+=1
    prefix+=bt+rt+at;prefix27+=n27(body)+n27(rea)+n27(args)
    calls=m.get('tool_calls',[])
    for c in calls:
     cid=c.get('id');rec_calls.add(cid)
     if m.get('loss_mask') is False:
      if cid in train_target_ids:target_repeats+=1
      train_target_ids.add(cid)
    errors=tags(body) if role=='tool' else []
    if errors:err_call_ids.add(m.get('tool_call_id'))
    rules.update(m.get('_turn_mask_rules',[]))
    def collect_imgs(v):
     if isinstance(v,list):
      for x in v:collect_imgs(x)
     elif isinstance(v,dict):
      if v.get('type')=='image':images[v.get('sha256',v.get('encoded_sha256',str(v)))]=v
      else:
       for x in v.values():collect_imgs(x)
    collect_imgs(m.get('content'))
    if isnew and kind!='task':
     seen.add(key);item={'record_id':rec['id'],'message_index':mi,'role':role,'loss_mask':m.get('loss_mask'),'body_tokens':bt,'reasoning_tokens':rt,'argument_tokens':at,'tool_calls':[{k:c.get(k) for k in ['id']}|{'name':c.get('function',{}).get('name'),'arguments_excerpt':str(c.get('function',{}).get('arguments',''))[:350]} for c in calls],'tool_call_id':m.get('tool_call_id'),'error_tags':errors,'body_excerpt':body[:350],'reasoning_excerpt':rea[:450],'reasoning_tail':rea[-350:] if len(rea)>800 else ''}
     timeline.append(item);uniq.append((m,bt,rt,at,rec['id'],mi));all_call_ids.update(c.get('id') for c in calls)
     if len(rea)>64:reasoning_hashes[digest(rea)]+=1
     for c in calls:call_arg_hashes[(c.get('function',{}).get('name'),digest(str(c.get('function',{}).get('arguments',''))))]+=1
   schema_tokens=nt(json.dumps(rec.get('tools',[]),ensure_ascii=False))
   rm={'id':rec['id'],'kind':kind,'tool_schema_tokens':schema_tokens,'text_tokens_27b':prefix27,'text_tokens_with_tool_schema':prefix+schema_tokens,'text_tokens':prefix,'naive_prefix_replay_text_tokens':replay,'tool_call_ids':len(rec_calls),**dict(counts)};record_metrics.append(rm);all_records.append(rm)
  errors=[t for t in timeline if t['error_tags']];recoveries=[]
  for t in errors:
   ix=timeline.index(t);later=timeline[ix+1:];nextcall=next((u for u in later if u['role']=='assistant' and u['tool_calls']),None);laterok=next((u for u in later if u['role']=='tool' and not u['error_tags']),None)
   recoveries.append({'record_id':t['record_id'],'message_index':t['message_index'],'tags':t['error_tags'],'error_excerpt':t['body_excerpt'],'next_reasoning':nextcall['reasoning_excerpt'] if nextcall else None,'next_arguments':nextcall['tool_calls'][:1] if nextcall else [],'later_tool_nonerror':laterok is not None,'semantic_resolution':'unknown; later nonerror is only a candidate'})
  calls=[c for t in timeline for c in t['tool_calls']];toolnames=collections.Counter(c['name'] for c in calls);reasons='\n'.join(str(m.get('reasoning_content') or '') for m,*_ in uniq if m.get('role')=='assistant')
  usertext=next((text(m.get('content')) for m,*_ in uniq if m.get('role')=='user'),'')
  tail=next((text(m.get('content')) for m,*_ in reversed(uniq) if m.get('role')=='assistant' and text(m.get('content')).strip()),'')
  out={'sample':num,**g,'record_count':len(records),'unique_messages':len(uniq),'unique_assistant_turns':sum(m.get('role')=='assistant' for m,*_ in uniq),'unique_calls':len(all_call_ids),'unique_tool_results':sum(m.get('role')=='tool' for m,*_ in uniq),'unique_text_tokens':sum(bt+rt+at for m,bt,rt,at,*_ in uniq),'unique_text_tokens_27b':sum(n27(text(m.get('content')))+n27(str(m.get('reasoning_content') or ''))+n27(action_text(m)) for m,*_ in uniq),'reasoning_tokens':sum(rt for m,bt,rt,at,*_ in uniq),'assistant_body_tokens':sum(bt for m,bt,rt,at,*_ in uniq if m.get('role')=='assistant'),'tool_argument_tokens':sum(at for m,bt,rt,at,*_ in uniq),'tool_result_text_tokens':sum(bt for m,bt,rt,at,*_ in uniq if m.get('role')=='tool'),'system_user_text_tokens':sum(bt for m,bt,rt,at,*_ in uniq if m.get('role') in ['system','user']),'exported_record_text_tokens':sum(v['text_tokens'] for v in record_metrics),'max_record_text_tokens':max(v['text_tokens'] for v in record_metrics),'max_record_text_tokens_27b':max(v['text_tokens_27b'] for v in record_metrics),'target_text_tokens':sum(v.get('target_tokens',0) for v in record_metrics),'images_unique':len(images),'image_dimensions':dict(collections.Counter(str((v.get('width'),v.get('height'))) for v in images.values())),'visual_tokens':'unknown: processor/resize/grid metadata absent; base64 excluded','native_reasoning_turns':sum(bool(m.get('reasoning_content')) for m,*_ in uniq if m.get('role')=='assistant'),'error_origin_assistant_masked':sum(m.get('role')=='assistant' and m.get('loss_mask') is True and any(c.get('id') in err_call_ids for c in m.get('tool_calls',[])) for m,*_ in uniq),'error_origin_assistant_trainable':sum(m.get('role')=='assistant' and m.get('loss_mask') is False and any(c.get('id') in err_call_ids for c in m.get('tool_calls',[])) for m,*_ in uniq),'assistant_masked_unique':sum(m.get('role')=='assistant' and m.get('loss_mask') is True for m,*_ in uniq),'error_result_candidates':len(errors),'error_categories':dict(collections.Counter(k for t in errors for k in t['error_tags'])),'error_then_later_nonerror_candidates':sum(x['later_tool_nonerror'] for x in recoveries),'repeated_exact_reasoning_turns':sum(n-1 for n in reasoning_hashes.values()),'repeated_exact_tool_arguments':sum(n-1 for n in call_arg_hashes.values()),'duplicate_trainable_call_ids':target_repeats,'mask_rules':dict(rules),'tool_names':dict(toolnames),'full_write_calls':toolnames.get('Write',0),'edit_calls':toolnames.get('Edit',0),'bash_write_candidates':sum(c['name']=='Bash' and bool(re.search(r'write_text|write_bytes|open\(.{0,160}[\"\x27]w|cat\s*>|tee\s+',c['arguments_excerpt'])) for c in calls),'read_calls':toolnames.get('Read',0),'reasoning_topic_candidates':{k:len(re.findall(p,reasons,re.I)) for k,p in {'camera_projection':r'camera|perspective|projection|orthographic|相机|透视','spatial_geometry':r'overlap|intersect|occlu|floating|collision|穿模|遮挡|悬空','visual_compare':r'reference|screenshot|render|渲染|参考图','code_repair':r'bug|error|traceback|undefined|报错|修复'}.items()},'user_excerpt':usertext[:1000],'final_text_excerpt':tail[:1000],'quality_assessment':'programmatic scan complete; semantic whole-trajectory quality unknown','records_metrics':record_metrics,'recovery_evidence':recoveries[:20],'images':list(images.values())}
  summary.append(out);dump(R/'results/cases'/f'{num:03d}.json',out);dump(R/'results/cases'/f'{num:03d}_timeline.json',timeline)
  parts=[f'<h1>{num:03d} {html.escape(g["group"])}</h1>',f'<p>{g["backend"]} · {out["unique_text_tokens"]:,} unique observed text tokens · {out["unique_calls"]} calls · {len(errors)} error candidates</p>','<p>Source-span reconstruction; images/base64 excluded from text tokens. No original verification verdict provided. Excerpts are bounded; full source remains in pinned remote shards.</p>',f'<pre>{html.escape(usertext[:1600])}</pre>']
  for im in list(images.values())[:1]+list(images.values())[-2:]:
   if im.get('thumbnail'):parts.append(f'<img src="../{im["thumbnail"]}" style="max-width:360px">')
  for t in timeline:
   if t['role'] in ['system','user'] and len(timeline)>100:continue
   label=f'{t["record_id"].split("-compact_")[-1]} : message {t["message_index"]} : {t["role"]} : '+','.join(c['name'] or '?' for c in t['tool_calls'])+' '+','.join(t['error_tags'])
   parts.append('<details><summary>'+html.escape(label)+'</summary><pre>'+html.escape(t['reasoning_excerpt']+'\n'+t['reasoning_tail']+'\n'+t['body_excerpt']+'\n'+json.dumps(t['tool_calls'],ensure_ascii=False))+'</pre></details>')
  (R/'results/cases'/f'{num:03d}.html').write_text('<meta charset="utf-8"><style>body{max-width:1100px;margin:30px auto;font:15px system-ui}pre{white-space:pre-wrap}summary{padding:5px;border-bottom:1px solid #ddd}details[open]{background:#f5f7fa}</style>'+''.join(parts))
  print('ANALYZED',num,g['backend'],out['unique_text_tokens'],out['unique_calls'],flush=True)
 dump(R/'results/summary_100.json',summary);dump(R/'results/record_metrics.json',all_records)
 keys=['sample','group','backend','length_stratum','record_count','structurally_complete_candidate','unique_text_tokens','unique_text_tokens_27b','reasoning_tokens','tool_argument_tokens','tool_result_text_tokens','max_record_text_tokens','target_text_tokens','unique_calls','images_unique','native_reasoning_turns','error_result_candidates','error_then_later_nonerror_candidates','repeated_exact_reasoning_turns','repeated_exact_tool_arguments','duplicate_trainable_call_ids','full_write_calls','edit_calls','quality_assessment']
 with (R/'results/trajectory_100.tsv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(summary)
 agg={'sample_count':len(summary),'backend':dict(collections.Counter(x['backend'] for x in summary)),'tokenizer':'Qwen3.5-9B tokenizer.json; text pieces encoded separately, no chat template, images excluded','metrics':{k:{'sum':sum(x[k] for x in summary),'median':statistics.median(x[k] for x in summary),'min':min(x[k] for x in summary),'max':max(x[k] for x in summary),'mean':statistics.mean(x[k] for x in summary)} for k in ['unique_text_tokens','unique_text_tokens_27b','reasoning_tokens','tool_argument_tokens','tool_result_text_tokens','exported_record_text_tokens','max_record_text_tokens','target_text_tokens','unique_calls','images_unique','error_result_candidates','repeated_exact_tool_arguments']},'error_categories':dict(sum((collections.Counter(x['error_categories']) for x in summary),collections.Counter())),'records_total':len(all_records),'max_record_text_tokens':max(x['text_tokens'] for x in all_records),'records_over_384k_text_only':sum(x['text_tokens']>393216 for x in all_records),'native_reasoning_present_samples':sum(x['native_reasoning_turns']>0 for x in summary),'duplicate_trainable_call_ids':sum(x['duplicate_trainable_call_ids'] for x in summary),'errors_then_later_nonerror_samples':sum(x['error_then_later_nonerror_candidates']>0 for x in summary)}
 dump(R/'results/aggregate.json',agg)
 rows=''.join(f'<tr><td><a href="cases/{x["sample"]:03d}.html">{x["sample"]:03d}</a></td><td>{x["backend"]}</td><td>{x["length_stratum"]}</td><td>{x["unique_text_tokens"]:,}</td><td>{x["unique_calls"]}</td><td>{x["error_result_candidates"]}</td><td>{html.escape(x["group"])}</td></tr>' for x in summary)
 (R/'results/index.html').write_text('<meta charset="utf-8"><style>body{font:14px system-ui;margin:30px}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:6px}th{position:sticky;top:0;background:white}</style><h1>3DCodeFactory public-release audit · 100 source spans</h1><p>60 Blender + 40 Three.js; seed 20261128. Each case deduplicates before/recovery call IDs; compact_task summary targets are measured separately. Source-span completeness is structural and cannot certify original rollout completeness or verification success. All visual tokens remain unknown.</p><table><tr><th>case</th><th>backend</th><th>length</th><th>unique text tokens</th><th>calls</th><th>error candidates</th><th>source group</th></tr>'+rows+'</table>')
 print('DONE',json.dumps(agg),flush=True)

if A.phase=='inventory':inventory()
else:analyze()
