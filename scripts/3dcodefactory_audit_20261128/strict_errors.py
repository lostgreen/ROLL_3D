#!/usr/bin/env python3
"""Correct broad regex candidates: distinguish source reads, errors and explicit failures."""
import collections,gzip,json,pathlib,re,statistics,tarfile
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'results';samples=json.loads((O/'summary_100.json').read_text())
def text(v):
 if isinstance(v,str):return v
 if isinstance(v,list):return '\n'.join(text(x) for x in v)
 if isinstance(v,dict):return v.get('text','') if v.get('type')=='text' else text(v.get('content',[]))
 return ''
def args(c):
 a=c.get('function',{}).get('arguments',{})
 try:return json.loads(a) if isinstance(a,str) else a
 except:return a
def classify(s,name):
 # A Read of source/log text is evidence, not execution failure of that Read.
 if name=='Read' and not re.search(r'^\s*(?:Error:|<tool_use_error>|File does not exist)',s):return []
 out=[]
 if re.search(r'^\s*Exit code\s*:?\s*[1-9]\d*\b|Process exited with code [1-9]|exited with code [1-9]|"exit_code"\s*:\s*[1-9]',s,re.M):out.append('explicit_nonzero')
 if 'Traceback (most recent call last):' in s:out.append('python_traceback')
 if re.search(r'^\s*(?:Uncaught )?(?:ReferenceError|TypeError|SyntaxError|NameError|AttributeError|ValueError|KeyError|IndexError|FileNotFoundError|InputValidationError):',s,re.M):out.append('runtime_exception_line')
 if re.search(r'TimeoutError:|timed out|Timeout \d+(?:ms| seconds?) exceeded|Tool execution timed out',s,re.I):out.append('execution_timeout')
 if re.search(r'No such file or directory|ENOENT|File does not exist',s):out.append('missing_file')
 if re.search(r'^\s*<tool_use_error>|InputValidationError:|unknown tool|Tool .* not found',s,re.M|re.I):out.append('tool_error')
 return out
rows=[];packets=[];cards=[];decision_rows=[];read_stats=[]
for s in samples:
 ms=[];seen=set();callmap={}; mismatches=[]
 for rid in s['records']:
  if '-compact_task-' in rid:continue
  with gzip.open(R/'clean'/(rid+'.json.gz'),'rt') as f:j=json.load(f)
  for mi,m in enumerate(j['messages']):
   calls=m.get('tool_calls',[])
   key=(m['role'],','.join(c.get('id','') for c in calls) or str(m.get('tool_call_id')) if m['role'] in ['assistant','tool'] else rid+str(mi))
   if m['role']=='assistant' and not calls:key=(m['role'],str(m.get('reasoning_content'))+text(m.get('content')))
   if key not in seen:ms.append((rid,mi,m));seen.add(key)
   for c in calls:
    cid=c.get('id');new={'name':c.get('function',{}).get('name'),'args':args(c),'origin':(rid,mi),'loss_mask':m.get('loss_mask'),'reasoning_chars':len(str(m.get('reasoning_content') or ''))}
    if cid in callmap:
     previous=callmap[cid]
     if previous['args']!=new['args'] or previous['reasoning_chars']!=new['reasoning_chars']:mismatches.append({'call_id':cid,'old':previous,'new':new})
     copies=previous.get('origin_copies',[{'origin':previous['origin'],'loss_mask':previous['loss_mask']}])+[{'origin':new['origin'],'loss_mask':new['loss_mask']}]
     canonical=previous if previous['loss_mask'] is False else new
     callmap[cid]=dict(canonical,origin_copies=copies,loss_mask=all(x['loss_mask'] is True for x in copies))
    else:callmap[cid]=new
 errors=[];read_source_candidates=0
 for pos,(rid,mi,m) in enumerate(ms):
  if m['role']!='tool':continue
  c=callmap.get(m.get('tool_call_id'),{});body=text(m.get('content'));tt=classify(body,c.get('name'))
  if not tt:continue
  ix=next((k for k in range(pos-1,-1,-1) if any(x.get('id')==m.get('tool_call_id') for x in ms[k][2].get('tool_calls',[]))),None)
  prev=ms[ix][2] if ix is not None else {}; nxt=next(((rr,mm,n) for rr,mm,n in ms[pos+1:] if n['role']=='assistant' and n.get('tool_calls')),None)
  nexttool=next(((rr,mm,n) for rr,mm,n in ms[pos+1:] if n['role']=='tool'),None)
  lines=body.splitlines();evidence=[x for x in lines if re.search(r'Error:|Traceback|Exit code|timed out|No such file|ENOENT',x)][:6]
  event={'sample':s['sample'],'backend':s['backend'],'group':s['group'],'record_id':rid,'message_index':mi,'origin_assistant':c.get('origin'),'origin_tool_name':c.get('name'),'origin_loss_mask':c.get('loss_mask'),'origin_copies':c.get('origin_copies',[{'origin':c.get('origin'),'loss_mask':c.get('loss_mask')}]),'tags':tt,'error_evidence':'\n'.join(evidence)[:900],'prior_reasoning':str(prev.get('reasoning_content') or '')[:900],'prior_arguments':str(c.get('args'))[:700],'next_record':nxt[0] if nxt else None,'next_message_index':nxt[1] if nxt else None,'next_reasoning':str(nxt[2].get('reasoning_content') or '')[:1200] if nxt else None,'next_arguments':[(x.get('function',{}).get('name'),str(args(x))[:600]) for x in nxt[2].get('tool_calls',[])] if nxt else [],'next_tool_excerpt':text(nexttool[2].get('content'))[:250] if nexttool else None,'recovery_status':'candidate only; next tool may be unrelated; inspect semantics'}
  errors.append(event)
 row={'sample':s['sample'],'group':s['group'],'backend':s['backend'],'error_bearing_tool_observations':len(errors),'explicit_nonzero_observations':sum('explicit_nonzero' in e['tags'] for e in errors),'python_tracebacks':sum('python_traceback' in e['tags'] for e in errors),'timeout_observations':sum('execution_timeout' in e['tags'] for e in errors),'origin_assistant_public_mask_false':sum(e['origin_loss_mask'] is False for e in errors),'origin_assistant_public_mask_true':sum(e['origin_loss_mask'] is True for e in errors),'masked_context_copy_error_observations':sum(any(c['loss_mask'] is True for c in e['origin_copies']) and any(c['loss_mask'] is False for c in e['origin_copies']) for e in errors),'categories':dict(collections.Counter(t for e in errors for t in e['tags'])),'duplicate_payload_variations':mismatches}
 rows.append(row)
 tl=json.loads((O/'cases'/f'{s["sample"]:03d}_timeline.json').read_text());tm={(x['record_id'],x['message_index']):x['reasoning_tokens'] for x in tl if x['role']=='assistant'}
 recovery={(e['next_record'],e['next_message_index']) for e in errors if e['next_record']};readpaths=collections.Counter();read_text_tokens=0;all_tool_text_tokens=0
 for rr,mm,m in ms:
  if m['role']=='tool':
   full=next((x for x in tl if x['record_id']==rr and x['message_index']==mm),None)
   if full:
    all_tool_text_tokens+=full['body_tokens']
    if callmap.get(m.get('tool_call_id'),{}).get('name')=='Read':read_text_tokens+=full['body_tokens']
  if m['role']!='assistant':continue
  calls=m.get('tool_calls',[]);edit=False;observation=bool(calls)
  for c in calls:
   name=c.get('function',{}).get('name');a=args(c);cmd=str(a.get('command','')) if isinstance(a,dict) else str(a)
   edit=edit or name in ['Write','Edit'] or name=='Bash' and bool(re.search(r'write_text|write_bytes|cat\s*>|tee\s+|sed\s+-i|\.replace\(|apply_patch|open\(.{0,160}[\"\x27]w',cmd,re.S))
   observation=observation and (name=='Read' or name=='Bash' and bool(re.match(r'\s*(?:ls|pwd|stat|head|tail|cat|sed\s+-n|rg|grep|find|wc|file)\b',cmd)))
   if name=='Read' and isinstance(a,dict) and 'offset' not in a and 'limit' not in a and re.search(r'\.(?:py|js|html|css|json|md|txt|toml|yaml|yml)$',str(a.get('file_path',''))):readpaths[str(a['file_path'])]+=1
  category='recovery_next_decision' if (rr,mm) in recovery else 'code_edit_candidate' if edit else 'read_query_candidate' if observation else 'execution_planning_other'
  if (rr,mm) in tm:decision_rows.append({'sample':s['sample'],'record_id':rr,'message_index':mm,'category':category,'cot_tokens':tm[(rr,mm)]})
 read_stats.append({'sample':s['sample'],'Read_feedback_text_tokens':read_text_tokens,'all_tool_feedback_text_tokens':all_tool_text_tokens,'repeated_whole_text_Read_paths':sum(n>1 for n in readpaths.values()),'repeat_whole_text_Read_calls_beyond_first':sum(max(0,n-1) for n in readpaths.values()),'top_repeated_paths':readpaths.most_common(4)})
 u=next((text(m.get('content')) for rr,mi,m in ms if m['role']=='user'),'');u=re.sub(r'<system-reminder>.*?</system-reminder>','',u,flags=re.S).strip();u=u.split('任务需求：')[-1].strip()
 ra=[(rid,mi,m) for rid,mi,m in ms if m['role']=='assistant'];long=max(ra,key=lambda x:len(str(x[2].get('reasoning_content') or '')));rea=str(long[2].get('reasoning_content') or '')
 cards.append({'sample':s['sample'],'backend':s['backend'],'tokens':s['unique_text_tokens_27b'],'task':u[:180],'strict_error_observations':len(errors),'reasoning_max_excerpt':rea[:220],'reasoning_max_tail':rea[-220:],'longest_reasoning_locator':long[:2],'final_claim':s['final_text_excerpt'][:140]})
 # Select one concrete runtime/nonzero episode per case, prefer direct execution failures.
 candidates=[e for e in errors if 'explicit_nonzero' in e['tags'] or 'python_traceback' in e['tags'] or 'runtime_exception_line' in e['tags']]
 if s['sample'] in [19,25,55,26,42,49,70,77,100,90,94,95] and candidates:packets.append({'sample':s['sample'],'event':candidates[0],'alternative_events':candidates[1:3]})
(O/'strict_error_stats_100.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));(O/'strict_review_cards_100.json').write_text(json.dumps(cards,ensure_ascii=False,indent=2));(O/'strict_deep_packets.json').write_text(json.dumps(packets,ensure_ascii=False,indent=2))
agg={'samples':len(rows),'samples_with_error_bearing_observation':sum(x['error_bearing_tool_observations']>0 for x in rows),'error_bearing_tool_observations':sum(x['error_bearing_tool_observations'] for x in rows),'explicit_nonzero_observations':sum(x['explicit_nonzero_observations'] for x in rows),'python_tracebacks':sum(x['python_tracebacks'] for x in rows),'timeout_observations':sum(x['timeout_observations'] for x in rows),'public_mask_false_origins':sum(x['origin_assistant_public_mask_false'] for x in rows),'public_mask_true_origins':sum(x['origin_assistant_public_mask_true'] for x in rows),'masked_context_copy_error_observations':sum(x['masked_context_copy_error_observations'] for x in rows),'counts_are':'Error-bearing direct tool observations, not independently confirmed scene failures or per-attempt teacher failure rates. Read source/log text excluded from execution-failure counting unless explicit Read error.'}
(O/'strict_error_aggregate.json').write_text(json.dumps(agg,ensure_ascii=False,indent=2))
def stats(v):
 v=sorted(v);return {'n':len(v),'P50':v[(len(v)-1)//2] if v else None,'P95':v[int((len(v)-1)*.95)] if v else None,'max':max(v) if v else None,'mean':statistics.mean(v) if v else None,'tokens_sum':sum(v)}
step={'all_decisions':stats([x['cot_tokens'] for x in decision_rows]),'nonempty_cot_decisions':stats([x['cot_tokens'] for x in decision_rows if x['cot_tokens']]),'by_category':{k:stats([x['cot_tokens'] for x in decision_rows if x['category']==k]) for k in sorted(set(x['category'] for x in decision_rows))},'category_definition':'Priority recovery_next_decision after strict error-bearing observation; else explicit Write/Edit/Bash write/patch patterns; else Read or Bash query prefix; else other. These are operation candidates, not semantic quality labels.','Read_feedback_text_tokens':sum(x['Read_feedback_text_tokens'] for x in read_stats),'repeated_whole_text_Read_groups':sum(x['repeated_whole_text_Read_paths']>0 for x in read_stats),'repeat_whole_text_Read_calls_beyond_first':sum(x['repeat_whole_text_Read_calls_beyond_first'] for x in read_stats)}
(O/'step_length_aggregate.json').write_text(json.dumps(step,ensure_ascii=False,indent=2));(O/'Read_feedback_100.json').write_text(json.dumps(read_stats,ensure_ascii=False,indent=2))
with gzip.open(O/'decision_lengths_100_sources.json.gz','wt') as f:json.dump(decision_rows,f,ensure_ascii=False)

with tarfile.open(R/'strict_error_review.tar.gz','w:gz') as tar:
 for name in ['strict_error_stats_100.json','strict_review_cards_100.json','strict_deep_packets.json','strict_error_aggregate.json','step_length_aggregate.json','Read_feedback_100.json','decision_lengths_100_sources.json.gz']:tar.add(O/name,arcname=name)
print('DONE_STRICT',json.dumps(agg),flush=True)
