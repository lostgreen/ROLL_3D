#!/usr/bin/env python3
"""Correct the sampling frame without re-tokenizing 94 unchanged source trajectories."""
import collections,csv,gzip,json,pathlib,random,re,shutil,statistics
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'results';W=R/'results_whole';S=R/'stale_compaction_only_v1';S.mkdir(exist_ok=True)
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2))
old=json.loads((O/'summary_100.json').read_text());whole=json.loads((W/'summary_100.json').read_text());rng=random.Random(20261129);changes=[]
for name in ['summary_100.json','aggregate.json','extra_aggregate.json','sample_manifest.json','strict_error_aggregate.json','step_length_aggregate.json']:
 if (O/name).exists() and not (S/name).exists():shutil.copy2(O/name,S/name)
(S/'README.md').write_text('STALE: initial compaction-only sample, superseded by corrected 94 compaction + 6 whole main sample. Do not cite old error regex counts or old aggregate as final.\n')
for b,n in [('blender',2),('threejs',4)]:
 slots=sorted(rng.sample([x['sample'] for x in old if x['backend']==b and x['length_stratum']=='short'],n));new=sorted([x for x in whole if x['backend']==b],key=lambda x:x['sample'])
 for slot,w in zip(slots,new):
  prev=next(x for x in old if x['sample']==slot);old.remove(prev);original_sample=w['sample'];w['sample']=slot;w['length_stratum']='short_whole';w['structurally_complete_candidate']=True;old.append(w)
  changes.append({'slot':slot,'excluded_compaction_group':prev['group'],'included_whole_group':w['group'],'selection':'All six whole main rows included; replace same-backend original short-bin slots by seed20261129, without reference to quality.'})
  for suffix in ['.json','_timeline.json','.html']:
   src=W/'cases'/f'{original_sample:03d}{suffix}';dst=O/'cases'/f'{slot:03d}{suffix}'
   if src.exists():shutil.copy2(src,dst)
  dump(O/'cases'/f'{slot:03d}.json',w)
def source_family(group):
 m=re.match(r'(cc-[^_]+_[a-f0-9]{20})(?:-|$)',group)
 return m[1] if m else group.split('-main')[0]
for x in old:x['family']=source_family(x['group'])
old.sort(key=lambda x:x['sample']);assert len(old)==100 and collections.Counter(x['backend'] for x in old)=={'blender':60,'threejs':40}
assert len({x['family'] for x in old})==100
for x in old:
 for k in ['error_result_candidates','error_categories','error_then_later_nonerror_candidates','recovery_evidence']:x.pop(k,None)
 x['quality_assessment']='Programmatic full-span scan; bounded evidence cards available; full CoT not read. Deep cases separately documented.'
dump(O/'summary_100.json',old)
allrec=[m for x in old for m in x['records_metrics']];dump(O/'record_metrics.json',allrec)
gs=json.loads((R/'inventory/groups.json').read_text())
for g in gs:g['family']=source_family(g['group'])
frame={'downloaded_groups':len(gs),'downloaded_task_families_corrected':len({g['family'] for g in gs}),'family_parser':'20-hex task root for ddb2m; asset task prefix before main suffix. Initial sampling grouped furniture IDs conservatively under a shared prefix; final manifest corrects identities but preserves the already sampled compaction cohort, so inclusion weights are not self-weighted.','compaction_groups':sum(g['kinds'].get('before',0)>0 for g in gs),'whole_main_groups':6,'excluded_agent_subtrajectory_groups':[g['group'] for g in gs if g['kinds'].get('whole') and '-agent-' in g['group']],'eligible_main_groups':192,'selected_groups':100,'selected_compaction_groups':94,'selected_whole_main_groups':6,'sampling_seed':20261128,'correction_seed':20261129,'method':'Initially sampled by backend and empirical action-text-length thirds among compaction groups. Corrected to explicitly cover all six complete whole main records, replacing same-backend random short-bin slots. Clustered shard sample with deliberate short-whole coverage; not a self-weighted sample of the full release or paper corpus.','changes':changes,'source_group_table':[{k:g[k] for k in ['group','family','backend','kinds','records']} for g in gs]}
dump(O/'sampling_frame_and_correction.json',frame);dump(O/'sample_manifest.json',{'seed':20261128,'correction_seed':20261129,'method':frame['method'],'population_groups':193,'eligible_main_groups':192,'samples':[{k:x[k] for k in ['sample','group','family','backend','length_stratum','records','structurally_complete_candidate']} for x in old]})
metrics=['unique_text_tokens','unique_text_tokens_27b','reasoning_tokens','tool_argument_tokens','tool_result_text_tokens','exported_record_text_tokens','max_record_text_tokens','target_text_tokens','unique_calls','images_unique']
agg={'version':'corrected_v2_94_compaction_6_whole','sample_count':100,'backend':{'blender':60,'threejs':40},'tokenizer':'Qwen3.5-9B and official Qwen3.8-27B; independently encoded text fields, no chat template, images excluded.','metrics':{k:{'sum':sum(x[k] for x in old),'median':statistics.median(x[k] for x in old),'min':min(x[k] for x in old),'max':max(x[k] for x in old),'mean':statistics.mean(x[k] for x in old)} for k in metrics},'records_total':len(allrec),'record_kinds':dict(collections.Counter(x['kind'] for x in allrec)),'max_record_text_tokens':max(x['text_tokens'] for x in allrec),'max_record_fields_plus_tool_schema_tokens':max(x['text_tokens_with_tool_schema'] for x in allrec),'records_fields_plus_schema_over393216':sum(x['text_tokens_with_tool_schema']>393216 for x in allrec),'native_reasoning_present_samples':sum(x['native_reasoning_turns']>0 for x in old),'error_statistics':'Use strict_error_aggregate.json; broad regex candidates removed.','duplicate_trainable_call_ids':sum(x['duplicate_trainable_call_ids'] for x in old)}
dump(O/'aggregate.json',agg)
for stale in ['extra_aggregate.json','review_cards_100.json','deep_case_packets.json','reconstruction_compaction_checks.json','file_operations_100.json']:
 if (O/stale).exists():shutil.move(str(O/stale),str(S/stale))
# Recompute file-operation evidence and structural checks for the corrected sample.
fops=[];structure=[]
for x in old:
 seen=set();toolcounts=collections.Counter();paths=collections.Counter();readpaths=collections.Counter();calls=set();results=set();comp=[]
 for rid in x['records']:
  if '-compact_task-' in rid:continue
  with gzip.open(R/'clean'/(rid+'.json.gz'),'rt') as f:j=json.load(f)
  if '-compact_recovery-' in rid:
   fi=next((i for i,m in enumerate(j['messages']) if m['role']=='assistant'),len(j['messages']));prefix=j['messages'][:fi]
   comp.append({'record_id':rid,'prefix_image_count':sum('"type": "image"' in json.dumps(m) for m in prefix),'summary_user_chars':sum(len(str(m.get('content'))) for m in prefix if m['role']=='user')})
  for m in j['messages']:
   if m['role']=='tool':results.add(m.get('tool_call_id'))
   for c in m.get('tool_calls',[]):
    cid=c.get('id');calls.add(cid)
    if cid in seen:continue
    seen.add(cid);name=c.get('function',{}).get('name');a=c.get('function',{}).get('arguments',{})
    try:a=json.loads(a) if isinstance(a,str) else a
    except:a={}
    if not isinstance(a,dict):a={}
    toolcounts[name]+=1
    if name=='Write':paths[str(a.get('file_path','unknown'))]+=1
    if name=='Read':readpaths[str(a.get('file_path','unknown'))]+=1
    if name=='Bash':
     cmd=str(a.get('command',''))
     if re.search(r'write_text|write_bytes|open\(.{0,200}["\x27]w|cat\s*>|tee\s+',cmd,re.S):toolcounts['Bash_write_candidate']+=1
     if re.search(r'sed\s+-i|perl\s+-[^ ]*i|\.replace\(|apply_patch|patch\s',cmd):toolcounts['Bash_patch_candidate']+=1
     paths.update(re.findall(r'cat\s*>\s*([^\s;]+)',cmd))
 assert not (calls-results) and not (results-calls),(x['sample'],'unpaired calls/results')
 fops.append({'sample':x['sample'],'tool_counts':dict(toolcounts),'same_explicit_file_written_multiple':sum(v>1 for v in paths.values()),'repeated_explicit_Read_paths':sum(v>1 for v in readpaths.values())})
 structure.append({'sample':x['sample'],'group':x['group'],'missing_observations':0,'orphan_observations':0,'compactions':comp})
dump(O/'file_operations_100.json',fops);dump(O/'reconstruction_compaction_checks.json',structure)
print('DONE_CORRECTED',json.dumps({'changes':changes,'new_mean_tokens':agg['metrics']['unique_text_tokens']['mean'],'new_min_tokens':agg['metrics']['unique_text_tokens']['min'],'records':len(allrec)}),flush=True)
