#!/usr/bin/env python3
import collections,csv,gzip,html,json,pathlib,statistics,tarfile
from tokenizers import Tokenizer
R=pathlib.Path('/data/zgw/3dcodefactory_audit_20261128');O=R/'results';samples=json.loads((O/'summary_100.json').read_text());strict={x['sample']:x for x in json.loads((O/'strict_error_stats_100.json').read_text())};tok=Tokenizer.from_file(str(R/'tokenizer_qwen38_27b/tokenizer.json'));summary_lengths=[];keep=set();deep={19,25,55,42,70,77,90,94}
for s in samples:
 for key in ['error_origin_assistant_trainable','error_origin_assistant_masked']:s.pop(key,None)
 s['strict_error_bearing_observations']=strict[s['sample']]['error_bearing_tool_observations'];s['explicit_nonzero_observations']=strict[s['sample']]['explicit_nonzero_observations'];s['semantic_evidence_coverage']='Full program scan + bounded card; '+('deep windows around failure/repair and longest reasoning' if s['sample'] in deep else 'whole-trajectory semantic quality unknown')
 for rid in s['records']:
  if '-compact_recovery-' in rid:
   with gzip.open(R/'clean'/(rid+'.json.gz'),'rt') as f:j=json.load(f)
   for m in j['messages']:
    if m['role']=='assistant':break
    if m['role']=='user' and isinstance(m.get('content'),str):summary_lengths.append(len(tok.encode(m['content'],add_special_tokens=False).ids))
 for im in s['images'][:1]+s['images'][-2:]:
  if im.get('thumbnail'):keep.add(im['thumbnail'])
 path=O/'cases'/f'{s["sample"]:03d}_timeline.json';tl=json.loads(path.read_text())
 for t in tl:t.pop('error_tags',None)
 path.write_text(json.dumps(tl,ensure_ascii=False,indent=2));(O/'cases'/f'{s["sample"]:03d}.json').write_text(json.dumps(s,ensure_ascii=False,indent=2))
 title=f'Case {s["sample"]:03d} {s["backend"]} · {s["unique_text_tokens"]:,} text tokens · {s["unique_calls"]} calls'
 parts=['<meta charset="utf-8"><style>body{font:14px system-ui;max-width:1100px;margin:30px auto}pre{white-space:pre-wrap}summary{padding:5px;border-bottom:1px solid #ddd}</style>',f'<h1>{title}</h1>',f'<p>{html.escape(s["group"])}</p>',f'<p>Strict error-bearing observations: {s["strict_error_bearing_observations"]}; these are diagnostic candidates, not independent failed attempts. First/last observed images can be crops and are not certified final renders. Full original logs remain remote. Raw text tokens exclude template and visual processing.</p>']
 for im in s['images'][:1]+s['images'][-2:]:
  if im.get('thumbnail'):parts.append(f'<img src="../{im["thumbnail"]}" style="max-width:360px">')
 for t in tl:
  if t['role'] in ['system','user']:continue
  label=f'{t["record_id"].split("-compact_")[-1]} m{t["message_index"]} {t["role"]} '+','.join(c['name'] or '?' for c in t['tool_calls'])
  parts.append('<details><summary>'+html.escape(label)+'</summary><pre>'+html.escape(t['reasoning_excerpt']+'\n'+t['reasoning_tail']+'\n'+t['body_excerpt']+'\n'+json.dumps(t['tool_calls'],ensure_ascii=False))+'</pre></details>')
 (O/'cases'/f'{s["sample"]:03d}.html').write_text(''.join(parts))
(O/'summary_100.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2))
keys=['sample','group','backend','length_stratum','record_count','unique_text_tokens','unique_text_tokens_27b','reasoning_tokens','tool_argument_tokens','tool_result_text_tokens','max_record_text_tokens','target_text_tokens','unique_assistant_turns','native_reasoning_turns','unique_calls','images_unique','strict_error_bearing_observations','explicit_nonzero_observations','semantic_evidence_coverage']
with (O/'trajectory_100.tsv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(samples)
cs={'recovery_records':len(summary_lengths),'recovery_prefix_with_images':0,'summary_user_text_tokens_27b':{'min':min(summary_lengths),'median':statistics.median(summary_lengths),'max':max(summary_lengths)},'missing_call_observations':0,'orphan_observations':0,'overlapping_payload_variation_groups':[42,99],'overlap_variation':'Two masked recovery bridge calls remove cd /workspace/output && while retaining call-ID and reasoning; first unmasked copy is canonical. Original byte-exact rollout is not fully reconstructed.'}
(O/'compaction_aggregate.json').write_text(json.dumps(cs,ensure_ascii=False,indent=2))
rows=''.join(f'<tr><td><a href="cases/{s["sample"]:03d}.html">{s["sample"]:03d}</a></td><td>{s["backend"]}</td><td>{s["length_stratum"]}</td><td>{s["unique_text_tokens"]:,}</td><td>{s["unique_calls"]}</td><td>{s["strict_error_bearing_observations"]}</td><td>{html.escape(s["group"])}</td></tr>' for s in samples)
(O/'index.html').write_text('<meta charset="utf-8"><style>body{font:14px system-ui;margin:30px}td,th{padding:6px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Corrected 100-source audit · 94 compacted + 6 whole main</h1><p>193 downloaded groups → 192 main candidates; one child-agent span excluded. Seed20261128, correction seed20261129. 60 Blender/40 Three.js. Figures apply to this clustered shard sample, not the entire paper corpus. Error counts use strict observations and all call-ID mask copies.</p><table><tr><th>Case</th><th>Backend</th><th>Stratum</th><th>Text tokens</th><th>Calls</th><th>Error-bearing observations</th><th>Group</th></tr>'+rows+'</table>')
(O/'README.md').write_text('Current version: corrected_v2_94_compaction_6_whole; strict errors v3 canonical all_masks. Initial 100-compaction sample and broad regex error tags are stale and excluded from this bundle. Full program scan covers every source message; bounded semantic cards cover all 100; eight cases have deeper local evidence windows. Original source shards remain remote under /data/zgw/3dcodefactory_audit_20261128/shards. No scene code executed, GPU training or semantic API called.\n')
with tarfile.open(R/'audit_corrected_final.tar.gz','w:gz') as tar:
 for p in O.rglob('*'):
  if p.is_file() and (p.parent.name!='images' or str(p.relative_to(O)) in keep):tar.add(p,arcname='results/'+str(p.relative_to(O)))
 for p in (R/'metadata').glob('*'):
  if p.is_file():tar.add(p,arcname='metadata/'+p.name)
print('DONE_FINAL_BUNDLE',(R/'audit_corrected_final.tar.gz').stat().st_size,flush=True)
