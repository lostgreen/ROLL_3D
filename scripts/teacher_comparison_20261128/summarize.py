"""Aggregate real trajectories into a portable review gallery and metrics."""
from pathlib import Path
from collections import Counter
import csv,gzip,hashlib,html,json,shutil,sys,time
ROOT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def main():
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/m2v_intern/xuboshen/models/Qwen3.5-9B',local_files_only=True,trust_remote_code=True)
    def tok(s):return len(tokenizer.encode(s,add_special_tokens=False))
    frozen=read(ROOT/'frozen_tasks.json');rows=[]
    for task in frozen['rows']:
        sid=task['id'];dest=ROOT/'comparison'/sid;dest.mkdir(parents=True,exist_ok=True)
        public=read(Path(task['task_path']))
        for i,r in enumerate(public['references']):
            target=dest/f'reference_{i}.jpg'
            if not target.exists():shutil.copy2(r['image'],target)
        for label in ['ds','qwen']:
            out=ROOT/label/'runs'/sid
            if label=='qwen' and (ROOT/'historical_qwen_sources.json').exists():out=Path(read(ROOT/'historical_qwen_sources.json')[sid]['run_root'])
            p=out/'status.json'
            if not p.exists():continue
            s=read(p);records=s.get('records',[]);reasoning=[];contents=[];actions=[];tools=[];errors=[];perstep=[];trace=[]
            for dec in sorted(out.glob('decision_*')):
                rr=read(dec/'record.json') if (dec/'record.json').exists() else {}
                for ap in sorted(dec.glob('attempt_*/assistant.json')):
                    a=read(ap);r=(a.get('reasoning_content') or '')+(a.get('reasoning') or '');content=a.get('content') or ''
                    acts=[x['function']['arguments'] for x in a.get('tool_calls',[])];names=[x['function']['name'] for x in a.get('tool_calls',[])]
                    reasoning.append(r);contents.append(content);actions.extend(acts);tools.extend(names)
                    perstep.append(dict(step=int(dec.name.split('_')[1]),native_calls=names,reasoning_chars=len(r),reasoning_student_tokens=tok(r),content_chars=len(content),action_student_tokens=sum(tok(x) for x in acts),tool_status=rr.get('tool_status'),tool_error=rr.get('tool_error'),api_seconds=rr.get('seconds'),tool_seconds=rr.get('tool_seconds')))
                    step=int(dec.name.split('_')[1]);event=Path(s['episode'])/f'step_{step:03d}/event.json' if s.get('episode') else None
                    feedback=read(event).get('feedback') if event and event.exists() else None
                    trace.append(dict(step=step,assistant_content=content,native_tool_calls=a.get('tool_calls',[]),feedback=feedback,record=rr,reasoning_chars=len(r),reasoning_artifact=f'{label}_reasoning.txt'))
            errors=[(i,r.get('tool_error')) for i,r in enumerate(records) if r.get('tool_error')]
            recovered=sum(any(x.get('tool')=='execute_blender_code' and x.get('tool_status') in {'succeeded','success','ok'} for x in records[i+1:]) for i,_ in errors)
            action_counts=Counter(actions);ngram=Counter()
            for r in reasoning:
                words=r.split();ngram.update(tuple(words[i:i+12]) for i in range(max(0,len(words)-11)))
            row=dict(id=sid,model=label,historical_qwen=label=='qwen' and (ROOT/'historical_qwen_sources.json').exists(),split='train',purpose='teacher_diagnostic',status=s.get('status'),steps=s.get('steps'),termination=s.get('termination_reason'),error=s.get('error'),wall_seconds=s.get('elapsed_seconds'),api_seconds=round(sum(x.get('seconds',0) for x in records),3),tool_seconds=round(sum(x.get('tool_seconds',0) for x in records),3),input_tokens=sum(x.get('input_tokens') or 0 for x in records),cached_tokens=sum(x.get('cached_tokens') or 0 for x in records),provider_output_tokens=sum(x.get('output_tokens') or 0 for x in records),provider_reasoning_tokens=sum(x.get('reasoning_tokens') or 0 for x in records),reasoning_chars=sum(map(len,reasoning)),reasoning_student_tokens=sum(map(tok,reasoning)),content_chars=sum(map(len,contents)),action_student_tokens=sum(map(tok,actions)),tool_calls=len(tools),tool_counts=dict(Counter(tools)),error_counts=dict(Counter(e for _,e in errors)),errors_followed_by_later_successful_code=recovered,duplicate_exact_actions=sum(n-1 for n in action_counts.values() if n>1),repeated_reasoning_12grams=sum(n-1 for n in ngram.values() if n>1),transport_failures=len(s.get('failed_transport_attempts',[])),unknown_usage_attempts=s.get('unknown_usage_attempts',0),quality_evaluated=False,perstep=perstep)
            observational={'reference_crop','scene_list_objects','render_scene_view'}
            obs=[x for x in perstep if x['native_calls'] and set(x['native_calls'])<=observational]
            edits=[x for x in perstep if 'execute_blender_code' in x['native_calls'] and x['tool_status'] in {'succeeded','success','ok'}]
            row.update(observation_decisions=len(obs),observation_reasoning_student_tokens=sum(x['reasoning_student_tokens'] for x in obs),first_successful_edit_step=edits[0]['step'] if edits else None,successful_edit_decisions=len(edits),pre_edit_observation_decisions=sum(x['step']<(edits[0]['step'] if edits else 999) for x in obs))
            row.update(tool_count_semantics='Native requests, including rejected multi-call requests; rejected calls were not executed.',observation_decision_semantics='Native observation intent, including rejected observation decisions; not a count of successful observations.')
            row['failed_transport_seconds']=round(sum(f.get('seconds',0) for f in s.get('failed_transport_attempts',[]) if f.get('type')!='LocalTransportTransitionGate'),3)
            recovery=out/'transport_recovery.json'
            if recovery.exists():
                prior=read(recovery);row.update(prior_transport_failures=prior['previous_real_http_attempts'],prior_unknown_usage_attempts=prior['unknown_usage_attempts'],prior_transport_seconds=prior['previous_api_seconds'],first_decision_real_attempt_budget_preserved=True)
                prior_state=read(Path(prior['prior_status']))
                row['wall_seconds_from_first_real_attempt']=s.get('updated_at',0)-prior_state.get('started_at',s.get('started_at',0))
                row['recovery_wait_seconds']=s.get('started_at',0)-prior_state.get('updated_at',s.get('started_at',0))
            row['active_api_seconds_including_failures']=row['api_seconds']+row['failed_transport_seconds']+row.get('prior_transport_seconds',0)
            rows.append(row)
            (dest/f'{label}_reasoning.txt').write_text('\n\n'.join(f'--- Step {i+1} ---\n{r}' for i,r in enumerate(reasoning)))
            dump(dest/f'{label}_metrics.json',row)
            dump(dest/f'{label}_actions_feedback.json',trace)
    dump(ROOT/'paired_metrics.json',rows)
    fields=list(dict.fromkeys(k for r in rows for k in r if k not in ['perstep','tool_counts','error_counts']))
    with (ROOT/'paired_metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
    e=html.escape;parts=['<!doctype html><meta charset="utf-8"><title>Teacher配对诊断</title><style>body{font:16px system-ui;margin:24px;background:#f5f6f8}img{width:100%;height:auto}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}section{background:white;padding:20px;margin:20px 0}pre{white-space:pre-wrap;font-size:12px}td,th{padding:7px;text-align:left}a{color:#1755a5}</style><h1>DS / Qwen Teacher 配对诊断</h1><p>5个现成训练场景，purpose=teacher_diagnostic；不能作为学生独立dev或未见泛化。主要对照复用历史Qwen发布轨迹，对比本轮DS；额外Qwen重跑只作独立诊断，不混入主表。历史131题使用既有retry17发布结果并明确标记。模型历史/配置与时间差异另记，不称同期完全受控对照。先看同机位图，再看动作与CoT。统一剖切为显示处理，同时保留raw原提交视图。</p>']
    for task in frozen['rows']:
        sid=task['id'];parts.append(f'<section><h2>{sid} · {e(task["room_class"])}</h2><p>{e(task["selection_reason"])}</p>')
        for i in range(2):
            parts.append('<div class="grid">')
            for label,filename in [('参考',f'reference_{i}.jpg'),('Qwen',f'qwen/raw_public_{i}.jpg'),('DS',f'ds/raw_public_{i}.jpg')]:parts.append(f'<div>{label}<img src="comparison/{sid}/{filename}"></div>')
            parts.append('</div><details><summary>统一剖切辅助查看（额外材质/墙体可见性处理，不作为提交主结果）</summary><div class="grid">')
            for label in ['qwen','ds']:parts.append(f'<div>{label}辅助<img src="comparison/{sid}/{label}/public_{i}.jpg"></div>')
            parts.append('</div></details>')
        parts.append('<table><tr><th>模型</th><th>步数/终止</th><th>API/工具/墙钟秒</th><th>reasoning学生tokens</th><th>工具错误/运输失败</th></tr>')
        for row in [x for x in rows if x['id']==sid]:
            parts.append(f'<tr><td>{row["model"]}</td><td>{row["steps"]}/{row["termination"]}</td><td>{row["api_seconds"]}/{row["tool_seconds"]}/{row["wall_seconds"]}</td><td>{row["reasoning_student_tokens"]}</td><td>{e(canon(row["error_counts"]))}/{row["transport_failures"]+row.get("prior_transport_failures",0)}</td></tr>')
        parts.append('</table>')
        for label in ['qwen','ds']:parts.append(f'<p>{label}: <a href="comparison/{sid}/{label}/raw_public_0.jpg">raw同机位</a> · <a href="comparison/{sid}/{label}_reasoning.txt">原生reasoning</a> · <a href="comparison/{sid}/{label}_actions_feedback.json">原生动作与反馈</a> · <a href="comparison/{sid}/{label}_metrics.json">逐步指标</a> · <a href="final_blends/{label}/{sid}.blend">最终blend</a></p>')
        parts.append('</section>')
    parts.append('<p>工具次数统计原生请求，含协议拒绝的多调用；被拒绝请求未执行。观察决策按调用意图归类，含被拒绝观察意图，不等于实际成功观察数。</p><p><a href="historical_qwen_sources.json">历史来源与参数</a> · <a href="source_binding_audit.json">五题S0/参考哈希一致性</a> · <a href="source_render_audit.json">原终局渲染设置</a> · <a href="engineering_usage.json">工程预试/误调用分账</a></p>')
    (ROOT/'index.html').write_text(''.join(parts))
    print(json.dumps({'rows':len(rows),'terminal':sum(x['status'] in ['complete','failed','stopped'] for x in rows),'gallery':str(ROOT/'index.html')},ensure_ascii=False))
if __name__=='__main__':main()
