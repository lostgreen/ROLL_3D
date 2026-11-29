"""Local, offline checks and a single HTML with embedded comparison images."""
from pathlib import Path
import base64,datetime,hashlib,html,json,mimetypes,sys
from urllib.parse import quote
from PIL import Image
ROOT=Path(sys.argv[1]).resolve()
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stamp(p):return datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat()
def local(path,base):
    p=(base/path).resolve()
    return p if p.is_relative_to(base.resolve()) and p.is_file() else None
def image(p,label):
    if not p or not p.exists():return '<p>'+html.escape(label)+'：未交付或暂无图</p>'
    with Image.open(p) as im:im.verify()
    mime=mimetypes.guess_type(p.name)[0] or 'image/png'
    return '<figure><figcaption>'+html.escape(label)+'</figcaption><img src="data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()+'"></figure>'
def link(p,label):return '<a href="'+quote(str(p.relative_to(ROOT)))+'">'+html.escape(label)+'</a>'
rows=[]
ds_metric_path=ROOT/'public_ds_family_metrics.json'
ds_metrics=read(ds_metric_path).get('rows',[]) if ds_metric_path.exists() else []
groups={
    '01_single_brass_wall_sconce':'cc-asset500en_furniture_023_blender-main',
    '02_interior_future_bedroom':'cc-ddb2m_f2caf3094c122dce38c2-main-main',
    '03_complex_chinese_restaurant':'cc-ddb2m_ad5cddf60f22e735e485-main-main',
}
visual_notes={
    '01_single_brass_wall_sconce':'Qwen的灯罩、护杆、螺旋灯丝、弯管与安装盘已清楚可辨，金属外观有效；顶盖、下部腔体和连接比例仍与参考不同，背后有额外承载面。公开DS观测的部件层次更丰富，也存在比例差异。',
    '02_interior_future_bedroom':'Qwen主要对象齐全，人物、床品和小物仍较粗，地板外围留白偏大；公开筛选DS观测的构图和细节更接近参考。该参考为等距剖切/diorama，不是自然人眼视角泛化证据。',
}
for status_path in sorted((ROOT/'runs').glob('*/status.json')):
    run=status_path.parent;s=read(status_path);assert s['phase']=='terminal'
    audit=read(run/'delivery_audit.json');out=run/'output';final=out/'final.png';viewed=[]
    for p in sorted(run.glob('decision_*/tools.json')):
        n=int(p.parent.name.split('_')[1]);following=(run/f'decision_{n+1:03d}/record.json').exists()
        for x in read(p):
            obs=x.get('observation',{})
            if x['name']=='view_image' and obs.get('sha256'):
                viewed.append(dict(decision=n,path=obs['image_path'],sha256=obs['sha256'],view_record_saved_at_utc=stamp(p),followed_by_successful_model_response=following))
    final_info=None
    if final.exists():
        with Image.open(final) as im:dimensions=list(im.size);im.verify()
        final_info=dict(path='final.png',bytes=final.stat().st_size,sha256=sha(final),mtime_utc=stamp(final),dimensions=dimensions)
        final_info['matching_view_decisions']=[x['decision'] for x in viewed if x['sha256']==final_info['sha256']]
        final_info['matching_view_followed_by_model_response']=any(x['sha256']==final_info['sha256'] and x['followed_by_successful_model_response'] for x in viewed)
    original=[]
    for info in s.get('files',[]):
        p=local(info['path'],out)
        original.append({**info,'still_exists':bool(p),'hash_unchanged_since_model_terminal':sha(p)==info['sha256'] if p else False})
    scripts=[p for p in out.rglob('*.py') if p.is_file() and not p.is_symlink()];source='\n'.join(p.read_text(errors='replace') for p in scripts)
    common=read(run/'common_text_metrics.json') if (run/'common_text_metrics.json').exists() else {}
    checks=dict(id=run.name,model_state=s['state'],model_stop_reason=s.get('reason'),final_png=final_info,successful_view_image_records=viewed,original_delivery_files=original,common_text_metrics=common,
        original_files_preserved=all(x['hash_unchanged_since_model_terminal'] for x in original),scene_reopen_audit=audit,
        functional_checks=dict(applies_to_wall_sconce=run.name=='01_single_brass_wall_sconce',GuardRods_identifier_in_source='GuardRods' in source,guard_named_objects=audit.get('scene',{}).get('guard_named_objects',[]),required_detail_camera_present='CAM_Detail_ArmPlate' in audit.get('scene',{}).get('cameras',[]),inspection_cameras=audit.get('scene',{}).get('inspection_cameras',[]),inspection_camera_name_heuristic_not_requirement_check=True,guard_toggle_runtime_independently_verified=False,inspection_framing_independently_verified=False),no_quality_refinement_API=True)
    (run/'final_delivery_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n');rows.append(checks)
(ROOT/'final_delivery_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(ROOT/'batch_status.json').write_text(json.dumps(dict(complete=len(rows)==3,source='Offline aggregation of actual terminal per-task states, not orchestration collision logs',rows=[dict(id=x['id'],state=x['model_state'],reason=x['model_stop_reason']) for x in rows]),indent=2)+'\n')
parts=['<!doctype html><meta charset="utf-8"><title>Qwen公开三任务小样</title><style>body{font:16px system-ui;max-width:1600px;margin:24px auto;background:#f3f5f7;padding:0 14px}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}figure{margin:0}img{width:100%;max-height:600px;object-fit:contain}section{background:#fff;margin:20px 0;padding:22px}td,th{padding:7px;text-align:left;border-bottom:1px solid #ddd}p{line-height:1.6}code{overflow-wrap:anywhere}@media(max-width:850px){.grid{grid-template-columns:1fr}}</style><h1>Qwen：发布任务上的三次单轨迹小样</h1><p>图像内嵌本HTML，完整CoT与工程保留artifact链接。输入为完整原始任务和首次Read发布图像；实际Blender4.5.12、隔离exec/view_image、Qwen SSE、100轮/7200秒、32768输出/16384 thinking、append-only，无384K压缩。此为公开fallback式adapter，非论文ClaudeCode+MCP完整复现。</p><p>公开DS图是筛选后命名final.png的Read观察JPEG，未独立重开其工程；相机、光照、过程预算不同。并列用于观察，不据此宣称公平胜负。模型complete、文件名和文件存在不替代质量。</p>']
root_links=[(ROOT/name,label) for name,label in [('config.json','执行参数'),('system_prompt.txt','实际system与运行环境'),('prompt_adaptation.json','原任务适配说明'),('isolation_receipt.json','隔离实测收据'),('public_ds_family_metrics.json','公开DS去重投入'),('final_delivery_summary.json','三题交付核对')] if (ROOT/name).exists()]
parts.append('<p>'+' · '.join(link(p,label) for p,label in root_links)+'</p>')
for x in rows:
    sid=x['id'];run=ROOT/'runs'/sid;a=x['scene_reopen_audit'];out=run/'output';refs=[p for p in (run/'task').iterdir() if p.suffix.lower() in ['.png','.jpg']]
    final=out/'final.png';ds=ROOT/'public_ds'/sid/'public_ds_observed.jpg';parts.append('<section><h2>'+html.escape(sid)+'</h2><div class="grid">')
    parts.extend([image(refs[0] if refs else None,'发布输入参考'),image(final if final.exists() else None,'Qwen原始交付final.png'),image(ds,'发布DS筛选final.png的Read观察')]);parts.append('</div>')
    if sid in visual_notes:parts.append('<p>'+html.escape(visual_notes[sid])+'</p>')
    dm=next((d for d in ds_metrics if d['group']==groups[sid]),None)
    if dm:
        qc=x['common_text_metrics'].get('reasoning_tokens',0);qtools=sum(a['native_tool_counts'].values())
        parts.append('<table><tr><th>轨迹</th><th>决策</th><th>工具请求</th><th>CoT公共tokens</th></tr>'+f'<tr><td>本次Qwen单次rollout</td><td>{a["turns"]}</td><td>{qtools}</td><td>{qc:,}</td></tr><tr><td>公开DS筛选发布轨迹</td><td>{dm["unique_assistant_turns"]}</td><td>{dm["unique_calls"]}</td><td>{dm["reasoning_tokens"]:,}</td></tr></table><p>公开DS按跨compact记录去重文本计数，并非其原始API账单；工具请求与底层Bash操作不等价。投入和筛选差异不能由单次图像比较消除。</p>')
    preview=out/'__audit_reopened.png'
    if preview.exists():parts.append('<details><summary>保存工程重开渲染（独立辅助核查，不替换原始交付图）</summary>'+image(preview,'Qwen工程重开辅助渲染')+'</details>')
    parts.append('<p>'+html.escape(f"{a['turns']}轮；{x['model_state']}/{x['model_stop_reason']}；API {a['api_seconds']:.1f}s；模型活跃墙钟{a.get('wall_seconds',0):.1f}s；输入{a['input_tokens']:,}/输出{a['output_tokens']:,} provider tokens；CoT公共tokens {x['common_text_metrics'].get('reasoning_tokens','未统计')}；非零exec/tool-error记录{a['tool_error_count']}（不自动等于建模失败）。")+'</p>')
    if x['final_png']:
        f=x['final_png'];parts.append('<p><code>'+html.escape(f"final.png：{f['bytes']} bytes；mtime {f['mtime_utc']}；SHA256 {f['sha256']}；同hash看图轮次{f['matching_view_decisions']}；后续成功模型响应消费图像={f['matching_view_followed_by_model_response']}")+'</code></p>')
    functional_note='；GuardRods运行切换与CAM_Detail_ArmPlate取景未独立验证，仅列已有代码/场景证据' if sid=='01_single_brass_wall_sconce' else ''
    parts.append('<p>所有原始交付文件哈希保留='+str(x['original_files_preserved'])+functional_note+'。费用费率未核验，保留usage，运输失败未知usage另列。</p>')
    paths=[(run/'task/task.txt','原始完整任务'),(run/'reasoning.txt','完整原生CoT'),(run/'final_delivery_checks.json','文件/功能/看图收据'),(run/'status.json','原始状态和usage')]
    paths += [(out/info['path'],info['path']) for info in x['original_delivery_files'] if info['still_exists'] and (Path(info['path']).suffix.lower() in ['.blend','.glb','.gltf','.py','.md'] or 'readme' in Path(info['path']).name.lower())]
    parts.append('<p>'+' · '.join(link(p,label) for p,label in paths if p.exists())+'</p></section>')
(ROOT/'index.html').write_text(''.join(parts))
print(json.dumps(dict(terminal_cases=len(rows),single_file_embedded_images=True,index_bytes=(ROOT/'index.html').stat().st_size,all_original_delivery_files_preserved=all(x['original_files_preserved'] for x in rows))))
