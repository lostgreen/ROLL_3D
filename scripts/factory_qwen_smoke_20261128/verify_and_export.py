"""Offline delivery checks and gallery; executes saved blends only in isolation."""
from pathlib import Path
from collections import Counter
import base64,hashlib,html,json,shlex,struct,tarfile,time
from isolated_exec import execute,ROOT
from PIL import Image
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def safe_files(base):return [p for p in base.rglob('*') if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(base.resolve())]
VERIFY='''import bpy,json,pathlib
s=bpy.context.scene
r={'blender_version':bpy.app.version_string,'objects':len(s.objects),'meshes':sum(o.type=='MESH' for o in s.objects),'cameras':[o.name for o in s.objects if o.type=='CAMERA'],'active_camera':s.camera.name if s.camera else None,'lights':sum(o.type=='LIGHT' for o in s.objects),'polygons':sum(len(o.data.polygons) for o in s.objects if o.type=='MESH'),'materials':len(bpy.data.materials),'guard_named_objects':[o.name for o in s.objects if 'guard' in o.name.lower()],'inspection_cameras':[o.name for o in s.objects if o.type=='CAMERA' and 'inspect' in o.name.lower()],'missing_images':[im.filepath for im in bpy.data.images if im.filepath and not im.packed_file and im.source=='FILE' and not pathlib.Path(bpy.path.abspath(im.filepath)).exists()]}
if s.camera:
 s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=16;s.cycles.use_denoising=True;s.render.threads_mode='FIXED';s.render.threads=4;s.render.resolution_percentage=100
 scale=min(1.,768/max(s.render.resolution_x,s.render.resolution_y));s.render.resolution_x=max(32,int(s.render.resolution_x*scale));s.render.resolution_y=max(32,int(s.render.resolution_y*scale));s.render.image_settings.file_format='PNG';s.render.filepath='/output/__audit_reopened.png';bpy.ops.render.render(write_still=True);r['reopened_render']=True
pathlib.Path('/output/__audit_scene.json').write_text(json.dumps(r,indent=2))
'''
def verify(run):
    status=read(run/'status.json');output=run/'output';files=safe_files(output);blends=[p for p in files if p.suffix.lower()=='.blend']
    preferred=next((p for p in blends if p.name=='scene.blend'),None);blend=preferred or (max(blends,key=lambda p:p.stat().st_mtime) if blends else None)
    result=dict(id=run.name,phase='offline_verified',model_state=status['state'],model_reason=status.get('reason'),turns=status['turn'],wall_seconds=status.get('wall_seconds'),blender_present=bool(blends),glb_files=[str(p.relative_to(output)) for p in files if p.suffix.lower() in ['.glb','.gltf']],python_scripts=[str(p.relative_to(output)) for p in files if p.suffix.lower()=='.py'],readmes=[str(p.relative_to(output)) for p in files if 'readme' in p.name.lower()],automatic_checks_are_quality_scores=False)
    if blend:
        before=sha(blend);command='blender --background --disable-autoexec --threads 4 '+shlex.quote('/output/'+str(blend.relative_to(output)))+' --python-expr '+shlex.quote(VERIFY)
        folder=run/'offline_verification'
        if folder.exists():folder=run/('offline_verification_'+str(time.time_ns()))
        tool=execute(run/'task',output,command,folder,300)
        result.update(final_blend=str(blend.relative_to(output)),blend_sha256=before,source_unchanged=sha(blend)==before,reopen_exit_code=tool['exit_code'],reopen_timeout=tool['timed_out'])
        if (output/'__audit_scene.json').exists():result['scene']=read(output/'__audit_scene.json')
    validations=[]
    for p in files:
        if p.suffix.lower()!='.glb':continue
        try:
            with p.open('rb') as f:
                header=f.read(20);magic,version,total,chunk_size,chunk_type=struct.unpack('<4sIIII',header)
                assert magic==b'glTF' and version==2 and total==p.stat().st_size and chunk_type==0x4e4f534a and chunk_size<20_000_000
                gltf=json.loads(f.read(chunk_size));uris=[x.get('uri','') for key in ['buffers','images'] for x in gltf.get(key,[]) if x.get('uri')]
            validations.append(dict(file=str(p.relative_to(output)),valid_header=True,meshes=len(gltf.get('meshes',[])),nodes=len(gltf.get('nodes',[])),cameras=len(gltf.get('cameras',[])),external_uris=[u for u in uris if not u.startswith('data:')]))
        except Exception as e:validations.append(dict(file=str(p.relative_to(output)),valid_header=False,error=type(e).__name__))
    result['glb_validation']=validations
    records=status.get('records',[]);reasonings=[];calls=[];errors=[]
    for p in sorted(run.glob('decision_*')):
        for ap in p.glob('attempt_*/assistant.json'):
            a=read(ap);reasonings.append(a.get('reasoning_content') or a.get('reasoning') or '')
        if (p/'tools.json').exists():
            for x in read(p/'tools.json'):
                calls.append(x['name']);obs=x['observation']
                if obs.get('tool_error') or obs.get('exit_code',0)!=0:errors.append(dict(turn=p.name,tool=x['name'],error=obs.get('tool_error') or 'exec_nonzero',exit_code=obs.get('exit_code')))
    result.update(api_seconds=sum(x.get('seconds',0) for x in records),input_tokens=sum(x.get('input_tokens') or 0 for x in records),cached_tokens=sum(x.get('cached_tokens') or 0 for x in records),output_tokens=sum(x.get('output_tokens') or 0 for x in records),provider_reasoning_tokens=sum(x.get('reasoning_tokens') or 0 for x in records),reasoning_chars=sum(map(len,reasonings)),native_tool_counts=dict(Counter(calls)),tool_error_count=len(errors),tool_errors=errors,transport_failures=len(status.get('transport_failures',[])),unverified_price_no_currency_cost=True)
    (run/'reasoning.txt').write_text('\n\n'.join(f'--- Turn {i+1} ---\n{r}' for i,r in enumerate(reasonings)))
    dump(run/'delivery_audit.json',result);return result
def build():
    rows=[read(p) for p in sorted((ROOT/'runs').glob('*/delivery_audit.json'))];dump(ROOT/'summary.json',rows)
    parts=['<!doctype html><meta charset="utf-8"><title>Qwen公开任务小样</title><style>body{font:16px system-ui;max-width:1500px;margin:24px auto;background:#f5f6f8}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{max-width:100%;max-height:520px}section{background:white;padding:20px;margin:20px}pre{white-space:pre-wrap}</style><h1>Qwen · 发布任务上的单次可复现小样</h1><p>3个完整原始任务与首次Read发布参考图；不称原始磁盘PNG。Qwen SSE + 隔离exec/view_image，100轮/7200秒、32768输出/16384 thinking、append-only。实际Blender4.5.12；非ClaudeCode+MCP/论文完整复现，无384K压缩。发布DS图若存在为已筛选轨迹的末次观察，非统一终局机位，不据此宣称公平胜负。模型结束与文件存在均不等价质量合格。</p>']
    for row in rows:
        sid=row['id'];run=ROOT/'runs'/sid;refs=[p for p in (run/'task').iterdir() if p.suffix.lower() in ['.jpg','.png']]
        preview=run/'output/__audit_reopened.png';ds=ROOT/'public_ds'/sid/'public_ds_observed.jpg'
        parts.append('<section><h2>'+html.escape(sid)+'</h2><div class="grid">')
        for label,p in [('发布输入参考',refs[0] if refs else None),('Qwen保存工程重开渲染',preview),('发布DS筛选 final.png 的 Read 观察图',ds)]:
            parts.append('<div>'+label+(f'<img src="{html.escape(str(p.relative_to(ROOT)))}">' if p and p.exists() else '<p>暂无可用图</p>')+'</div>')
        parts.append('</div><p>'+html.escape(f"{row['turns']}轮；{row['model_state']}/{row['model_reason']}；API {row['api_seconds']:.1f}s；输出tokens {row['output_tokens']}；原生reasoning chars {row['reasoning_chars']}；工具错误 {row['tool_error_count']}")+'</p>')
        for label,name in [('原始完整任务','task/task.txt'),('原生CoT','reasoning.txt'),('交付核查','delivery_audit.json'),('完整状态与usage','status.json')]:parts.append(f'<a href="runs/{sid}/{name}">{label}</a> · ')
        parts.append('</section>')
    (ROOT/'index.html').write_text(''.join(parts));return rows
if __name__=='__main__':
    seen=set()
    while len(seen)<3:
        for p in sorted((ROOT/'runs').glob('*/status.json')):
            if p.parent.name in seen or read(p).get('phase')!='terminal':continue
            if not (p.parent/'delivery_audit.json').exists():verify(p.parent)
            seen.add(p.parent.name);rows=build();print(json.dumps({'verified':len(seen),'latest':p.parent.name,'rows':len(rows)}),flush=True)
        if len(seen)<3:time.sleep(15)
    files=[p for p in safe_files(ROOT) if p.suffix.lower() in ['.jpg','.png','.blend','.glb','.gltf','.py','.txt','.md','.json','.html'] and not any(x.startswith('namespace_root') or x.startswith('preflight') or x.startswith('attempt_') for x in p.relative_to(ROOT).parts)]
    dest=ROOT/'review_bundle.tar.gz'
    with tarfile.open(dest,'w:gz') as t:
        for p in files:t.add(p,arcname=str(p.relative_to(ROOT)))
    dump(ROOT/'review_receipt.json',dict(path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest),files=len(files),raw_requests_responses_retained_remotely=True,no_credentials=True))
