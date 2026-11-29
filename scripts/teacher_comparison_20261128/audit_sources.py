"""Read-only Blender metadata and copy last existing historical observations."""
from pathlib import Path
import hashlib,json,shutil
import bpy
ROOT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows={}
for sid,source in read(ROOT/'historical_qwen_sources.json').items():
    blend=Path(source['blend']);before=sha(blend)
    bpy.ops.wm.open_mainfile(filepath=str(blend),use_scripts=False,load_ui=False)
    s=bpy.context.scene;camera=s.camera
    task=read(ROOT/'qwen/public'/sid/'task.json')
    rows[sid]=dict(source=str(blend),source_sha256=before,blender_version=bpy.app.version_string,
        render={k:getattr(s.render,k) for k in ['engine','resolution_x','resolution_y','resolution_percentage','pixel_aspect_x','pixel_aspect_y','use_border','film_transparent']},
        cycles={k:getattr(s.cycles,k) for k in ['device','samples','seed','use_denoising']},
        color={k:getattr(s.view_settings,k) for k in ['view_transform','look','exposure','gamma']},
        camera=dict(name=camera.name,matrix_world=[list(x) for x in camera.matrix_world],lens=camera.data.lens,sensor_width=camera.data.sensor_width,sensor_fit=camera.data.sensor_fit) if camera else None,
        public_camera_protocol=task['public_camera_protocol'],lights=[dict(name=o.name,type=o.data.type,energy=o.data.energy) for o in s.objects if o.type=='LIGHT'],
        material_count=len(bpy.data.materials),export_changes=['new fixed public camera','JPEG format quality90','clip_start=.05 clip_end=200','pixel_aspect=1 use_border=False film_transparent=False','same documented Cycles CPU12 seed20261120 denoise640x480'],
        export_preserves=['geometry','source materials before auxiliary cutaway','lights','world','view transform/exposure/gamma'],source_saved=False)
    run=Path(source['run_root']);episode=Path(read(run/'status.json')['episode']);images=sorted(episode.glob('public_observation_*.png'))
    if images:
        original=images[-1];dest=ROOT/'comparison'/sid/'qwen/historical_last_observation.png';shutil.copyfile(original,dest)
        rows[sid]['historical_observation']=dict(source=str(original),copy=str(dest),sha256=sha(original),note='Existing last automatic observation; its original active camera is preserved in source metadata. No rerender.')
    assert sha(blend)==before
out=ROOT/'source_render_audit.json';out.write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps({'source_audits':len(rows),'path':str(out),'all_source_hashes_unchanged':True}))
