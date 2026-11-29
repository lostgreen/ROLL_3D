"""Render fixed public cameras on submitted blends, geometry immutable."""
from pathlib import Path
import argparse,ast,hashlib,json,re,sys,time
ROOT=Path('/data/zgw/teacher_comparison_20261128')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
    import bpy
    from mathutils import Matrix
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--id',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    run=ROOT/a.model/'runs'/a.id
    if a.model=='qwen' and (ROOT/'historical_qwen_sources.json').exists():run=Path(read(ROOT/'historical_qwen_sources.json')[a.id]['run_root'])
    state=read(run/'status.json')
    episode=Path(state['episode']);source=episode/'scene.blend'
    if not source.exists():source=sorted(run.glob('state_*.blend'))[-1]
    source_sha=sha(source);out=ROOT/'comparison'/a.id/a.model;out.mkdir(parents=True,exist_ok=True)
    task=read(ROOT/a.model/'public'/a.id/'task.json');row=next(r for r in read(ROOT/'frozen_tasks.json')['rows'] if r['id']==a.id)
    path=Path('/m2v_intern/xuboshen/zgw/ROLL/artifacts/indoor_qwen_200rollout_20261121/source/cutaway_preview.py')
    tree=ast.parse(path.read_text());names={'bounds','candidates','camera_transparent_material','apply_cutaway'};nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];ns={'re':re};exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),ns)
    receipts=[];started=time.time()
    for i,c in enumerate(task['public_camera_protocol']['cameras']):
        bpy.ops.wm.open_mainfile(filepath=str(source),use_scripts=False,load_ui=False)
        scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=12;scene.cycles.seed=20261120;scene.cycles.use_denoising=True
        scene.render.threads_mode='FIXED';scene.render.threads=4;scene.render.resolution_x=640;scene.render.resolution_y=480;scene.render.resolution_percentage=100
        scene.render.pixel_aspect_x=scene.render.pixel_aspect_y=1;scene.render.use_border=False;scene.render.film_transparent=False;scene.render.image_settings.file_format='JPEG';scene.render.image_settings.color_mode='RGB';scene.render.image_settings.quality=90
        data=bpy.data.cameras.new('FixedComparisonCamera');cam=bpy.data.objects.new('FixedComparisonCamera',data);scene.collection.objects.link(cam);scene.camera=cam;cam.matrix_world=Matrix(c['matrix_world']);data.lens=c['lens_mm'];data.sensor_width=c['sensor_width_mm'];data.sensor_fit=c['sensor_fit'];data.clip_start=.05;data.clip_end=200
        scene.render.filepath=str(out/f'raw_public_{i}.jpg');bpy.ops.render.render(write_still=True)
        audit=ns['apply_cutaway'](scene,row['public_views'][i]);scene.render.filepath=str(out/f'public_{i}.jpg');bpy.ops.render.render(write_still=True)
        receipts.append(dict(view=i,camera=c,cutaway_objects=audit,raw_sha256=sha(out/f'raw_public_{i}.jpg'),cutaway_sha256=sha(out/f'public_{i}.jpg')))
    assert sha(source)==source_sha
    dump(out/'receipt.json',dict(id=a.id,model=a.model,source=str(source),source_sha256=source_sha,source_unchanged=True,same_camera_as_task=True,source_scene_saved=False,seconds=time.time()-started,views=receipts))
if __name__=='__main__':main()
