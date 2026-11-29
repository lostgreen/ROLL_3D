"""Run inside Blender. Import GLB only; never execute downloaded source code."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector


def component_counts(objects):
    # Report raw topology and a positional-weld diagnostic; neither means
    # semantic part count. Limit work on very large whole-house imports.
    if sum(len(o.data.vertices) for o in objects)>2000000:return None,None,'vertex_limit_2m'
    raw_total=0;weld_total=0
    for obj in objects:
        mesh=obj.data;n=len(mesh.vertices);parents=list(range(n))
        def find(x):
            while parents[x]!=x:parents[x]=parents[parents[x]];x=parents[x]
            return x
        def union(a,b):
            a,b=find(a),find(b)
            if a!=b:parents[b]=a
        for e in mesh.edges:union(*e.vertices)
        used={v for p in mesh.polygons for v in p.vertices};raw_total+=len({find(v) for v in used})
        diagonal=max(obj.dimensions.length,1e-6);epsilon=diagonal*1e-6;seen={}
        for v in mesh.vertices:
            pos=obj.matrix_world@v.co;key=tuple(round(x/epsilon) for x in pos)
            if key in seen:union(v.index,seen[key])
            else:seen[key]=v.index
        weld_total+=len({find(v) for v in used})
    return raw_total,weld_total,'per_mesh_edges_then_positional_weld_1e-6_of_bbox; not_semantic_parts'


def inside(p,poly):
    x,y=p;value=False;j=len(poly)-1
    for i in range(len(poly)):
        a,b=poly[i],poly[j]
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:value=not value
        j=i
    return value


def pose(camera,origin,target):
    camera.location=origin;camera.rotation_euler=(Vector(target)-Vector(origin)).to_track_quat('-Z','Y').to_euler()


def light(location,power,size=3):
    data=bpy.data.lights.new('PilotArea','AREA');data.energy=power;data.shape='DISK';data.size=size
    obj=bpy.data.objects.new('PilotArea',data);bpy.context.collection.objects.link(obj);obj.location=location
    return obj


def main(case,asset,out,flat_material=False):
    started=time.monotonic();out.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.use_scripts_auto_execute=False
    bpy.ops.import_scene.gltf(filepath=str(asset))
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH' and len(o.data.polygons)>0]
    if not meshes:raise ValueError('no_valid_mesh')
    bounds={o.name:[o.matrix_world@Vector(c) for c in o.bound_box] for o in meshes}
    points=[p for v in bounds.values() for p in v]
    assert all(math.isfinite(c) for p in points for c in p),'nonfinite_bbox'
    lo=Vector([min(p[i] for p in points) for i in range(3)]);hi=Vector([max(p[i] for p in points) for i in range(3)])
    center=(lo+hi)/2;span=max((hi-lo).length,0.001)
    raw,weld,component_method=component_counts(meshes)
    materials=[m for m in bpy.data.materials if m.users];images=[]
    for image in bpy.data.images:
        if image.type!='IMAGE':continue
        packed=bool(image.packed_file) or bool(getattr(image,'packed_files',[]))
        path=Path(bpy.path.abspath(image.filepath)) if image.filepath else None
        images.append(dict(name=image.name,packed=packed,has_data=bool(image.has_data),
            external_file_exists=bool(path and path.is_file()),valid=bool(packed or (path and path.is_file()))))
    result=dict(asset=str(asset),case_id=case['candidate_id'],source=case['source'],
        mesh_objects=len(meshes),vertices=sum(len(o.data.vertices) for o in meshes),
        faces=sum(len(o.data.polygons) for o in meshes),triangles=sum(sum(max(0,len(p.vertices)-2) for p in o.data.polygons) for o in meshes),
        raw_connected_components=raw,welded_components_diagnostic=weld,components_method=component_method,
        bbox_min=list(lo),bbox_max=list(hi),bbox_finite=True,material_count=len(materials),
        meshes_with_materials=sum(any(s.material for s in o.material_slots) for o in meshes),
        meshes_with_uv=sum(bool(o.data.uv_layers) for o in meshes),images=images,
        missing_images=sum(not x['valid'] for x in images),source_scripts_executed=False,blender_version=bpy.app.version_string)
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=8
    scene.render.resolution_x=384;scene.render.resolution_y=384;scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.film_transparent=True
    scene.world=bpy.data.worlds.new('PilotWorld');scene.world.use_nodes=True
    scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=(.65,.65,.65,1)
    scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.5
    data=bpy.data.cameras.new('PilotCamera');camera=bpy.data.objects.new('PilotCamera',data);scene.collection.objects.link(camera);scene.camera=camera
    camera.data.clip_start=max(.001,span/10000);camera.data.clip_end=max(1000,span*10)
    poses=[]
    if case['source']=='HSSD':
        region=case['semantic_region'];poly=[(x[0],-x[2]) for x in region['poly_loop']]
        floor=region.get('floor_height',0);near=[]
        for o in meshes:
            c=sum(bounds[o.name],Vector())/8
            if inside((c.x,c.y),poly) and floor-.05<=c.z<=floor+region.get('extrusion_height',3)+.05:near.append(o)
        result.update(region_label=region.get('label'),object_origin_count_proxy=case['object_origin_count_proxy'],
            mesh_bbox_centers_in_region=len(near),region_count_unit='mesh objects; not semantic furniture instances',
            axis_mapping='glTF Y-up -> Blender Z-up: x,-z,y')
        deps=bpy.context.evaluated_depsgraph_get();target=Vector((sum(p[0] for p in poly)/len(poly),sum(p[1] for p in poly)/len(poly),floor+1.0))
        minx,maxx=min(x[0] for x in poly),max(x[0] for x in poly);miny,maxy=min(x[1] for x in poly),max(x[1] for x in poly)
        choices=[]
        for ix in range(1,5):
            for iy in range(1,5):
                p=Vector((minx+(maxx-minx)*ix/5,miny+(maxy-miny)*iy/5,floor+1.5))
                if not inside((p.x,p.y),poly):continue
                clear=True
                for j in range(8):
                    hit=scene.ray_cast(deps,p,Vector((math.cos(j*math.pi/4),math.sin(j*math.pi/4),0)),distance=.2)
                    if hit[0]:clear=False;break
                if not clear:continue
                visible=0
                for o in near[:30]:
                    c=sum(bounds[o.name],Vector())/8;direction=c-p
                    if direction.length<.3:continue
                    hit=scene.ray_cast(deps,p,direction.normalized(),distance=direction.length+.05)
                    if hit[0] and hit[4].name==o.name:visible+=1
                choices.append((visible,p))
        for score,p in sorted(choices,key=lambda x:-x[0]):
            if poses and (p-Vector(poses[0][0])).length<.75:continue
            poses.append((list(p),list(target)))
            if len(poses)==2:break
        result.update(camera_search_candidates=len(choices),eye_level_camera_count=len(poses),
            camera_validation_scope='point clearance and ray visibility diagnostic; not final task/camera approval')
        if not poses:
            poses=[(list(center+Vector((span*.8,-span*.8,span*.7))),list(center))]
            result['camera_fallback']='whole_house_orbit_diagnostic_only'
        camera.data.type='PERSP';camera.data.lens=24;camera.data.clip_start=.02
        for origin,target in poses:
            obj=light(Vector(origin)+Vector((0,0,.4)),180,1.5);pose(obj,obj.location,target)
    else:
        camera.data.type='ORTHO'
        poses=[(list(center+Vector((span*.85,-span*1.1,span*.75))),list(center))]
        pose(camera,*poses[0]);rotation=camera.rotation_euler.to_matrix().transposed()
        projected=[rotation@(p-center) for p in points]
        camera.data.ortho_scale=max(max(p[i] for p in projected)-min(p[i] for p in projected) for i in (0,1))*1.12
        result['framing_method']='orthographic projected bbox fit; max dimension approx 89pct; no silhouette clipping'
        for offset,power in [((1,-1,2),150),((-1,-.5,1),80),((0,1,1),110)]:
            obj=light(center+Vector(offset)*span,power*span**2,span);pose(obj,obj.location,center)
    if flat_material:
        material=bpy.data.materials.new('DiagnosticNeutralMaterial');material.use_nodes=True
        shader=material.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value=(.45,.45,.45,1)
        shader.inputs['Roughness'].default_value=.8
        for obj in meshes:
            obj.data.materials.clear();obj.data.materials.append(material)
            for polygon in obj.data.polygons:polygon.material_index=0
    result['diagnostic_material_override']=flat_material
    result['renders']=[]
    import numpy as np
    for i,(origin,target) in enumerate(poses):
        pose(camera,origin,target);scene.render.filepath=str(out/f'preview_{i}.png');bpy.ops.render.render(write_still=True)
        # Read the saved PNG: Render Result pixels can be unavailable after write.
        image=bpy.data.images.load(scene.render.filepath,check_existing=False)
        pixels=np.asarray(image.pixels[:],dtype=float).reshape(-1,4);alpha=pixels[:,3]>.1;foreground=pixels[alpha,:3]
        rgb=foreground if len(foreground) else pixels[:,:3]
        occupancy=float(alpha.mean());std=float(rgb.std(axis=0).mean());mean=float(rgb.mean());finite=bool(np.isfinite(pixels).all())
        result['renders'].append(dict(path=scene.render.filepath,camera_origin=origin,camera_target=target,foreground_occupancy=occupancy,rgb_std=std,rgb_mean=mean,
            finite=finite,not_black=mean>.015,not_uniform=std>.005,
            occupancy_10to85pct=(.1<=occupancy<=.85) if case['source']!='HSSD' else None,
            occupancy_note='indoor wall-filled view; object silhouette rule not applied' if case['source']=='HSSD' else 'object alpha silhouette'))
        bpy.data.images.remove(image)
    result['pilot_render_pass']=all(x['finite'] and x['not_black'] and x['not_uniform'] and x['occupancy_10to85pct'] is not False for x in result['renders'])
    result['texture_presence_method']='packed payload or existing external file; has_data can be false until lazy decode'
    result['audit_version']='pilot_v2_bbox_framing_and_packed_texture_presence'
    result['duration_s']=round(time.monotonic()-started,2)
    (out/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',type=Path,required=True);p.add_argument('--asset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--flat-material-diagnostic',action='store_true')
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);main(json.loads(a.case.read_text()),a.asset,a.out,a.flat_material_diagnostic)
