"""Blender-only, nonpersistent surface probes and two independent interventions."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main(root,out):
    out.mkdir(parents=True,exist_ok=True)
    cases=json.loads((root/'pilot/case_inputs.json').read_text())
    case=next(c for c in cases if any('107734119_175999932.glb' in x['path'] for x in c['local_assets']))
    asset=next(x for x in case['local_assets'] if x['path'].endswith('.glb'))
    spec=importlib.util.spec_from_file_location('pilot_base',root/'blender_pilot_audit.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    base.main(case,Path(asset['local_path']),out/'baseline')
    scene=bpy.context.scene;camera=scene.camera
    original=json.loads((out/'baseline/audit.json').read_text())
    origin,target=original['renders'][1]['camera_origin'],original['renders'][1]['camera_target']
    base.pose(camera,origin,target);bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    meshes=[o for o in scene.objects if o.type=='MESH' and len(o.data.polygons)]
    bounds={o.name:([min((o.matrix_world@Vector(v))[i] for v in o.bound_box) for i in range(3)],
                    [max((o.matrix_world@Vector(v))[i] for v in o.bound_box) for i in range(3)]) for o in meshes}
    cache={}
    def bvh(obj):
        if obj.name not in cache:
            mesh=obj.data;mesh.calc_loop_triangles()
            cache[obj.name]=(BVHTree.FromPolygons([obj.matrix_world@v.co for v in mesh.vertices],
                [tuple(t.vertices) for t in mesh.loop_triangles],all_triangles=True),[t.polygon_index for t in mesh.loop_triangles])
        return cache[obj.name]
    # Normalized image coordinates, origin at the upper left; both light and
    # dark parts of each of the two visually identified door panels.
    points=[('left_dark',.25,.18),('left_light',.29,.38),('left_lower',.29,.53),
            ('right_dark',.64,.18),('right_light',.65,.39),('right_lower',.66,.5)]
    probes=[]
    frame=camera.data.view_frame(scene=scene)
    for label,x,y in points:
        local=frame[3]*(1-x)*(1-y)+frame[0]*x*(1-y)+frame[2]*(1-x)*y+frame[1]*x*y
        ray=(camera.matrix_world.to_3x3()@local).normalized()
        hit=scene.ray_cast(deps,camera.location,ray)
        row=dict(label=label,pixel_normalized_top_left=[x,y],hit=bool(hit[0]))
        if hit[0]:
            _,p,n,face,obj,matrix=hit;obj=bpy.data.objects[obj.name]
            nearby=[]
            for other in meshes:
                lo,hi=bounds[other.name]
                if any(p[i]<lo[i]-.001 or p[i]>hi[i]+.001 for i in range(3)):continue
                tree,indices=bvh(other);close=tree.find_nearest_range(p,.001)
                if close:
                    nearby.append(dict(object=other.name,mesh=other.data.name,triangles=len(close),
                        polygons=len({indices[t[2]] for t in close}),nearest_distance_m=min(t[3] for t in close)))
            row.update(object=obj.name,mesh=obj.data.name,face_index=face,world_hit=list(p),world_normal=list(n),
                determinant=obj.matrix_world.determinant(),has_custom_normals=bool(obj.data.has_custom_normals),
                near_1mm=nearby,near_1mm_meshes=len(nearby),near_1mm_triangles=sum(t['triangles'] for t in nearby),
                near_1mm_polygons=sum(t['polygons'] for t in nearby))
        probes.append(row)
    write(out/'ray_probes.json',dict(camera_origin=origin,camera_target=target,probes=probes,
        tolerance_m=.001,scope='world-space triangles within 1mm; distinct meshes/polygons/triangles reported separately'))
    targets={p['object'] for p in probes if p['hit']}
    # Only surfaces actually hit by selected door pixels are edited. No mesh
    # is removed on the strength of a repeated name alone.
    originals={name:bpy.data.objects[name].data for name in targets}
    hidden={o.name:o.hide_render for o in meshes}
    def reset():
        for name,mesh in originals.items():bpy.data.objects[name].data=mesh
        for obj in meshes:obj.hide_render=hidden[obj.name]
        bpy.context.view_layer.update()
    def render(folder):
        folder.mkdir(exist_ok=True);scene.render.filepath=str(folder/'preview_1.png')
        bpy.ops.render.render(write_still=True)
        return str(folder/'preview_1.png')
    normal_changes=[]
    for name in sorted(targets):
        obj=bpy.data.objects[name];obj.data=obj.data.copy()
        bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
        before=bool(obj.data.has_custom_normals);clear_error=None
        try:bpy.ops.mesh.customdata_custom_splitnormals_clear()
        except Exception as e:
            clear_error=type(e).__name__+': '+str(e)[:180]
            if before:obj.data.normals_split_custom_set([(0.,0.,0.)]*len(obj.data.loops))
        bm=bmesh.new();bm.from_mesh(obj.data);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(obj.data);bm.free();obj.data.update()
        normal_changes.append(dict(object=name,custom_normals_before=before,custom_normals_after=bool(obj.data.has_custom_normals),clear_error=clear_error))
    normal_render=render(out/'normal_repair_only');reset()
    weld_changes=[]
    for name in sorted(targets):
        obj=bpy.data.objects[name];obj.data=obj.data.copy();before=len(obj.data.vertices);faces_before=len(obj.data.polygons)
        # Work in world coordinates so 0.1mm has a consistent physical meaning.
        bm=bmesh.new();bm.from_mesh(obj.data);bm.transform(obj.matrix_world)
        bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0001)
        faces_after_weld=len(bm.faces)
        seen=set();duplicates=[]
        for face in bm.faces:
            key=tuple(sorted(tuple(round(c,6) for c in v.co) for v in face.verts))
            if key in seen:duplicates.append(face)
            else:seen.add(key)
        if duplicates:bmesh.ops.delete(bm,geom=duplicates,context='FACES_ONLY')
        bm.transform(obj.matrix_world.inverted());bm.to_mesh(obj.data);bm.free();obj.data.update()
        weld_changes.append(dict(object=name,vertices_before=before,vertices_after=len(obj.data.vertices),faces_before=faces_before,
            faces_after_weld=faces_after_weld,faces_after=len(obj.data.polygons),implicit_faces_removed_by_weld=faces_before-faces_after_weld,
            exact_duplicate_faces_removed=len(duplicates)))
    # Hide only an entire same-base-name object whose world-space triangles
    # exactly match a hit object after quantization to 1 micrometre.
    def signature(obj):
        mesh=obj.data;mesh.calc_loop_triangles();world=[obj.matrix_world@v.co for v in mesh.vertices]
        triangles=sorted(tuple(sorted(tuple(round(c,6) for c in world[i]) for i in t.vertices)) for t in mesh.loop_triangles)
        return hashlib.sha256(repr(triangles).encode()).hexdigest()
    hidden_duplicates=[]
    for name in sorted(targets):
        obj=bpy.data.objects[name];sig=signature(obj);base_name=re.sub(r'\.\d+$','',name)
        for other in meshes:
            if other.name in targets or re.sub(r'\.\d+$','',other.name)!=base_name:continue
            if len(other.data.polygons)!=len(obj.data.polygons):continue
            if signature(other)==sig:
                other.hide_render=True;hidden_duplicates.append(other.name)
    weld_render=render(out/'weld_dedupe_only');reset()
    write(out/'surface_diagnostic.json',dict(source_asset=asset['path'],source_sha256=asset['sha256'],
        blender_version=bpy.app.version_string,cpu_only=True,source_files_modified=False,source_scripts_executed=False,
        target_objects=sorted(targets),negative_scale_targets=[n for n in targets if bpy.data.objects[n].matrix_world.determinant()<0],
        probes=probes,normal_repair=normal_changes,weld_dedupe=weld_changes,hidden_duplicate_objects=hidden_duplicates,
        weld_distance_world_m=.0001,renders=dict(baseline=str(out/'baseline/preview_1.png'),normal_repair_only=normal_render,weld_dedupe_only=weld_render),
        interventions_scope='Independent copies of hit door meshes; originals reset between arms. No persistent cleaned asset exported.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);main(a.root,a.out)
