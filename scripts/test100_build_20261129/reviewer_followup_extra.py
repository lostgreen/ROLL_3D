"""Blender-only follow-up: isolate mesh round-trip and view both object sides."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector


def main(root,out):
    out.mkdir(exist_ok=True)
    spec=importlib.util.spec_from_file_location('pilot_base',root/'blender_pilot_audit.py')
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    cases=json.loads((root/'pilot/case_inputs.json').read_text())
    hssd=next(c for c in cases if any('107734119_175999932.glb' in x['path'] for x in c['local_assets']))
    asset=next(x for x in hssd['local_assets'] if x['path'].endswith('.glb'))
    base.main(hssd,Path(asset['local_path']),out/'baseline_repeat')
    scene=bpy.context.scene;camera=scene.camera
    receipt=json.loads((out/'baseline_repeat/audit.json').read_text());r=receipt['renders'][1]
    base.pose(camera,r['camera_origin'],r['camera_target'])
    originals={name:bpy.data.objects[name].data for name in ['ID110','ID110.004']}
    details=[]
    for name,mesh in originals.items():
        obj=bpy.data.objects[name];mesh.calc_loop_triangles()
        points=[obj.matrix_world@v.co for v in mesh.vertices]
        details.append(dict(object=name,vertices=len(mesh.vertices),faces=len(mesh.polygons),
            unique_positions_1um=len({tuple(round(c,6) for c in p) for p in points}),
            dimensions=list(obj.dimensions),matrix_world=[list(row) for row in obj.matrix_world],
            smooth_faces=sum(p.use_smooth for p in mesh.polygons),
            degenerate_faces=sum(p.area<1e-12 for p in mesh.polygons)))
    arms={}
    for mode in ['clear_custom_normals_only','bmesh_roundtrip_only','apply_scale_only']:
        changes=[]
        for name,original in originals.items():
            obj=bpy.data.objects[name];obj.data=original.copy()
            bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
            matrix=obj.matrix_world.copy()
            if mode=='clear_custom_normals_only':bpy.ops.mesh.customdata_custom_splitnormals_clear()
            elif mode=='bmesh_roundtrip_only':
                bm=bmesh.new();bm.from_mesh(obj.data);bm.to_mesh(obj.data);bm.free();obj.data.update()
            elif mode=='apply_scale_only':bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
            changes.append(dict(object=name,vertices=len(obj.data.vertices),custom_normals=bool(obj.data.has_custom_normals),determinant=obj.matrix_world.determinant()))
            # Save matrices because the scale arm changes object transforms.
            obj['diagnostic_original_matrix']=[v for row in matrix for v in row]
        folder=out/mode;folder.mkdir(exist_ok=True);scene.render.filepath=str(folder/'preview_1.png');bpy.ops.render.render(write_still=True)
        arms[mode]=dict(path=scene.render.filepath,changes=changes)
        from mathutils import Matrix
        for name,original in originals.items():
            obj=bpy.data.objects[name];flat=obj['diagnostic_original_matrix'];obj.matrix_world=Matrix([flat[i:i+4] for i in range(0,16,4)])
            del obj['diagnostic_original_matrix'];obj.data=original
        bpy.context.view_layer.update()
    turns=[]
    for instance in ['LiteDoor_040','Cabinet_033']:
        case=next(c for c in cases if any(x['path'].endswith('/'+instance+'.glb') for x in c['local_assets']))
        asset=next(x for x in case['local_assets'] if x['path'].endswith('/'+instance+'.glb'))
        dest=out/instance;dest.mkdir(exist_ok=True);base.main(case,Path(asset['local_path']),dest/'initial')
        scene=bpy.context.scene;camera=scene.camera;points=[o.matrix_world@Vector(c) for o in scene.objects if o.type=='MESH' for c in o.bound_box]
        lo=Vector([min(p[i] for p in points) for i in range(3)]);hi=Vector([max(p[i] for p in points) for i in range(3)])
        center=(lo+hi)/2;span=(hi-lo).length;views=[]
        for degree in [0,90,180,270]:
            angle=math.radians(degree);origin=center+Vector((math.cos(angle)*span*2,math.sin(angle)*span*2,span*.12))
            base.pose(camera,origin,center);rotation=camera.rotation_euler.to_matrix().transposed();projected=[rotation@(p-center) for p in points]
            camera.data.ortho_scale=max(max(p[i] for p in projected)-min(p[i] for p in projected) for i in (0,1))*1.12
            scene.render.filepath=str(dest/f'azimuth_{degree:03}.png');bpy.ops.render.render(write_still=True)
            views.append(dict(degree=degree,path=scene.render.filepath))
        turns.append(dict(instance=instance,views=views,scope='Four orthographic azimuths; not registered to official camera intrinsics/extrinsics'))
    (out/'extra_diagnostic.json').write_text(json.dumps(dict(door_geometry=details,arms=arms,turntables=turns,source_files_modified=False),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);main(a.root,a.out)
