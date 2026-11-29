"""Small Blender probe: account for faces removed implicitly by vertex welding."""
from collections import Counter
import json
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector

root=Path(sys.argv[sys.argv.index('--')+1])
case=next(c for c in json.loads((root/'pilot/case_inputs.json').read_text()) if any('107734119_175999932.glb' in a['path'] for a in c['local_assets']))
asset=next(a for a in case['local_assets'] if a['path'].endswith('.glb'))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=asset['local_path'])
rows=[]
for name in ['ID110','ID110.004']:
    obj=bpy.data.objects[name];mesh=obj.data
    coordinates=[obj.matrix_world@v.co for v in mesh.vertices]
    keys=[tuple(sorted(tuple(round(c,6) for c in coordinates[i]) for i in p.vertices)) for p in mesh.polygons]
    counts=Counter(keys)
    groups={}
    for polygon,key in zip(mesh.polygons,keys):groups.setdefault(key,[]).append(polygon)
    opposite=0
    for group in groups.values():
        if len(group)==2 and group[0].normal.dot(group[1].normal)<-.999:opposite+=1
    bm=bmesh.new();bm.from_mesh(mesh);bm.transform(obj.matrix_world)
    before=dict(vertices=len(bm.verts),edges=len(bm.edges),faces=len(bm.faces))
    bmesh.ops.remove_doubles(bm,verts=list(bm.verts),dist=.0001)
    after=dict(vertices=len(bm.verts),edges=len(bm.edges),faces=len(bm.faces))
    bm.free()
    rows.append(dict(object=name,before=before,after_remove_doubles=after,
        unique_world_polygon_shapes_1um=len(counts),duplicate_polygon_excess=sum(n-1 for n in counts.values()),
        opposite_winding_duplicate_pairs=opposite,world_shape_multiplicity=dict(Counter(counts.values())),
        implicit_faces_removed=before['faces']-after['faces']))
out=root/'pilot/reviewer_followup/hssd_weld_topology.json'
out.write_text(json.dumps(dict(world_tolerance_m=.0001,polygon_coordinate_rounding_m=.000001,
    note='BMesh remove_doubles can collapse duplicate faces implicitly; explicit post-weld delete count alone is insufficient.',objects=rows),indent=2)+'\n')
print(json.dumps(rows))
