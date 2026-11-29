"""Blender feature extraction independent of object names and baked transforms."""
import hashlib,json

def geometry_feature(ob):
    import bpy
    evaluated=ob.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=evaluated.to_mesh()
    try:
        world=[evaluated.matrix_world@v.co for v in mesh.vertices]
        if not world:return None
        lo=[min(p[k] for p in world) for k in range(3)];hi=[max(p[k] for p in world) for k in range(3)]
        quant=[tuple(round(float(v),4) for v in p) for p in world]
        # Canonical coordinates of polygon vertices, independent of order/name.
        faces=sorted(tuple(sorted(quant[i] for i in poly.vertices)) for poly in mesh.polygons)
        canonical={'vertices':sorted(quant),'faces':faces,'hidden':bool(ob.hide_render)}
        digest=hashlib.sha256(json.dumps(canonical,separators=(',',':')).encode()).hexdigest()
        return dict(center=[(lo[k]+hi[k])/2 for k in range(3)],size=[hi[k]-lo[k] for k in range(3)],world_bounds=[lo,hi],world_geometry_hash=digest,vertices=len(world),faces=len(mesh.polygons))
    finally:evaluated.to_mesh_clear()

def scene_geometry(scene):
    rows=[];objects=[]
    for ob in scene.objects:
        if ob.type!='MESH':continue
        f=geometry_feature(ob)
        if f is not None:rows.append(f);objects.append(ob)
    return rows,objects
