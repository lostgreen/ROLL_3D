"""Read-only Blender mesh-component/projection inspection for OBS/GEO controls.

Run with --python-exit-code 1. Writes only JSON, never saves or mutates a blend.
Selection is geometric; names are private provenance, not scoring labels.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def components(mesh):
    parent=list(range(len(mesh.vertices)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for edge in mesh.edges:
        a,b=[root(i) for i in edge.vertices]
        if a!=b:parent[b]=a
    groups={}
    for i in range(len(parent)):groups.setdefault(root(i),[]).append(i)
    return list(groups.values())

def bounds(points):
    lo=[min(p[i] for p in points) for i in range(3)];hi=[max(p[i] for p in points) for i in range(3)]
    return lo,hi
def projection(points,scene,cam):
    p=[world_to_camera_view(scene,cam,v) for v in points]
    if min(q.z for q in p)<=0:return None
    return [min(q.x for q in p),1-max(q.y for q in p),max(q.x for q in p),1-min(q.y for q in p)]

def inspect(scene,cam):
    rows=[]
    for ob in scene.objects:
        if ob.type!='MESH' or ob.hide_render:continue
        for indices in components(ob.data):
            pts=[ob.matrix_world@ob.data.vertices[i].co for i in indices];lo,hi=bounds(pts);dims=[hi[i]-lo[i] for i in range(3)];bbox=projection(pts,scene,cam)
            if bbox is None or bbox[2]<0 or bbox[0]>1 or bbox[3]<0 or bbox[1]>1:continue
            rows.append({'object':ob.name,'indices':indices,'vertex_count':len(indices),'world_min':lo,'world_max':hi,'center':[(lo[i]+hi[i])/2 for i in range(3)],'size':dims,'projected_bbox':bbox,'vertical_elongated':dims[2]>1 and min(dims[:2])>.05 and dims[2]/max(dims[:2])>4})
    return rows

def choose_column(rows,target_x=.4785):
    stems=[]
    for r in rows:
        b=r['projected_bbox'];w,h=b[2]-b[0],b[3]-b[1]
        # Require the complete candidate to be visibly inside the frame. Tall
        # background facade ribs crossing the top edge are not target columns.
        if r['vertical_elongated'] and .008<w<.12 and h>.2 and b[0]>.05 and b[2]<.95 and .05<b[1]<.6 and b[3]<.95:
            stems.append((abs((b[0]+b[2])/2-target_x),r))
    stems.sort(key=lambda x:x[0])
    if not stems:return None
    stem=stems[0][1];radius=max(stem['size'][:2])*1.2
    group=[r for r in rows if r['object']==stem['object'] and math.dist(r['center'][:2],stem['center'][:2])<radius and max(r['size'][:2])<max(stem['size'][:2])*3 and r['world_min'][2]>=stem['world_min'][2]-1.5 and r['world_max'][2]<=stem['world_max'][2]+1.5]
    return {'stem':stem,'group':group,'selection':'connected components; world-Z elongation; image centrality; neighboring coaxial components'}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--camera',default='PublicCamera0');args=a.parse_args(sys.argv[sys.argv.index('--')+1:]);p=Path(args.out)
    if p.exists():raise RuntimeError('refuse overwrite')
    source=Path(bpy.data.filepath);before=sha(source);scene=bpy.context.scene;cam=bpy.data.objects[args.camera];rows=inspect(scene,cam)
    result={'source':str(source),'source_sha256':before,'camera':{'name':cam.name,'matrix_world':[list(r) for r in cam.matrix_world],'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'resolution':[scene.render.resolution_x,scene.render.resolution_y]},'components':rows,'column_candidate':choose_column(rows),'source_unchanged':sha(source)==before}
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2));print(json.dumps({'out':str(p),'visible_components':len(rows),'column_group_components':len(result['column_candidate']['group']) if result['column_candidate'] else 0,'source_unchanged':result['source_unchanged']}))
