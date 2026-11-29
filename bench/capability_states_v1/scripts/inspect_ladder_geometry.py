"""Read-only GEO diagnostic: actual rung/rail bounds, projections and camera.

No construction code and no 3D oracle is invented. Private names are provenance
only; candidates are selected by numeric shape. Includes off-screen geometry to
explain why correctly counted components can still fail photo reconstruction.
"""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
from mathutils import Vector
from inspect_state_components import components,bounds,projection,sha

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--camera',default='PublicCamera0');args=a.parse_args(sys.argv[sys.argv.index('--')+1:]);p=Path(args.out)
    if p.exists():raise RuntimeError('refuse overwrite')
    source=Path(bpy.data.filepath);before=sha(source);scene=bpy.context.scene;cam=bpy.data.objects[args.camera];rows=[]
    for ob in scene.objects:
        if ob.type!='MESH' or ob.hide_render:continue
        for indices in components(ob.data):
            pts=[ob.matrix_world@ob.data.vertices[i].co for i in indices];lo,hi=bounds(pts);sz=[hi[i]-lo[i] for i in range(3)]
            role='rail_candidate' if sz[2]>1.2 and .015<sz[0]<.09 and .015<sz[1]<.09 else 'rung_candidate' if .015<sz[2]<.09 and .2<max(sz[:2])<.65 and min(sz[:2])<.09 else None
            if role is None:continue
            b=projection(pts,scene,cam);rows.append({'role':role,'object':ob.name,'component_vertex_indices':indices,'center':[(lo[i]+hi[i])/2 for i in range(3)],'size':sz,'world_bounds':[lo,hi],'projected_bbox':b,'projection_in_frame':bool(b and b[2]>0 and b[0]<1 and b[3]>0 and b[1]<1)})
    rails=[r for r in rows if r['role']=='rail_candidate'];rungs=[r for r in rows if r['role']=='rung_candidate'];groups=[]
    for i,ra in enumerate(rails):
        for rb in rails[i+1:]:
            ca,cb=ra['center'],rb['center'];delta=[abs(ca[k]-cb[k]) for k in range(3)]
            axis=0 if .2<delta[0]<.65 and delta[1]<.06 else 1 if .2<delta[1]<.65 and delta[0]<.06 else None
            if axis is None or delta[2]>.15:continue
            perpendicular=1-axis
            matches=[r for r in rungs if abs(r['center'][perpendicular]-(ca[perpendicular]+cb[perpendicular])/2)<.08 and min(ca[axis],cb[axis])-.08<r['center'][axis]<max(ca[axis],cb[axis])+.08 and min(ra['world_bounds'][0][2],rb['world_bounds'][0][2])<r['center'][2]<max(ra['world_bounds'][1][2],rb['world_bounds'][1][2])]
            if len(matches)>=2:groups.append({'rail_objects':[ra['object'],rb['object']],'rung_objects':[r['object'] for r in sorted(matches,key=lambda x:x['center'][2])],'width_axis':'X' if axis==0 else 'Y','constant_plane_axis':'Y' if axis==0 else 'X','plane_value':(ca[perpendicular]+cb[perpendicular])/2,'rails_in_frame':[ra['projection_in_frame'],rb['projection_in_frame']],'rung_count':len(matches)})
    result={'source':str(source),'source_sha256':before,'camera':{'name':cam.name,'matrix_world':[list(r) for r in cam.matrix_world],'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'resolution':[scene.render.resolution_x,scene.render.resolution_y]},'geometric_components':rows,'ladder_groups':groups,'selection':'numeric shape and pair spacing, not semantic names','source_unchanged':sha(source)==before,'oracle_generated':False,'task':'Compare actual planes/projections with frozen photo rails; construct no-op/correct/worse only after feasible 3D edit reviewed.'}
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2));print(json.dumps({'out':str(p),'components':len(rows),'ladder_groups':len(groups),'source_unchanged':result['source_unchanged'],'oracle_generated':False}))

if __name__=='__main__':main()
