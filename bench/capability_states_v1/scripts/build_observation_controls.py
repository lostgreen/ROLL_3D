"""OBS-01 actual render controls: horizontal placement of a photo column.

Frozen 2D photo annotation, no 3D GT claim. Changes only original vertices in
geometrically selected connected components; no split or name-based score.
The primary metric is explicitly horizontal projected-center error, because
matching height alone can violate roof/ground constraints. No GPU/API use.
"""
import argparse,hashlib,json,math,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
from mathutils import Vector
from inspect_state_components import inspect,choose_column,projection,sha

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def jsha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def geom_hash(ob,exclude=None):
    data={'type':ob.type,'matrix_world':[list(r) for r in ob.matrix_world],'hide_render':ob.hide_render}
    if ob.type=='MESH':
        data['vertices']=[(v.index,list(v.co)) for v in ob.data.vertices if exclude is None or v.index not in exclude]
        data['faces']=[list(p.vertices) for p in ob.data.polygons]
    return jsha(data)
def read_mask(path):
    im=bpy.data.images.load(str(path),check_existing=False);w,h=im.size;buf=list(im.pixels);xs=[];ys=[]
    for y in range(h):
        for x in range(w):
            if buf[4*(y*w+x)]>.5:xs.append(x);ys.append(y)
    bpy.data.images.remove(im)
    if not xs:raise RuntimeError('selected column is not visible in object-ID render')
    bbox=[min(xs)/w,1-(max(ys)+1)/h,(max(xs)+1)/w,1-min(ys)/h]
    return {'bbox_xyxy':bbox,'center':[(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2],'pixels':len(xs),'mask_sha256':sha(path)}

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--reference',required=True);a.add_argument('--oracle',required=True);a.add_argument('--camera',default='PublicCamera0');args=a.parse_args(sys.argv[sys.argv.index('--')+1:])
    root=Path(args.out)
    if root.exists():raise RuntimeError('refuse overwrite')
    for p in [root/'public',root/'private_oracle',root/'controls']:p.mkdir(parents=True)
    source=Path(bpy.data.filepath);source_hash=sha(source);o=json.loads(Path(args.oracle).read_text());reference=Path(args.reference)
    if o['source_sha256']!=sha(reference):raise RuntimeError('reference differs from approved 2D annotation')
    target_bbox=o['annotation']['bbox_xyxy'];target_x=(target_bbox[0]+target_bbox[2])/2
    scene=bpy.context.scene;cam=bpy.data.objects[args.camera];scene.camera=cam
    camera_hash=jsha({'matrix':[list(r) for r in cam.matrix_world],'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'resolution':[scene.render.resolution_x,scene.render.resolution_y]})
    rows=inspect(scene,cam);selected=choose_column(rows,target_x)
    dump(root/'private_oracle/selection.json',{'selected':selected,'source_sha256':source_hash,'camera_hash':camera_hash})
    if not selected:raise RuntimeError('no geometrically visible column candidate')
    target=bpy.data.objects[selected['stem']['object']];indices=set(i for row in selected['group'] for i in row['indices'])
    target.data=target.data.copy() # isolate shared datablock; vertices/topology identical
    original={i:target.data.vertices[i].co.copy() for i in indices};world={i:target.matrix_world@v for i,v in original.items()};inv=target.matrix_world.inverted()
    direction=cam.matrix_world.to_quaternion()@Vector((1,0,0));direction.z=0;direction.normalize()
    def projected_x(offset):
        b=projection([p+direction*offset for p in world.values()],scene,cam)
        if b is None:raise RuntimeError('column behind camera during displacement search')
        return (b[0]+b[2])/2
    initial_x=projected_x(0);span=max(selected['stem']['size'][:2])*8
    lo,hi=-span,span
    if not min(projected_x(lo),projected_x(hi))<target_x<max(projected_x(lo),projected_x(hi)):raise RuntimeError('target photo x not reachable with bounded grounded horizontal edit')
    increasing=projected_x(hi)>projected_x(lo)
    for _ in range(50):
        mid=(lo+hi)/2
        if (projected_x(mid)<target_x)==increasing:lo=mid
        else:hi=mid
    correction=(lo+hi)/2
    if abs(initial_x-target_x)*768<3:raise RuntimeError('baseline error less than three pixels; insufficient real contrast')
    before={ob.name:geom_hash(ob,indices if ob==target else None) for ob in scene.objects}
    # Isolate selected faces by an identical material copy; only private render
    # tags change. Public snapshot is byte-for-byte copied from original source.
    for material in bpy.data.materials:material.pass_index=0
    original_materials=list(target.data.materials);mapping={}
    for polygon in target.data.polygons:
        overlap=indices.intersection(polygon.vertices)
        if overlap and len(overlap)!=len(polygon.vertices):raise RuntimeError('component selection cut a face')
        if not overlap:continue
        old=polygon.material_index
        if old not in mapping:
            mat=original_materials[old].copy() if old<len(original_materials) and original_materials[old] else bpy.data.materials.new('PrivateEvalMaterial')
            mat.pass_index=1;target.data.materials.append(mat);mapping[old]=len(target.data.materials)-1
        polygon.material_index=mapping[old]
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=24;aspect=scene.render.resolution_y/scene.render.resolution_x
    scene.render.resolution_x=768;scene.render.resolution_y=round(768*aspect);scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    scene.use_nodes=True;tree=scene.node_tree;tree.nodes.clear();layer=tree.nodes.new('CompositorNodeRLayers');output=tree.nodes.new('CompositorNodeComposite');tree.links.new(layer.outputs['Image'],output.inputs['Image'])
    bpy.context.view_layer.use_pass_material_index=True;mask=tree.nodes.new('CompositorNodeIDMask');mask.index=1;mask.use_antialiasing=True;tree.links.new(layer.outputs['IndexMA'],mask.inputs['ID value'])
    fout=tree.nodes.new('CompositorNodeOutputFile');fout.base_path=str(root/'controls');fout.format.file_format='PNG';fout.format.color_mode='BW';tree.links.new(mask.outputs['Alpha'],fout.inputs[0])
    results=[]
    for label,offset in [('no-op',0),('oracle-correct',correction),('worse-edit',-correction)]:
        for i,p in world.items():target.data.vertices[i].co=inv@(p+direction*offset)
        target.data.update();bpy.context.view_layer.update()
        changed=[ob.name for ob in scene.objects if geom_hash(ob,indices if ob==target else None)!=before[ob.name]]
        if changed:raise RuntimeError('non-target geometry changed')
        image=root/'controls'/(label+'.png');scene.render.filepath=str(image);fout.file_slots[0].path=label+'_mask_';bpy.ops.render.render(write_still=True)
        masks=list((root/'controls').glob(label+'_mask_*.png'));assert len(masks)==1;mask_info=read_mask(masks[0]);error=abs(mask_info['center'][0]-target_x)
        receipt={'condition':label,'offset':offset,'camera_hash':camera_hash,'non_target_geometry_changes':0,'selected_vertices':len(indices),'grounded_horizontal_only':True,'actual_mask':mask_info,'primary_metric':'horizontal_projected_center_error','error':error,'score':1-error,'scale_diagnostics':{'width_ratio':(mask_info['bbox_xyxy'][2]-mask_info['bbox_xyxy'][0])/(target_bbox[2]-target_bbox[0]),'height_ratio':(mask_info['bbox_xyxy'][3]-mask_info['bbox_xyxy'][1])/(target_bbox[3]-target_bbox[1])}}
        rp=root/'controls'/(label+'_receipt.json');dump(rp,receipt)
        results.append({'condition':label,'score':1-error,'render_hash':sha(image),'execution_receipt_hash':sha(rp),'state_hash':jsha({i:list(target.data.vertices[i].co) for i in sorted(indices)}),'actual_mask':mask_info})
    r={x['condition']:x for x in results};passed=r['oracle-correct']['score']>r['no-op']['score']>r['worse-edit']['score']
    shutil.copy2(source,root/'public/public_state.blend');shutil.copy2(reference,root/'public/reference.jpg');dump(root/'public/history.json',[])
    dump(root/'private_oracle/oracle.json',{'annotation':o,'initial_projected_x':initial_x,'correct_offset':correction,'world_direction':list(direction),'baseline_is_3d_gt':False,'task_scope':'horizontal projection only, fixed height and grounded base','source_sha256':source_hash})
    dump(root/'metric_sanity.json',{'kind':'rendered_state_controls','case_id':'OBS-01','camera_hash':camera_hash,'primary_metric':'horizontal_projected_center_error','controls':results,'automatic_ordering':passed,'visual_review_status':'pending','ready_for_hint':False})
    dump(root/'public_manifest.json',{'status':'candidate_pending_visual_review','protocol_track':'C','state_hash':sha(root/'public/public_state.blend'),'history_hash':sha(root/'public/history.json'),'source_history_id':None,'source_unchanged':sha(source)==source_hash,'reference_hash':sha(reference),'camera_hash':camera_hash})
    assert sha(source)==source_hash
    print(json.dumps({'out':str(root),'automatic_ordering':passed,'source_unchanged':True,'non_target_geometry_changes':0,'ready_for_hint':False}))

if __name__=='__main__':main()
