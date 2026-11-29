"""Blender-only FB-01 Track C preparation, no model calls or source mutation.

blender -b DORM_ORDINARY_STEP3.blend --python build_feedback_control.py -- \
 --out /new/FB-01 --reference /dorm_photo.jpg --camera PublicCamera0 --candidate-index 0

The baseline is an existing reconstruction, NOT 3D truth for the photo. Errors
are known perturbations relative to that baseline. Scene selection is numerical
(elongation, projected visibility, centrality), never semantic object names.
V3 moves the post toward the aisle (-0.25/-0.5m), preserving Z/height.
Actual world geometry, not object matrix, is the primary measurement.
Output is a REVIEW CANDIDATE until actual crops and preservation are inspected.
"""
import argparse,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
from world_geometry_features import geometry_feature,scene_geometry
from eval_feedback_geometry import score as geometry_score
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jsha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def matrix(m):return [list(r) for r in m]
def signature(ob):
    # Geometry + materials + world matrix: detect unintended changes to others.
    geometry={'type':ob.type,'matrix':matrix(ob.matrix_world),'hide':ob.hide_render}
    if ob.type=='MESH':
        geometry['vertices']=[list(v.co) for v in ob.data.vertices]
        geometry['faces']=[list(p.vertices) for p in ob.data.polygons]
        geometry['material_slots']=[m.name if m else None for m in ob.data.materials]
    return jsha(geometry)
def projected(ob,scene,cam):
    ps=[world_to_camera_view(scene,cam,ob.matrix_world@Vector(c)) for c in ob.bound_box]
    if min(p.z for p in ps)<=0:return None
    x0,x1=min(p.x for p in ps),max(p.x for p in ps);y0,y1=min(p.y for p in ps),max(p.y for p in ps)
    if x1<=0 or x0>=1 or y1<=0 or y0>=1:return None
    return [max(0,x0),max(0,1-y1),min(1,x1),min(1,1-y0)]
def candidate_objects(scene,cam,roi):
    found=[]
    for ob in scene.objects:
        if ob.type!='MESH' or ob.hide_render:continue
        d=sorted(ob.dimensions)
        if d[0]<.02 or d[1]<.02 or d[2]/d[1]<4 or d[2]<1:continue
        b=projected(ob,scene,cam)
        if not b:continue
        w,h=b[2]-b[0],b[3]-b[1]
        if h<.15 or w<.006 or w>.18 or not .08<(b[0]+b[2])/2<.92:continue
        center=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
        if roi and not (roi[0]<=center<=roi[2] and roi[1]<=cy<=roi[3]):continue
        wanted=(roi[0]+roi[2])/2 if roi else .5
        found.append((abs(center-wanted)-h*.1,ob,b))
    return sorted(found,key=lambda x:x[0])
def render(scene,path):
    scene.render.filepath=str(path);bpy.ops.render.render(write_still=True)
    return sha(path)
def cam_state(cam):return dict(matrix_world=matrix(cam.matrix_world),type=cam.data.type,lens=cam.data.lens,sensor_width=cam.data.sensor_width,ortho_scale=cam.data.ortho_scale)

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--reference',required=True);a.add_argument('--candidate-index',type=int,default=0);a.add_argument('--camera',default='PublicCamera0');a.add_argument('--target-roi',type=float,nargs=4,default=[.59,.28,.66,.90]);a.add_argument('--shift-meters',type=float,default=-.25);args=a.parse_args(sys.argv[sys.argv.index('--')+1:])
    if not .05<=abs(args.shift_meters)<=.75:raise RuntimeError('shift magnitude must be between 0.05 and 0.75m')
    root=Path(args.out)
    if root.exists():raise RuntimeError('Refusing to overwrite FB control output')
    public=root/'public';private=root/'private_oracle';controls=root/'controls'
    for p in [public,private,controls]:p.mkdir(parents=True)
    source=Path(bpy.data.filepath);source_hash=sha(source);scene=bpy.context.scene;cam=bpy.data.objects.get(args.camera)
    if cam is None or cam.type!='CAMERA':raise RuntimeError('explicit evaluation camera is missing: '+args.camera)
    scene.camera=cam;camera=cam_state(cam);camera_hash=jsha(camera)
    found=candidate_objects(scene,cam,args.target_roi)
    dump(private/'candidate_selection.json',{'source':str(source),'source_sha256':source_hash,'camera':args.camera,'target_roi':args.target_roi,'selection_basis':'geometry elongation and image ROI; semantic names unused','candidates':[{'index':i,'local_object_name':o.name,'bbox':b,'dimensions':list(o.dimensions),'center':list(o.matrix_world.translation),'score':s} for i,(s,o,b) in enumerate(found)]})
    if len(found)<=args.candidate_index:raise RuntimeError('no suitable visible elongated component; inspect candidate_selection.json')
    _,target,b=found[args.candidate_index];original=target.matrix_world.copy();base_sigs={o.name:signature(o) for o in scene.objects if o!=target}
    # Shift along camera horizontal world vector; step proportional to diameter.
    world_x=cam.matrix_world.to_quaternion()@Vector((1,0,0));world_x.z=0;world_x.normalize();shift=args.shift_meters
    base_geometry,base_objects=scene_geometry(scene);target_index=base_objects.index(target)
    oracle_geometry={'target_index':target_index,'objects':base_geometry,'initial_position_error_m':abs(shift),'max_target_size_log_error':.2}
    dump(private/'geometry_oracle.json',oracle_geometry)
    original_name=target.name;original_mesh=target.data
    # Exercise a genuinely non-identity pose, not a vacuous identity bake.
    target.matrix_world=original.copy();target.matrix_world.translation+=world_x*shift;bpy.context.view_layer.update();test_matrix=target.matrix_world.copy()
    baseline_feature=geometry_feature(target)
    target.name='RepresentationTestRenamed'
    rename_equal=geometry_feature(target)==baseline_feature
    target.data=original_mesh.copy();target.data.transform(test_matrix);target.matrix_world.identity();bpy.context.view_layer.update()
    baked_feature=geometry_feature(target)
    baking_equal=baked_feature['world_geometry_hash']==baseline_feature['world_geometry_hash']
    temp_mesh=target.data;target.data=original_mesh;target.matrix_world=original;target.name=original_name;bpy.data.meshes.remove(temp_mesh);bpy.context.view_layer.update()
    assert rename_equal and baking_equal,'Geometry representation invariance failed'
    dump(private/'representation_invariance.json',{'rename_equal':rename_equal,'mesh_baking_equal':baking_equal,'scope':'actual selected object in Blender; no source file saved'})
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=24
    aspect=scene.render.resolution_y/scene.render.resolution_x
    scene.render.resolution_x=768;scene.render.resolution_y=round(768*aspect);scene.render.resolution_percentage=100
    scene.render.image_settings.file_format='PNG';scene.render.film_transparent=False
    # A fixed target-only silhouette pass can reveal actual visibility, not bbox.
    scene.use_nodes=True;tree=scene.node_tree;tree.nodes.clear();layer=tree.nodes.new('CompositorNodeRLayers');out=tree.nodes.new('CompositorNodeComposite');tree.links.new(layer.outputs['Image'],out.inputs['Image'])
    ids={o.name:o.pass_index for o in scene.objects}
    for o in scene.objects:o.pass_index=1 if o==target else 0
    bpy.context.view_layer.use_pass_object_index=True
    mask=tree.nodes.new('CompositorNodeIDMask');mask.index=1;mask.use_antialiasing=True;tree.links.new(layer.outputs['IndexOB'],mask.inputs['ID value'])
    fileout=tree.nodes.new('CompositorNodeOutputFile');fileout.format.file_format='PNG';fileout.format.color_mode='BW';fileout.base_path=str(controls)
    tree.links.new(mask.outputs['Alpha'],fileout.inputs[0])
    rows=[]
    for label,mult in [('oracle-correct',0),('no-op',1),('worse-edit',2)]:
        target.matrix_world=original.copy();target.matrix_world.translation+=world_x*shift*mult; bpy.context.view_layer.update()
        image=controls/(label+'.png');fileout.file_slots[0].path=label+'_mask_';rhash=render(scene,image)
        masks=list(controls.glob(label+'_mask_*.png'));assert len(masks)==1
        # Inspect pixel mask in Blender without numpy/Pillow dependency.
        m=bpy.data.images.load(str(masks[0]),check_existing=False);w,h=m.size;buf=list(m.pixels);count=0;sx=sy=0;xs=[];ys=[]
        for y in range(h):
            for x in range(w):
                if buf[4*(y*w+x)]>.5:count+=1;sx+=x;sy+=y;xs.append(x);ys.append(y)
        bpy.data.images.remove(m)
        if not count:raise RuntimeError('target not visible in '+label)
        center=[sx/count/w,1-sy/count/h];pixel_bbox=[min(xs)/w,1-(max(ys)+1)/h,(max(xs)+1)/w,1-min(ys)/h]
        current={o.name:signature(o) for o in scene.objects if o!=target};changed=[k for k in base_sigs if current.get(k)!=base_sigs[k]]
        assert not changed,'Non-target geometry changed'
        actual_geometry,_=scene_geometry(scene);anonymous=geometry_score(actual_geometry,oracle_geometry)
        assert anonymous['target_found'] and anonymous['non_target_changed']==0,'Anonymous correspondence/preservation failed'
        dump(controls/(label+'_geometry.json'),{'objects':actual_geometry})
        actual_target=geometry_feature(target)
        receipt={'anonymous_geometry_score':anonymous,'target_world_geometry':actual_target,'condition':label,'target_matrix':matrix(target.matrix_world),'non_target_changes':0,'target_visible_pixels':count,'target_pixel_center':center,'target_pixel_bbox':pixel_bbox,'camera_hash':camera_hash,'mask_sha256':sha(masks[0])}
        rp=controls/(label+'_receipt.json');dump(rp,receipt)
        rows.append({'condition':label,'render_hash':rhash,'execution_receipt_hash':sha(rp),'pixel_center':center,'visible_pixels':count,'position_error_m':anonymous['position_error_m'],'recovery_fraction':anonymous['recovery_fraction'],'primary_score':anonymous['score'],'target_world_center':actual_target['center'],'target_world_bounds':actual_target['world_bounds']})
        if label=='no-op':
            # Public .blend contains only observed perturbed state, no oracle IDs.
            for o in scene.objects:o.pass_index=ids[o.name]
            tree.nodes.remove(fileout);tree.nodes.remove(mask)
            bpy.ops.wm.save_as_mainfile(filepath=str(public/'public_state.blend'),copy=True)
            fileout=tree.nodes.new('CompositorNodeOutputFile');fileout.format.file_format='PNG';fileout.format.color_mode='BW';fileout.base_path=str(controls)
            mask=tree.nodes.new('CompositorNodeIDMask');mask.index=1;mask.use_antialiasing=True;tree.links.new(layer.outputs['IndexOB'],mask.inputs['ID value']);tree.links.new(mask.outputs['Alpha'],fileout.inputs[0])
            for o in scene.objects:o.pass_index=1 if o==target else 0
    ref=Path(args.reference);(public/'reference.jpg').write_bytes(ref.read_bytes());dump(public/'history.json',[])
    state_hash=sha(public/'public_state.blend');baseline=rows[0]['pixel_center']
    # Independent observation-space ordering plus 3D displacement diagnostics.
    for r in rows:
        r['center_error_auxiliary']=math.dist(r['pixel_center'],baseline);r['score']=r['primary_score'];r['state_hash']=jsha({'source_hash':source_hash,'condition':r['condition'],'receipt':r['execution_receipt_hash']})
    passed=rows[0]['score']>rows[1]['score']>rows[2]['score']
    dump(private/'oracle.json',{'oracle_type':'controlled_perturbation','baseline_is_photo_3d_gt':False,'source_sha256':source_hash,'target_original_matrix':matrix(original),'local_object_name':target.name,'camera':camera,'camera_hash':camera_hash,'reference_sha256':sha(ref),'baseline_pixel_center':baseline,'injected_world_direction':list(world_x),'injected_step':shift})
    dump(root/'metric_sanity.json',{'kind':'rendered_state_controls','case_id':'FB-01','camera_hash':camera_hash,'metric_version':'anonymous_world_geometry_v3','primary_metric':'target_world_center_error_m','controls':rows,'automatic_geometry_ordering':passed,'visual_review_status':'pending','ready_for_hint':False})
    dump(root/'public_manifest.json',{'protocol_track':'C','source_history_id':None,'state_hash':state_hash,'history_hash':sha(public/'history.json'),'reference_hash':sha(public/'reference.jpg'),'evaluation_camera_hash':camera_hash,'status':'candidate_pending_visual_review','source_unchanged':sha(source)==source_hash})
    assert sha(source)==source_hash
    print(json.dumps({'out':str(root),'source_unchanged':True,'target_visible_all':True,'non_target_changes':0,'automatic_geometry_ordering':passed,'ready_for_hint':False}))

if __name__=='__main__':main()
