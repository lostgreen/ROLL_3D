"""GEO-01 Track C: one visible ladder rung leaves the rail plane.

Source must be real dorm geometry_hint step5. The three controls diagnose local
connection geometry, not whole-photo reconstruction or historical hint gain.
Select by numeric geometry/projection, never names. Fail rather than loosen
visibility/contact gates. Render CPU only; no source overwrite or API calls.
"""
import argparse,hashlib,json,math,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from inspect_state_components import components,bounds,projection,sha
from eval_ladder_structure import box_gap,score
from build_observation_controls import geom_hash,read_mask

def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def jsha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def lighting(scene):
    return {'lights':[{'name':o.name,'matrix':[list(r) for r in o.matrix_world],
             'type':o.data.type,'energy':o.data.energy,'color':list(o.data.color),
             'size':getattr(o.data,'size',None)} for o in scene.objects if o.type=='LIGHT'],
            'world':{'color':list(scene.world.color),'use_nodes':scene.world.use_nodes,
             'nodes':[(n.type,[(s.name,list(s.default_value) if hasattr(s.default_value,'__len__') else s.default_value)
                for s in n.inputs if hasattr(s,'default_value')]) for n in scene.world.node_tree.nodes] if scene.world.use_nodes else []}}
def camera_state(cam):
    return {'matrix':[list(r) for r in cam.matrix_world],'type':cam.data.type,
            'lens':cam.data.lens,'sensor_width':cam.data.sensor_width,'ortho_scale':cam.data.ortho_scale}
def collect(scene,cam,evaluated=False):
    rows=[]
    for ob in scene.objects:
        if ob.type!='MESH' or ob.hide_render:continue
        eval_ob=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()) if evaluated else None
        mesh=eval_ob.to_mesh() if evaluated else ob.data
        for idx in components(mesh):
            pts=[ob.matrix_world@mesh.vertices[i].co for i in idx];lo,hi=bounds(pts);sz=[hi[k]-lo[k] for k in range(3)]
            if min(sz)<=0:continue
            if not ((1.2<sz[2]<2.8 and .015<sz[0]<.14 and .015<sz[1]<.14) or
                    (.015<sz[2]<.14 and .2<max(sz[:2])<.85 and min(sz[:2])<.14)):continue
            rows.append({'object':ob.name,'indices':idx,'center':[(lo[k]+hi[k])/2 for k in range(3)],
                         'size':sz,'world_min':lo,'world_max':hi,'bbox':projection(pts,scene,cam)})
        if eval_ob:eval_ob.to_mesh_clear()
    return rows
def anonymous(r):return {k:r[k] for k in ['center','size','world_min','world_max']}
def select_groups(rows,scene=None,cam=None):
    rails=[r for r in rows if r['size'][2]>1.2];rungs=[r for r in rows if r['size'][2]<.14];groups=[];rejected=[]
    for i,ra in enumerate(rails):
        for rb in rails[i+1:]:
            d=[abs(ra['center'][k]-rb['center'][k]) for k in range(3)]
            axis=0 if .2<d[0]<.8 and d[1]<.05 else 1 if .2<d[1]<.8 and d[0]<.05 else None
            if axis is None or d[2]>.07 or abs(ra['size'][2]-rb['size'][2])>.08:continue
            # Inspection proved only the rail feet leave the frame (ymax
            # 1.0517/1.0026); the chosen rung and both joints are visible.
            # Restrict the task to these local contacts, not the cropped feet.
            if any(not r['bbox'] or not (.03<r['bbox'][0]<r['bbox'][2]<.97 and r['bbox'][1]<.85 and r['bbox'][3]>.15) for r in [ra,rb]):
                rejected.append({'rails':[ra['object'],rb['object']],'reason':'rails have no usable in-frame segment'});continue
            x=sum((r['bbox'][0]+r['bbox'][2])/2 for r in [ra,rb])/2
            if not .56<x<.88:
                rejected.append({'rails':[ra['object'],rb['object']],'reason':'not right-side projected group'});continue
            connected=[r for r in rungs if max(box_gap(r,ra),box_gap(r,rb))<.012 and r['size'][axis]>.2]
            if not 3<=len(connected)<=7:
                rejected.append({'rails':[ra['object'],rb['object']],'reason':'requires 3..7 actually connected rungs','rung_count':len(connected)});continue
            ordered=sorted(connected,key=lambda r:r['center'][2]);eligible=[]
            for r in ordered[1:-1]:
                b=r['bbox']
                if not b or not (.03<b[0]<b[2]<.97 and .03<b[1]<b[3]<.97 and (b[2]-b[0])*768>12 and .25<(b[1]+b[3])/2<.8):continue
                joints=[]
                for rail in [ra,rb]:
                    pt=Vector(rail['center']);pt.z=r['center'][2]
                    if scene is not None:
                        q=world_to_camera_view(scene,cam,pt);joints.append([q.x,1-q.y,q.z])
                if joints and any(not (.03<q[0]<.97 and .03<q[1]<.97 and q[2]>0) for q in joints):continue
                eligible.append(r)
            if not eligible:
                rejected.append({'rails':[ra['object'],rb['object']],'reason':'no fully visible middle rung and two local joints'});continue
            target=min(eligible,key=lambda r:abs((r['bbox'][1]+r['bbox'][3])/2-.55))
            groups.append({'rails':[ra,rb],'rungs':ordered,'target':target,'width_axis':axis,
                           'rank':abs(x-.68),'center_x':x})
    return sorted(groups,key=lambda g:g['rank']),rejected

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--reference',required=True);a.add_argument('--camera',default='PublicCamera0');a.add_argument('--shift-meters',type=float,default=.15);a.add_argument('--candidate-index',type=int,default=0)
    args=a.parse_args(sys.argv[sys.argv.index('--')+1:]);root=Path(args.out)
    if root.exists():raise RuntimeError('refuse overwrite')
    if not .08<=args.shift_meters<=.25:raise RuntimeError('bounded rung plane shift must be 0.08..0.25m')
    for p in [root/'controls',root/'private_oracle',root/'public']:p.mkdir(parents=True)
    source=Path(bpy.data.filepath);source_hash=sha(source);scene=bpy.context.scene;cam=bpy.data.objects[args.camera];scene.camera=cam
    ch=jsha(camera_state(cam));lh=jsha(lighting(scene));rows=collect(scene,cam);groups,rejected=select_groups(rows,scene,cam)
    dump(root/'private_oracle/candidate_selection.json',{'source':str(source),'source_sha256':source_hash,'source_condition':'geometry_hint','selection':'numeric component bounds; actual rail contacts; entire target rung and two local joints in frame; rail feet may be cropped','groups':groups,'rejected_groups':rejected,'all_components_compact':[{k:v for k,v in row.items() if k!='indices'} for row in rows]})
    if len(groups)<=args.candidate_index:raise RuntimeError('no visible connected local rung and joints; inspect candidate_selection, do not relax automatically')
    g=groups[args.candidate_index];r=g['target'];target=bpy.data.objects[r['object']];ids=set(r['indices']);target.data=target.data.copy()
    original={i:target.data.vertices[i].co.copy() for i in ids};world={i:target.matrix_world@p for i,p in original.items()};inv=target.matrix_world.inverted()
    direction=Vector((0,0,0));axis=1-g['width_axis'];direction[axis]=-1 if r['center'][axis]>0 else 1
    def move(offset):
        for i,p in world.items():target.data.vertices[i].co=inv@(p+direction*offset)
        target.data.update();bpy.context.view_layer.update()
    ordered=g['rails']+g['rungs'];oracle={'components':[anonymous(x) for x in ordered],'width_axis':g['width_axis'],'target_rung_index':2+g['rungs'].index(r),'contact_tolerance_m':.012,'baseline_is_photo_3d_gt':False}
    baseline_score=score([anonymous(x) for x in collect(scene,cam,evaluated=True)],oracle)
    if not baseline_score['valid'] or baseline_score['connection_fraction']!=1:raise RuntimeError('baseline is not connected under actual geometric measurement')
    dump(root/'private_oracle/geometry_oracle.json',oracle)
    before={ob.name:geom_hash(ob,ids if ob==target else None) for ob in scene.objects}
    # Save the model-visible controlled state before adding any evaluator tags.
    move(args.shift_meters);bpy.ops.wm.save_as_mainfile(filepath=str(root/'public/public_state.blend'),copy=True);move(0)
    shutil.copy2(args.reference,root/'public/reference.jpg');dump(root/'public/history.json',[])
    (root/'public/task.txt').write_text('右侧过道梯子有一根踏步偏离了两根侧杆所在的平面。修复踏步与侧杆的连接，保留其它部分。\n')
    # A material pass isolates one connected component without splitting mesh.
    for m in bpy.data.materials:m.pass_index=0
    mats=list(target.data.materials);mapping={}
    for p in target.data.polygons:
        hit=ids.intersection(p.vertices)
        if hit and len(hit)!=len(p.vertices):raise RuntimeError('selection cuts a polygon')
        if not hit:continue
        old=p.material_index
        if old not in mapping:
            mat=mats[old].copy() if old<len(mats) and mats[old] else bpy.data.materials.new('PrivateEvalMaterial')
            mat.pass_index=1;target.data.materials.append(mat);mapping[old]=len(target.data.materials)-1
        p.material_index=mapping[old]
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=24;aspect=scene.render.resolution_y/scene.render.resolution_x
    scene.render.resolution_x=768;scene.render.resolution_y=round(768*aspect);scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    scene.use_nodes=True;tree=scene.node_tree;tree.nodes.clear();layer=tree.nodes.new('CompositorNodeRLayers');out=tree.nodes.new('CompositorNodeComposite');tree.links.new(layer.outputs['Image'],out.inputs['Image']);bpy.context.view_layer.use_pass_material_index=True
    mask=tree.nodes.new('CompositorNodeIDMask');mask.index=1;mask.use_antialiasing=True;tree.links.new(layer.outputs['IndexMA'],mask.inputs['ID value']);fout=tree.nodes.new('CompositorNodeOutputFile');fout.base_path=str(root/'controls');fout.format.file_format='PNG';fout.format.color_mode='BW';tree.links.new(mask.outputs['Alpha'],fout.inputs[0])
    controls=[]
    for label,mult in [('oracle-correct',0),('no-op',1),('worse-edit',2)]:
        move(args.shift_meters*mult)
        assert jsha(camera_state(cam))==ch and jsha(lighting(scene))==lh,'camera or light changed'
        assert all(geom_hash(ob,ids if ob==target else None)==before[ob.name] for ob in scene.objects),'non-target geometry changed'
        actual=collect(scene,cam,evaluated=True);metric=score([anonymous(x) for x in actual],oracle)
        assert metric['valid'],'actual component correspondence failed'
        image=root/'controls'/(label+'.png');scene.render.filepath=str(image);fout.file_slots[0].path=label+'_mask_';bpy.ops.render.render(write_still=True)
        masks=list((root/'controls').glob(label+'_mask_*.png'));assert len(masks)==1;visible=read_mask(masks[0]);assert visible['pixels']>=12,'target insufficiently visible'
        receipt={'condition':label,'camera_hash':ch,'light_hash':lh,'non_target_geometry_changes':0,'actual_mask':visible,'geometry':metric,'measurement_source':'actual evaluated world mesh bounds; anonymous global correspondence; rung-to-rail AABB contact','source_condition':'geometry_hint'}
        rp=root/'controls'/(label+'_receipt.json');dump(rp,receipt);dump(root/'controls'/(label+'_geometry.json'),{'components':[anonymous(x) for x in actual]})
        controls.append({'condition':label,'score':metric['score'],'state_hash':jsha([anonymous(x) for x in actual]),'render_hash':sha(image),'execution_receipt_hash':sha(rp),'visible_pixels':visible['pixels'],'mask_center':visible['center'],'target_contact_gap_m':metric['target_mean_contact_gap_m'],'connection_fraction':metric['connection_fraction']})
    good=controls[0]['score']>controls[1]['score']>controls[2]['score']
    assert good,'strict contact-gap ordering failed'
    for row in controls:
        row['pixel_displacement_from_baseline']=math.dist([row['mask_center'][0]*scene.render.resolution_x,row['mask_center'][1]*scene.render.resolution_y],
          [controls[0]['mask_center'][0]*scene.render.resolution_x,controls[0]['mask_center'][1]*scene.render.resolution_y])
    assert controls[1]['pixel_displacement_from_baseline']>=4,'no-op rung displacement too small to see'
    assert controls[2]['pixel_displacement_from_baseline']>controls[1]['pixel_displacement_from_baseline'],'worse not farther in actual mask'
    assert sha(source)==source_hash,'source changed'
    dump(root/'metric_sanity.json',{'case_id':'GEO-01','kind':'rendered_state_controls','primary_metric':'actual_rung_rail_contact_gap','controls':controls,'camera_hash':ch,'light_hash':lh,'automatic_ordering':good,'visual_review_status':'pending','ready_for_hint':False})
    dump(root/'public_manifest.json',{'protocol_track':'C','source_history_id':None,'source_condition':'geometry_hint','source_sha256':source_hash,'source_unchanged':True,'state_hash':sha(root/'public/public_state.blend'),'reference_hash':sha(root/'public/reference.jpg'),'history_hash':sha(root/'public/history.json'),'camera_hash':ch,'status':'candidate_pending_visual_review','ready_for_hint':False})
    print(json.dumps({'out':str(root),'automatic_ordering':good,'non_target_changes':0,'ready_for_hint':False}))

if __name__=='__main__':main()
