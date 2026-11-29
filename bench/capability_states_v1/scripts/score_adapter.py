"""CPU, evaluator-only scoring of one actual submitted .blend.

Supports local edits retaining component shape/topology. All non-target world
geometry must be preserved. Deletion, ambiguous correspondence, arbitrary
topology rewrites or changed camera/light are explicit failures/unscorable;
they never count as improvement. No condition label is accepted by the scorer.
"""
import argparse,collections,hashlib,json,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
import numpy as np
from inspect_state_components import components,bounds,projection,sha
from eval_local_geometry import linear_sum_assignment
from eval_ladder_structure import score as structure_score
from audit_public_state import scalar_rna,nodes,digest

def features(scene):
    rows=[];deps=bpy.context.evaluated_depsgraph_get()
    for ob in scene.objects:
        if ob.type!='MESH' or ob.hide_render:continue
        eo=ob.evaluated_get(deps);mesh=eo.to_mesh()
        for ids in components(mesh):
            idset=set(ids);pts=[ob.matrix_world@mesh.vertices[i].co for i in ids]
            lo,hi=bounds(pts);q={i:tuple(round(float(v)*10000) for v in ob.matrix_world@mesh.vertices[i].co) for i in ids}
            faces=[sorted(q[i] for i in p.vertices) for p in mesh.polygons if all(i in idset for i in p.vertices)]
            payload={'v':sorted(q.values()),'f':sorted(faces)}
            rows.append({'center':[(lo[k]+hi[k])/2 for k in range(3)],'size':[hi[k]-lo[k] for k in range(3)],
                         'world_min':lo,'world_max':hi,'world_geometry_hash':digest(payload),'_points':pts})
        eo.to_mesh_clear()
    return rows
def environment(scene,camera):
    cam=bpy.data.objects.get(camera)
    if cam is None or cam.type!='CAMERA':raise RuntimeError('evaluation camera missing')
    lights={o.name:{'matrix':[list(r) for r in o.matrix_world],'data':scalar_rna(o.data),'nodes':nodes(o.data.node_tree),'hide':o.hide_render} for o in scene.objects if o.type=='LIGHT'}
    world={'data':scalar_rna(scene.world),'nodes':nodes(scene.world.node_tree)} if scene.world else None
    return {'camera':digest({'matrix':[list(r) for r in cam.matrix_world],'data':scalar_rna(cam.data)}),
            'lights':digest(lights),'world':digest(world)}
def open_scene(path):
    bpy.context.preferences.filepaths.use_scripts_auto_execute=False
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    return bpy.context.scene
def select_baseline(rows,refs):
    selected=[]
    for ref in refs:
        ranked=sorted((math.dist(r['center'],ref['center'])+math.dist(r['size'],ref['size']),i) for i,r in enumerate(rows))
        if not ranked or ranked[0][0]>.015:return None,'baseline private selector does not match evaluated geometry'
        if len(ranked)>1 and abs(ranked[1][0]-ranked[0][0])<1e-5:return None,'ambiguous baseline target'
        if ranked[0][1] in selected:return None,'duplicate target component mapping'
        selected.append(ranked[0][1])
    return selected,None
def align_local(before,after,target_ids,max_move):
    """Exact anonymous matching first; never borrow an unchanged other column."""
    buckets=collections.defaultdict(list)
    for i,row in enumerate(after):buckets[row['world_geometry_hash']].append(i)
    matched={};remaining=[]
    for i,row in enumerate(before):
        slot=buckets[row['world_geometry_hash']]
        if slot:matched[i]=slot.pop()
        else:remaining.append(i)
    non_target=[i for i in remaining if i not in target_ids]
    candidates=[i for values in buckets.values() for i in values]
    todo=[i for i in target_ids if i not in matched]
    failure={'missing':0,'non_target_damage':len(non_target),'extra_components':0,'unscorable':False}
    if len(candidates)<len(todo):return {},dict(failure,missing=len(todo)-len(candidates),unscorable=True,reason='target component missing')
    if todo:
        costs=[]
        for bi in todo:
            a=before[bi];row=[]
            for pi in candidates:
                b=after[pi];distance=math.dist(a['center'],b['center']);shape=max(abs(a['size'][k]-b['size'][k])/max(abs(a['size'][k]),.01) for k in range(3))
                row.append(distance+shape*100 if shape<.025 and distance<=max_move else 1e6)
            costs.append(row)
        c=np.array(costs);ri,ci=linear_sum_assignment(c);total=float(c[ri,ci].sum())
        if len(ri)!=len(todo) or any(c[r,k]>=1e6 for r,k in zip(ri,ci)):
            return {},dict(failure,unscorable=True,reason='target shape/topology or position outside supported local edit')
        for r,k in zip(ri,ci):
            alternate=c.copy();alternate[r,k]=1e6;ar,ac=linear_sum_assignment(alternate)
            if len(ar)==len(todo) and float(alternate[ar,ac].sum())-total<1e-4:
                return {},dict(failure,unscorable=True,reason='ambiguous target correspondence')
        for r,k in zip(ri,ci):matched[todo[int(r)]]=candidates[int(k)]
        used={candidates[int(k)] for k in ci}
    else:used=set()
    failure['extra_components']=len(set(candidates)-used)
    return {i:after[matched[i]] for i in target_ids},failure

def evaluate(case,source,state,private,camera):
    scene=open_scene(source);env_before=environment(scene,camera);before=features(scene)
    if case=='OBS-01':
        selection=json.loads((private/'selection.json').read_text())['selected'];refs=selection['group'];oracle=json.loads((private/'oracle.json').read_text());limit=2.0
    elif case=='FB-01':
        oracle=json.loads((private/'geometry_oracle.json').read_text());refs=[oracle['objects'][oracle['target_index']]];limit=.8
    else:
        oracle=json.loads((private/'geometry_oracle.json').read_text());refs=[oracle['components'][oracle['target_rung_index']]];limit=.6
    target_ids,error=select_baseline(before,refs)
    if error:return {'valid':False,'unscorable':True,'missing':None,'non_target_damage':None,'reason':error,'score':None}
    scene=open_scene(state);env_after=environment(scene,camera);after=features(scene)
    env_changes=[k for k in env_before if env_before[k]!=env_after[k]]
    mapping,flags=align_local(before,after,target_ids,limit)
    result={'case_id':case,'metric_version':'local_component_adapter_v1','source_sha256':sha(source),'state_sha256':sha(state),
            'before_components':len(before),'after_components':len(after),'environment_changes':env_changes,**flags,'score':None}
    if flags['unscorable'] or flags['non_target_damage'] or flags['extra_components'] or env_changes:
        result['valid']=False
        result.setdefault('reason','non-target geometry or locked environment changed')
        return result
    if case=='OBS-01':
        offsets=[[mapping[i]['center'][k]-before[i]['center'][k] for k in range(3)] for i in target_ids]
        if any(math.dist(x,offsets[0])>.015 for x in offsets):return dict(result,valid=False,reason='column components no longer move coherently')
        if abs(offsets[0][2])>.015:return dict(result,valid=False,reason='column vertical grounding changed')
        cam=bpy.data.objects[camera];points=[p for i in target_ids for p in mapping[i]['_points']];bbox=projection(points,scene,cam)
        if bbox is None or not (0<bbox[0]<bbox[2]<1 and 0<bbox[1]<bbox[3]<1):return dict(result,valid=False,unscorable=True,reason='target not completely projectable in fixed view')
        desired=oracle['annotation']['annotation']['bbox_xyxy'];target_x=(desired[0]+desired[2])/2;measured=(bbox[0]+bbox[2])/2;err=abs(measured-target_x)
        result.update({'score':1-err,'projected_x':measured,'target_projected_error':err,'primary_metric':'horizontal_projected_bbox_center','projected_bbox':bbox,'mask_visibility_checked_here':False})
    elif case=='FB-01':
        actual=mapping[target_ids[0]];error=math.dist(actual['center'],refs[0]['center']);result.update({'score':-error,'position_error_m':error,'recovery_fraction':1-error/oracle['initial_position_error_m'],'primary_metric':'anonymous_actual_world_center_error'})
    else:
        data=structure_score(after,oracle)
        if not data['valid']:return dict(result,valid=False,unscorable=True,reason=data['reason'])
        result.update({'score':data['score'],'structure':data,'primary_metric':'actual_rung_rail_contact_gap'})
    result['valid']=True;return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',required=True,choices=['OBS-01','FB-01','GEO-01']);p.add_argument('--source',required=True);p.add_argument('--state',required=True);p.add_argument('--private',required=True);p.add_argument('--camera',default='PublicCamera0');p.add_argument('--out',required=True);a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=Path(a.out)
    if out.exists():raise RuntimeError('refuse overwrite')
    hashes=[sha(a.source),sha(a.state)]
    result=evaluate(a.case,Path(a.source),Path(a.state),Path(a.private),a.camera)
    result['input_files_unchanged']=hashes==[sha(a.source),sha(a.state)]
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result.get(k) for k in ['case_id','valid','score','missing','non_target_damage','extra_components','unscorable','reason']}))
    if not result['input_files_unchanged']:raise RuntimeError('input file changed')
if __name__=='__main__':main()
