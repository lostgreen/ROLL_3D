"""Read-only Blender audit of source/public state and evaluator isolation.

blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
 --python audit_public_state.py -- --source source.blend --state public.blend \
 --camera PublicCamera0 --out audit.json

No save, render, model calls, or raw property values in output. This checks known
oracle markers, evaluator nodes and tags; it is not a universal steganography
proof. Camera identity/data and lights are audited separately from render size.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import bpy

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def plain(x):
    if x is None or isinstance(x,(bool,int,float,str)):return x
    if isinstance(x,bpy.types.ID):return {'id_type':x.bl_rna.identifier,'name':x.name}
    try:return [plain(v) for v in x]
    except TypeError:return str(type(x).__name__)
def scalar_rna(obj):
    result={}
    for p in obj.bl_rna.properties:
        if p.identifier in {'rna_type','name','name_full','users','use_fake_user','tag','is_updated','is_updated_data','session_uid'}:continue
        if p.type in {'BOOLEAN','INT','FLOAT','STRING','ENUM'}:
            try:result[p.identifier]=plain(getattr(obj,p.identifier))
            except (AttributeError,TypeError):pass
    return result
def nodes(tree):
    if tree is None:return None
    return {'nodes':[{'name':n.name,'type':n.bl_idname,'rna':scalar_rna(n),'inputs':[(s.name,plain(s.default_value)) for s in n.inputs if hasattr(s,'default_value')]} for n in tree.nodes],
            'links':[(l.from_node.name,l.from_socket.name,l.to_node.name,l.to_socket.name) for l in tree.links]}
def get_state(path,camera):
    bpy.context.preferences.filepaths.use_scripts_auto_execute=False
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False)
    scene=bpy.context.scene;cam=bpy.data.objects.get(camera)
    if cam is None or cam.type!='CAMERA':raise RuntimeError('evaluation camera missing')
    cam_payload={'matrix':[list(r) for r in cam.matrix_world],'data':scalar_rna(cam.data)}
    lights={o.name:{'matrix':[list(r) for r in o.matrix_world],'data':scalar_rna(o.data),'nodes':nodes(o.data.node_tree),'hide_render':o.hide_render} for o in scene.objects if o.type=='LIGHT'}
    world={'rna':scalar_rna(scene.world),'nodes':nodes(scene.world.node_tree)} if scene.world else None
    tags={'objects':{o.name:o.pass_index for o in bpy.data.objects},'materials':{m.name:m.pass_index for m in bpy.data.materials}}
    bad_names=[];bad_properties=[];bad_nodes=[]
    tokens=['private_oracle','target_original_matrix','correct_offset','injected_world_direction','injected_step','privateeval']
    for family in ['objects','meshes','materials','cameras','lights','worlds','scenes','node_groups','texts']:
        for block in getattr(bpy.data,family):
            if 'privateeval' in block.name.lower():bad_names.append(family+'/'+block.name)
            for key in block.keys():
                if key=='_RNA_UI':continue
                value=plain(block.get(key));data=json.dumps({key:value},ensure_ascii=False).lower()
                if any(t in data for t in tokens):bad_properties.append(family+'/'+block.name+'/'+key)
    trees=[('scene/'+s.name,s.node_tree) for s in bpy.data.scenes if s.use_nodes]
    for owner,tree in trees:
        for n in tree.nodes:
            if n.bl_idname in {'CompositorNodeIDMask','CompositorNodeOutputFile'}:bad_nodes.append(owner+'/'+n.bl_idname)
    return {'file_sha256':sha(path),'camera_hash':digest(cam_payload),'lights_hash':digest(lights),'world_hash':digest(world),'light_count':len(lights),
            'tags':tags,'render_size':[scene.render.resolution_x,scene.render.resolution_y,scene.render.resolution_percentage],
            'active_camera':scene.camera.name if scene.camera else None,'bad_names':bad_names,'bad_properties':bad_properties,'bad_compositor_nodes':bad_nodes,
            'objects':len(scene.objects)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--state',required=True);p.add_argument('--out',required=True);p.add_argument('--camera',default='PublicCamera0');a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    out=Path(a.out)
    if out.exists():raise RuntimeError('refuse overwrite')
    before={str(Path(x)):sha(x) for x in [a.source,a.state]};source=get_state(a.source,a.camera);state=get_state(a.state,a.camera)
    tags_same=state['tags']==source['tags'];source.pop('tags');state.pop('tags')
    checks={'camera_data_matrix_unchanged':state['camera_hash']==source['camera_hash'],
            'light_data_matrix_unchanged':state['lights_hash']==source['lights_hash'],
            'world_unchanged':state['world_hash']==source['world_hash'],
            'object_material_pass_indices_restored':tags_same,
            'no_private_eval_datablocks':not state['bad_names'],'no_oracle_marker_properties':not state['bad_properties'],
            'no_eval_compositor_nodes':not state['bad_compositor_nodes'],
            'source_and_state_files_unchanged':all(sha(k)==v for k,v in before.items())}
    result={'kind':'actual_blend_readonly_audit','checks':checks,'passed':all(checks.values()),'source':source,'public_state':state,
            'render_resolution_not_in_camera_hash':True,'scope':'known evaluator tags/properties/nodes; no universal information-flow proof'}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'out':str(out),'passed':result['passed'],'checks':checks}))
    if not result['passed']:raise RuntimeError('public state audit failed; see compact checks artifact')
if __name__=='__main__':main()
