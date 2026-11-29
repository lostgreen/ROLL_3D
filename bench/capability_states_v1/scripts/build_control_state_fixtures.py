"""Private regression fixtures from actual control receipts, no metric scoring.

Uses recorded rendered transforms to create private .blend fixtures. The scorer
receives only each resulting state, never its condition or recorded score.
Original artifacts are read-only. Not an agent path.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import bpy
from mathutils import Vector,Matrix
from inspect_state_components import sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',required=True,choices=['OBS-01','FB-01','GEO-01']);p.add_argument('--source',required=True);p.add_argument('--controls',required=True);p.add_argument('--out',required=True);p.add_argument('--camera',default='PublicCamera0');a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    root=Path(a.controls);out=Path(a.out);source=Path(a.source)
    if out.exists():raise RuntimeError('refuse overwrite')
    out.mkdir(parents=True);before=sha(source);rows=[]
    for label in ['oracle-correct','no-op','worse-edit']:
        bpy.context.preferences.filepaths.use_scripts_auto_execute=False;bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False);scene=bpy.context.scene;scene.camera=bpy.data.objects[a.camera]
        rp=root/'controls'/(label+'_receipt.json');r=json.loads(rp.read_text())
        if a.case=='FB-01':
            oracle=json.loads((root/'private_oracle/oracle.json').read_text());o=bpy.data.objects[oracle['local_object_name']];o.matrix_world=Matrix(r['target_matrix'])
        else:
            if a.case=='OBS-01':
                selected=json.loads((root/'private_oracle/selection.json').read_text())['selected'];o=bpy.data.objects[selected['stem']['object']];indices=set(i for c in selected['group'] for i in c['indices']);oracle=json.loads((root/'private_oracle/oracle.json').read_text());delta=Vector(oracle['world_direction'])*r['offset']
            else:
                selected=json.loads((root/'private_oracle/candidate_selection.json').read_text())['groups'][0]['target'];o=bpy.data.objects[selected['object']];indices=set(selected['indices']);lo,hi=r['geometry']['target_world_bounds'];center=Vector([(lo[k]+hi[k])/2 for k in range(3)]);delta=center-Vector(selected['center'])
            o.data=o.data.copy();inv=o.matrix_world.inverted()
            for i in indices:o.data.vertices[i].co=inv@(o.matrix_world@o.data.vertices[i].co+delta)
            o.data.update()
        bpy.context.view_layer.update();path=out/(label+'.blend');bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True)
        rows.append({'condition':label,'state':str(path),'state_sha256':sha(path),'actual_render_receipt_sha256':sha(rp)})
    assert sha(source)==before
    (out/'manifest.json').write_text(json.dumps({'kind':'private_actual_control_reconstruction','source_unchanged':True,'fixtures':rows},indent=2)+'\n')
    print(json.dumps({'out':str(out),'fixture_count':len(rows),'source_unchanged':True}))
if __name__=='__main__':main()
