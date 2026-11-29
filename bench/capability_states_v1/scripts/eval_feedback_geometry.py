"""Anonymous global correspondence plus actual world-space target error.

Names/transforms are not inputs. World geometry hashes are invariant to object
rename and baking the same transform into vertices (quantized at 0.1 mm).
Target index is private oracle bookkeeping, never published to the model.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from eval_local_geometry import linear_sum_assignment,pair_error

def score(prediction,oracle):
    target_index=oracle['target_index'];reference=oracle['objects'];m,n=len(reference),len(prediction)
    if not n:return {'target_found':False,'position_error_m':None,'recovery_fraction':None,'score':-1e6,'non_target_changed':m-1,'unmatched_new_objects':0}
    costs=np.asarray([[0.0 if r['world_geometry_hash']==p['world_geometry_hash'] else 1.0+pair_error(p,r) for p in prediction] for r in reference]);ri,pj=linear_sum_assignment(costs);match=dict(zip(ri.tolist(),pj.tolist()))
    changed=sum(i not in match or r['world_geometry_hash']!=prediction[match[i]]['world_geometry_hash'] for i,r in enumerate(reference) if i!=target_index)
    if target_index not in match:return {'target_found':False,'position_error_m':None,'recovery_fraction':None,'score':-1e6,'non_target_changed':changed,'unmatched_new_objects':max(0,n-len(match))}
    r=reference[target_index];p=prediction[match[target_index]];size_error=sum(abs(math.log(max(s,1e-9)/max(t,1e-9))) for s,t in zip(p['size'],r['size']))/3
    found=size_error<oracle.get('max_target_size_log_error',.2)
    err=math.dist(r['center'],p['center']);before=oracle.get('initial_position_error_m')
    return {'target_found':found,'position_error_m':err if found else None,'target_size_log_error':size_error,'recovery_fraction':(before-err)/before if found and before else None,'score':-err if found else -1e6,'non_target_changed':changed,'unmatched_new_objects':max(0,n-len(match)),'assignment':'anonymous_global_world_geometry_then_center_size','full_geometry_preserved':all(i in match and r['world_geometry_hash']==prediction[match[i]]['world_geometry_hash'] for i,r in enumerate(reference))}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prediction',required=True);a.add_argument('--oracle',required=True);a.add_argument('--out',required=True);args=a.parse_args();p=json.loads(Path(args.prediction).read_text());o=json.loads(Path(args.oracle).read_text());r=score(p['objects'],o);Path(args.out).write_text(json.dumps(r,indent=2));print(json.dumps(r))
