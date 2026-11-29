"""Evaluator-only, anonymous geometric matching and non-target preservation.

Input components have center/size numeric triples and mesh_hash/matrix_world.
Anonymous minimum-cost one-to-one assignment prevents object names earning
credit. IDs may link the SAME retained object across before/after only.
"""
import argparse,json,math
from pathlib import Path
import numpy as np

def linear_sum_assignment(cost):
    # Rectangular Hungarian assignment, no SciPy dependency on the audit host.
    transpose=cost.shape[0]>cost.shape[1]
    c=cost.T if transpose else cost;n,m=c.shape
    u=[0.0]*(n+1);v=[0.0]*(m+1);p=[0]*(m+1);way=[0]*(m+1)
    for i in range(1,n+1):
        p[0]=i;j0=0;mins=[float('inf')]*(m+1);used=[False]*(m+1)
        while True:
            used[j0]=True;i0=p[j0];delta=float('inf');j1=0
            for j in range(1,m+1):
                if not used[j]:
                    cur=c[i0-1,j-1]-u[i0]-v[j]
                    if cur<mins[j]:mins[j]=float(cur);way[j]=j0
                    if mins[j]<delta:delta=mins[j];j1=j
            for j in range(m+1):
                if used[j]:u[p[j]]+=delta;v[j]-=delta
                else:mins[j]-=delta
            j0=j1
            if p[j0]==0:break
        while True:
            j1=way[j0];p[j0]=p[j1];j0=j1
            if j0==0:break
    pairs=[(p[j]-1,j-1) for j in range(1,m+1) if p[j]]
    a=np.asarray([x[0] for x in pairs]);b=np.asarray([x[1] for x in pairs]);return (b,a) if transpose else (a,b)

def pair_error(a,b):
    ac=np.asarray(a['center'],float);bc=np.asarray(b['center'],float)
    az=np.asarray(a['size'],float);bz=np.asarray(b['size'],float)
    if np.any(bz<=0) or np.any(az<=0):return 1e6
    return float(np.linalg.norm((ac-bc)/np.maximum(bz,1e-6))+np.abs(np.log(az/bz)).mean())

def compare(pred,target,tolerance):
    if not target:raise ValueError('empty oracle target')
    if not pred:return {'component_error':None,'component_accuracy':0.0,'geometry_score':0.0,'matched':0,'extras':0}
    cost=np.asarray([[pair_error(a,b) for b in target] for a in pred]);i,j=linear_sum_assignment(cost)
    assigned=cost[i,j];matched=int(np.sum(assigned<=tolerance));missing=len(target)-len(j)
    error=float((np.minimum(assigned,5).sum()+5*missing)/len(target))
    return {'component_error':error,'component_accuracy':matched/len(target),'geometry_score':math.exp(-error),'matched':matched,'extras':len(pred)-len(i),'matching':'anonymous_min_cost_center_and_size'}

def preserved(before,after,target_ids):
    a={x['identity']:x for x in before if x['identity'] not in target_ids};b={x['identity']:x for x in after};changed=[]
    for key,x in a.items():
        if key not in b or x['mesh_hash']!=b[key]['mesh_hash'] or not np.allclose(x['matrix_world'],b[key]['matrix_world'],atol=1e-6,rtol=0):changed.append(key)
    return {'non_target_count':len(a),'non_target_changed':len(changed),'preserved_fraction':1-len(changed)/len(a) if a else None,'unrelated_new_objects':sum(k not in a and k not in target_ids for k in b)}

def recovery(before_error,after_error):
    if before_error is None or after_error is None or before_error<=0:return None
    return (before_error-after_error)/before_error

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--prediction',required=True);a.add_argument('--oracle',required=True);a.add_argument('--out',required=True);args=a.parse_args();p=json.loads(Path(args.prediction).read_text());o=json.loads(Path(args.oracle).read_text())
    r=compare(p['components'],o['components'],o['match_tolerance'])
    if 'before_error' in o:r['recovery_fraction']=recovery(o['before_error'],r['component_error'])
    if all(x in p for x in ['before_objects','after_objects']):r.update(preserved(p['before_objects'],p['after_objects'],o['target_ids']))
    Path(args.out).write_text(json.dumps(r,indent=2));print(json.dumps(r))
