"""Synthetic arithmetic/regression tests, NOT a real-state Bench acceptance."""
import copy,itertools,json,tempfile
from pathlib import Path
import numpy as np
from eval_2d_anchors import measure,iou
from eval_local_geometry import compare,preserved,linear_sum_assignment
from check_metric_sanity import check
from validate_case import check as validate

def main():
    target=[{'center':[0,0,0],'size':[1,2,1]},{'center':[3,0,0],'size':[1,2,1]}]
    noop=copy.deepcopy(target);noop[0]['center'][0]=0.2
    worse=copy.deepcopy(target);worse[0]['center'][0]=1.2
    scores=[compare(x,target,.1)['geometry_score'] for x in [target,noop,worse]]
    assert scores[0]>scores[1]>scores[2]
    assert compare(list(reversed(target)),target,.1)==compare(target,target,.1)
    assert compare([],target,.1)['geometry_score']==0
    # Check assignment against exhaustive optima including rectangular cases.
    for n,m in [(2,3),(3,2),(4,4)]:
        c=np.random.default_rng(n+m).random((n,m));i,j=linear_sum_assignment(c)
        z=c if n<=m else c.T
        expected=min(sum(z[k,p[k]] for k in range(len(z))) for p in itertools.permutations(range(z.shape[1]),z.shape[0]))
        assert abs(c[i,j].sum()-expected)<1e-10
    o={'bbox_xyxy':[.2,.2,.5,.5],'image_size':[100,100],'camera_hash':'test'};a=np.zeros((100,100),bool);a[20:50,20:50]=1;b=np.zeros_like(a);b[30:60,30:60]=1;c=np.zeros_like(a);c[50:80,50:80]=1
    assert measure(a,o,'test')['anchor_score']>measure(b,o,'test')['anchor_score']>measure(c,o,'test')['anchor_score']
    assert iou(a,a)==1 and iou(a,np.zeros_like(a))==0
    try:measure(a,o,'wrong')
    except ValueError:pass
    else:raise AssertionError('camera mismatch accepted')
    assert check({'kind':'synthetic','controls':[]})['status']=='failed'
    assert check({'kind':'rendered_state_controls','controls':[]})['status']=='failed'
    before=[dict(identity='a',mesh_hash='mesh',matrix_world=np.eye(4).tolist())];after=copy.deepcopy(before);after[0]['matrix_world'][0][3]=1
    assert preserved(before,after,[])['non_target_changed']==1
    for case in (Path(__file__).parents[1]/'cases').glob('*/case.yaml'):
        assert not validate(case)['ready']
        assert not validate(case,True)['errors']
    print(json.dumps({'passed':True,'kind':'synthetic_arithmetic_only','real_case_acceptance':False,'checks':['monotonic_position_scale','anonymous_matching','empty_penalty','rectangular_assignment','camera_lock','preservation','reject_missing_control_evidence','candidate_not_ready']}))

if __name__=='__main__':main()
