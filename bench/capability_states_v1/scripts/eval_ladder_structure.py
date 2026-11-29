"""Private evaluator: anonymous rail/rung correspondence and physical contact.

The baseline is an existing reconstructed ladder, not photo 3D truth. Names are
ignored. Axis-aligned thin components only; this pilot does not score arbitrary
curved ladders or remeshed single-component structures.
"""
import math
import numpy as np
from eval_local_geometry import linear_sum_assignment


def box_gap(a, b):
    """Euclidean separation of actual world AABBs (zero when they intersect)."""
    return math.sqrt(sum(max(a['world_min'][k]-b['world_max'][k],
                             b['world_min'][k]-a['world_max'][k], 0.0)**2
                         for k in range(3)))


def score(components, oracle):
    refs=oracle['components']; axis=oracle['width_axis']; n=len(refs)
    if len(components)<n:
        return {'valid':False,'reason':'missing structural components'}
    def cost(a,b):
        if min(a['size'])<=0:return 1e6
        shape=sum(abs(math.log(a['size'][i]/b['size'][i])) for i in range(3))
        return shape*3+math.dist(a['center'],b['center'])
    mat=np.array([[cost(a,b) for a in components] for b in refs]);ri,ci=linear_sum_assignment(mat)
    matched={int(r):components[int(c)] for r,c in zip(ri,ci)}
    if len(matched)!=n:return {'valid':False,'reason':'assignment incomplete'}
    shape_errors=[sum(abs(math.log(matched[i]['size'][k]/refs[i]['size'][k])) for k in range(3)) for i in range(n)]
    if max(shape_errors)>.25:return {'valid':False,'reason':'shape correspondence outside pilot tolerance'}
    left,right=matched[0],matched[1]; rung_ids=list(range(2,n))
    gaps=[[box_gap(matched[i],left),box_gap(matched[i],right)] for i in rung_ids]
    tolerance=oracle.get('contact_tolerance_m',.012)
    connected=sum(g<=tolerance for pair in gaps for g in pair)
    target=oracle['target_rung_index']; target_gaps=gaps[target-2]
    gap=sum(target_gaps)/2
    # Every rung remains a separate thin member and ordered vertically. This is
    # a real bounds measurement, not a rung-count-only score.
    rungs=sorted([matched[i] for i in rung_ids],key=lambda r:r['center'][2])
    clearances=[rungs[i+1]['world_min'][2]-rungs[i]['world_max'][2] for i in range(len(rungs)-1)]
    plane=1-axis
    plane_center=(left['center'][plane]+right['center'][plane])/2
    return {'valid':True,'score':-gap,'target_mean_contact_gap_m':gap,
            'target_endpoint_contact_gaps_m':target_gaps,
            'connected_edges':connected,'expected_edges':2*len(rung_ids),
            'connection_fraction':connected/(2*len(rung_ids)),
            'target_plane_offset_m':abs(matched[target]['center'][plane]-plane_center),
            'minimum_open_gap_m':min(clearances) if clearances else None,
            'rung_count':len(rung_ids),'shape_log_error_max':max(shape_errors),
            'assignment':'anonymous_component_center_size_global_one_to_one',
            'target_world_bounds':[matched[target]['world_min'],matched[target]['world_max']]}
