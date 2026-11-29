"""Offline scorer tests; live Blender representation check runs in FBv3 builder."""
import copy,json
from eval_feedback_geometry import score

def main():
    objects=[{'center':[0,0,1],'size':[.06,.06,2],'world_geometry_hash':'post_A'}, {'center':[2,0,1],'size':[.06,.06,2],'world_geometry_hash':'post_B'},{'center':[1,3,.5],'size':[1,2,1],'world_geometry_hash':'cabinet'}]
    oracle={'target_index':0,'objects':objects,'initial_position_error_m':.25}
    scores=[]
    for displacement in [0,.25,.5]:
        prediction=copy.deepcopy(objects);prediction[0]['center'][0]+=displacement
        if displacement:prediction[0]['world_geometry_hash']='moved_A'
        r=score(prediction,oracle);assert r['non_target_changed']==0;assert r['target_found'];scores.append(r['score'])
        prediction.reverse();assert score(prediction,oracle)==r
        for p in prediction:p['name']='arbitrary_rename'
        assert score(prediction,oracle)==r
    assert scores[0]>scores[1]>scores[2]
    prediction=copy.deepcopy(objects);prediction[1]['world_geometry_hash']='changed_B';prediction[1]['center'][1]+=.3
    assert score(prediction,oracle)['non_target_changed']==1
    assert not score([],oracle)['target_found']
    print(json.dumps({'passed':True,'checks':['anonymous_correspondence','permutation_and_rename_invariance','actual_center_error','non_target_change_detection','empty_rejection'],'blender_mesh_baking':'tested separately by FBv3 builder, not claimed by this synthetic test'}))

if __name__=='__main__':main()
