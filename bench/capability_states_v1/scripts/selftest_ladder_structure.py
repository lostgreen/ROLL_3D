"""Metric contract regression only. Synthetic tests are NOT Bench evidence."""
import copy,random
from eval_ladder_structure import score

def component(c,s):return {'center':c,'size':s,'world_min':[c[k]-s[k]/2 for k in range(3)],'world_max':[c[k]+s[k]/2 for k in range(3)]}
rails=[component([x,0,1],[.06,.06,2]) for x in [0,.4]]
rungs=[component([.2,0,z],[.46,.06,.05]) for z in [.3,.65,1,1.35,1.7]]
baseline=rails+rungs;oracle={'components':baseline,'width_axis':0,'target_rung_index':4,'contact_tolerance_m':.012}
values=[]
for shift in [0,.15,.3]:
    p=copy.deepcopy(baseline);p[4]=component([.2,shift,1],[.46,.06,.05]);r=score(p,oracle);values.append(r['score'])
    shuffled=copy.deepcopy(p);random.Random(7).shuffle(shuffled)
    for i,row in enumerate(shuffled):row['name']='UnrelatedName'+str(i)
    assert score(shuffled,oracle)==r,'permutation/name changed score'
    assert r['minimum_open_gap_m']>.2 and r['shape_log_error_max']==0
assert values[0]>values[1]>values[2]
assert not score(baseline[:4],oracle)['valid']
board=copy.deepcopy(baseline);board[4]=component([.2,0,1],[.46,.06,1]);assert not score(board,oracle)['valid']
print('PASS: contact ordering, anonymous permutation/rename, open gaps, missing-member and solid-board rejection; synthetic only')
