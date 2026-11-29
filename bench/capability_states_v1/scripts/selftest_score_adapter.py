"""Local matching regression, no Blender dependency; not rendered evidence."""
import ast,collections,copy,math
from pathlib import Path
import numpy as np
from eval_local_geometry import linear_sum_assignment
tree=ast.parse((Path(__file__).parent/'score_adapter.py').read_text())
selected=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in ['select_baseline','align_local']]
exec(compile(ast.Module(body=selected,type_ignores=[]),'score_adapter_matching','exec'))
def row(x,key):return {'center':[x,0,0],'size':[1,1,5],'world_geometry_hash':key}
base=[row(-4,'left'),row(0,'target'),row(4,'right')]
pred=[row(4,'right'),row(-.6,'changed_target'),row(-4,'left')]
mapping,flags=align_local(base,pred,[1],2)
assert not flags['unscorable'] and flags['non_target_damage']==0 and flags['extra_components']==0
assert mapping[1]['center'][0]==-.6
_,flags=align_local(base,[row(-4,'left'),row(4,'right')],[1],2)
assert flags['missing']==1 and flags['unscorable'] # cannot borrow another intact pillar
_,flags=align_local(base,[row(-3,'changed_left'),row(0,'target'),row(4,'right')],[1],2)
assert flags['non_target_damage']==1 and flags['extra_components']==1
_,flags=align_local(base,[row(-4,'left'),row(-.6,'new1'),row(.6,'new2'),row(4,'right')],[1],2)
assert flags['unscorable'] and 'ambiguous' in flags['reason']
bad=copy.deepcopy(pred);bad[1]['size']=[4,4,4]
_,flags=align_local(base,bad,[1],2)
assert flags['unscorable']
selected,error=select_baseline(base,[base[1]]);assert selected==[1] and error is None
print('PASS: anonymous permutation, no borrowing unchanged pillar, missing target, collateral damage, ambiguity, shape rewrite; synthetic only')
