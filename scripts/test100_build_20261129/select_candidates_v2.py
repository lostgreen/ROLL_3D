#!/usr/bin/env python3
"""V2 CPU selection plus a small, explicit asset pilot manifest."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

from select_candidates import Build, dump, read_rows, rows, LEVELS


def assign(pool, slots, cost, constraints):
    # One binary variable for each bucket/candidate choice; exact grouping,
    # level quotas and caps are solved together rather than greedily.
    a=[];lo=[];hi=[]
    for indices,lower,upper in constraints:
        row=np.zeros(len(slots));row[indices]=1;a.append(row);lo.append(lower);hi.append(upper)
    result=milp(np.asarray(cost),integrality=np.ones(len(slots)),bounds=Bounds(0,1),
        constraints=LinearConstraint(csr_matrix(np.asarray(a)),lo,hi),options={'time_limit':45})
    if result.x is None:raise ValueError('candidate assignment infeasible: '+result.message[:100])
    return [slots[i] for i,v in enumerate(result.x) if v>0.5]


class V2(Build):
    def __init__(self,source,out,baseline):
        self.baseline=baseline
        out.mkdir(parents=True,exist_ok=True)
        for name in ['seed','metadata']:
            if not (out/name).exists():(out/name).symlink_to(baseline/name,target_is_directory=True)
        super().__init__(source,out)

    def front(self):
        old=list(read_rows(self.baseline/'front_test537_proxy_features.jsonl'))
        geometry={x['room_id']:x for x in read_rows(self.baseline/'complexity_statistics/front_test537_floor_features.jsonl')}
        pool=[]
        for x in old:
            n=x['object_count'];d='L1' if 3<=n<=5 else ('L2' if 6<=n<=10 else ('L3' if 11<=n<=18 else None))
            if not d:continue
            x=dict(x);x.update(proxy_difficulty=d,topology_tag='non_convex' if geometry[x['room_id']]['concavity_deficit']>0.1 else 'rect',
                topology_method='floor_area_deficit_gt_10pct_proxy',topology_area_deficit=geometry[x['room_id']]['concavity_deficit'])
            pool.append(x)
        buckets=['indoor_3dfront_cutaway','indoor_3dfront_natural'];slots=[(b,i) for b in buckets for i in range(len(pool))]
        constraints=[]
        for house in {x['house_id'] for x in pool}:
            constraints.append(([j for j,(b,i) in enumerate(slots) if pool[i]['house_id']==house],0,1))
        # Duplicate coordinate arrays cannot appear in either camera bucket.
        for key in {x['source_coordinate_array_hash'] for x in pool}:
            constraints.append(([j for j,(b,i) in enumerate(slots) if pool[i]['source_coordinate_array_hash']==key],0,1))
        for b in buckets:
            for d,count in self.quota(b).items():constraints.append(([j for j,(bb,i) in enumerate(slots) if b==bb and pool[i]['proxy_difficulty']==d],count,count))
            constraints.append(([j for j,(bb,i) in enumerate(slots) if b==bb and pool[i]['room_type']=='bedroom'],0,8))
            for typ in ['bedroom','livingroom','diningroom','living_dining']:
                constraints.append(([j for j,(bb,i) in enumerate(slots) if b==bb and pool[i]['room_type']==typ],1,6))
        topology_constraints=[]
        for b in buckets:
            for d in ['L2','L3']:
                count=self.quota(b)[d];topology_constraints.append(([j for j,(bb,i) in enumerate(slots) if bb==b and pool[i]['proxy_difficulty']==d and pool[i]['topology_tag']=='non_convex'],np.ceil(.3*count),np.floor(.5*count)))
        costs=[int(self.stable(b+pool[i]['source_id'])[:8],16)/2**32 for b,i in slots]
        try:
            picked=assign(pool,slots,costs,constraints+topology_constraints);topology_mode='30to50pct_each_L2_L3_satisfied'
        except ValueError:
            picked=assign(pool,slots,costs,constraints);topology_mode='soft_target_infeasible_with_hard_constraints; recorded_actual'
        result={b:[] for b in buckets}
        for b,i in picked:result[b].append(pool[i])
        for b,selected in result.items():
            self.details[b]=dict(selected=len(selected),shortfall=18-len(selected),
                selected_by_proxy=dict(Counter(x['proxy_difficulty'] for x in selected)),
                room_types=dict(Counter(x['room_type'] for x in selected)),bedroom_fraction=sum(x['room_type']=='bedroom' for x in selected)/len(selected),
                topology_balance=topology_mode,topology_cross={d:dict(Counter(x['topology_tag'] for x in selected if x['proxy_difficulty']==d)) for d in LEVELS})
            self.candidates.extend(self.make(b,**x,camera_mode='cutaway_2views' if b.endswith('cutaway') else 'eye_level_1.5m_non_cutaway_2views',camera_verified=False) for x in selected)
        return result

    def hssd(self):
        scene={x['id']:x for x in read_rows(self.source/'indexes/hssd_scenes.jsonl')}
        cfg=self.policy['buckets']['indoor_hssd_ood'];allow=cfg['filters']['indoor_room_type_allowlist'];pool=[];reject=Counter()
        for x in read_rows(self.source/'indexes/hssd_regions.jsonl'):
            n=x['object_origin_count_proxy'];size=scene[x['house_id']]['scene_glb_bytes']
            if x['room_type'] not in allow:reject['room_type_not_allowed']+=1;continue
            if not size or size>350000000:reject['house_glb_over_350MB']+=1;continue
            d='L1' if 5<=n<=12 else ('L2' if 13<=n<=25 else ('L3' if 26<=n<=60 else None))
            if d is None:reject['object_count_outside_5to60']+=1;continue
            pool.append(dict(source_id=x['id'],proxy_difficulty=d,isolation_key='hssd:house:'+x['house_id'],source='HSSD',house_id=x['house_id'],
                room_type=x['room_type'],region_id=x['id'],object_origin_count_proxy=n,
                expected_downloads=[dict(repo='hssd/hssd-scenes',revision=self.module.PINS['hssd/hssd-scenes'],path='scenes/'+x['house_id']+'.glb',bytes=size)],
                expected_download_bytes=size,mesh_validation_pending=True))
        slots=[('',i) for i in range(len(pool))];constraints=[]
        for house in {x['house_id'] for x in pool}:constraints.append(([i for i,x in enumerate(pool) if x['house_id']==house],0,1))
        for d,count in self.quota('indoor_hssd_ood').items():constraints.append(([i for i,x in enumerate(pool) if x['proxy_difficulty']==d],count,count))
        costs=[x['expected_download_bytes']/1e6+int(self.stable(x['source_id'])[:8],16)/2**32 for x in pool]
        picked=assign(pool,slots,costs,constraints);chosen=[pool[i] for b,i in picked];total=sum(x['expected_download_bytes'] for x in chosen)
        assert total<=8500000000
        self.details['indoor_hssd_ood']=dict(selected=len(chosen),shortfall=26-len(chosen),selected_by_proxy=dict(Counter(x['proxy_difficulty'] for x in chosen)),
            room_types=dict(Counter(x['room_type'] for x in chosen)),unique_eligible_houses=len({x['house_id'] for x in pool}),eligible_regions=len(pool),
            rejected_regions=dict(reject),download_bytes=total,house_size_cap_mb=350,bin_61_80='excluded_outside_requested_ranges')
        self.candidates.extend(self.make('indoor_hssd_ood',**x) for x in chosen)
        return chosen

    def code(self):
        old=json.loads((self.baseline/'test100_candidates_manifest.json').read_text())
        chosen=[dict(x) for x in old['candidates'] if x['bucket']=='object_3dcodedata']
        for x in chosen:x.update(split_type='unseen_seed',evaluation_relation='unseen_seed_same_generator')
        self.candidates.extend(chosen);self.details['object_3dcodedata']=dict(selected=len(chosen),shortfall=21-len(chosen),
            selected_by_proxy=dict(Counter(x['proxy_difficulty'] for x in chosen)),selected_seed_grade_pending=True)
        shutil.copyfile(self.baseline/'official_3dcodebench_generator_seed_list.json',self.out/'official_3dcodebench_generator_seed_list.json')

    def run(self):
        front=self.front();hssd=self.hssd();self.code();self.oxl();self.edits(front,hssd)
        self.audit()
        original=json.loads((self.out/'test100_candidates_manifest.json').read_text());original['requested_candidate_total']=147;original['version']='v2'
        for x in original['candidates']:
            if x['bucket']=='object_objaverse_xl':x['difficulty']='pending_mesh_audit'
        dump(self.out/'test100_candidates_v2.json',original)
        budget=json.loads((self.out/'download_budget_report.json').read_text())
        # Full 147-candidate inventory is bounded separately from the small authorized pilot.
        budget['hard_download_budget_bytes']=12000000000
        budget['within_12gb_asset_budget']=budget['unique_known_asset_bytes']<=12000000000
        dump(self.out/'download_budget_report.json',budget)
        # Probe official source access, reading one byte only.
        first=min([x for x in self.candidates if x['bucket']=='indoor_hssd_ood'],key=lambda x:x['expected_download_bytes'])
        f=first['expected_downloads'][0];url=f'https://huggingface.co/datasets/{f["repo"]}/resolve/{f["revision"]}/{f["path"]}'
        with self.http.session().get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=(15,30)) as response:
            response.raise_for_status();probe=dict(status=response.status_code,access_ok=response.status_code in (200,206),read_bytes=len(next(response.iter_content(1))),credential_used=False)
        dump(self.out/'hssd_permission_probe.json',probe)
        pilot=[]
        h=[x for x in self.candidates if x['bucket']=='indoor_hssd_ood']
        for d in ['L1','L3']:
            a=[x for x in h if x['proxy_difficulty']==d]
            if a:pilot.append(min(a,key=lambda x:x['expected_download_bytes']))
        c=[x for x in self.candidates if x['bucket']=='object_3dcodedata']
        for d in LEVELS:pilot.append(min([x for x in c if x['proxy_difficulty']==d],key=lambda x:x['expected_download_bytes']))
        o=[x for x in self.candidates if x['bucket']=='object_objaverse_xl']
        for cat in sorted({x['category'] for x in o}):
            a=sorted([x for x in o if x['category']==cat],key=lambda x:x['expected_download_bytes']);pilot.append(a[len(a)//2])
        total=sum(x['expected_download_bytes'] for x in pilot)
        assert total<=1500000000 and probe['access_ok']
        dump(self.out/'pilot_manifest.json',dict(version='v2',cases=pilot,case_count=len(pilot),expected_asset_bytes=total,hard_download_cap_bytes=1500000000,
            scope='authorized_small_pilot_only',full_batch_started=False,final_test_frozen=False))
        # V2 independent hard checks.
        summary=dict(candidates=len(self.candidates),shortfalls={k:v['shortfall'] for k,v in self.details.items()},
            expected_asset_gb=budget['unique_known_asset_bytes']/1e9,within_12gb=budget['within_12gb_asset_budget'],
            hssd_access=probe,hssd_eligible_houses=self.details['indoor_hssd_ood']['unique_eligible_houses'],
            hssd_gb=self.details['indoor_hssd_ood']['download_bytes']/1e9,pilot_cases=len(pilot),pilot_asset_mb=total/1e6,
            front={b:self.details[b] for b in front},frozen=False)
        assert all(x==0 for x in summary['shortfalls'].values()) and summary['within_12gb']
        dump(self.out/'v2_summary.json',summary);print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    a=p.parse_args();V2(a.source,a.out,a.baseline).run()
