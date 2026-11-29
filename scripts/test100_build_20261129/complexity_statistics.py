#!/usr/bin/env python3
"""Aggregate existing metadata for planning. No asset, model or rendering calls."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def load_rows(path):
    with path.open() as f:
        return [json.loads(x) for x in f]


def quantiles(values):
    if not values:return {'n':0}
    a=np.asarray(values,dtype=float)
    assert np.isfinite(a).all()
    return dict(n=len(a),minimum=float(a.min()),p10=float(np.percentile(a,10)),
        p25=float(np.percentile(a,25)),median=float(np.median(a)),p75=float(np.percentile(a,75)),
        p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),maximum=float(a.max()))


def bins(values,edges):
    result={}
    for lo,hi in zip(edges,edges[1:]):
        result[f'[{lo},{hi})']=sum(lo<=x<hi for x in values)
    return result


def floors(features):
    from scipy.spatial import ConvexHull
    result=[];errors=Counter()
    for row in features:
        try:
            with np.load(row['boxes_path'],allow_pickle=False) as z:
                v=z['floor_plan_vertices'][:,[0,2]];faces=z['floor_plan_faces'].astype(int)
                a=v[faces[:,1]]-v[faces[:,0]];b=v[faces[:,2]]-v[faces[:,0]]
                area=float(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2)
                hull=float(ConvexHull(v).volume)
                ratio=area/hull
                assert np.isfinite(ratio) and ratio>0
                result.append(dict(room_id=row['room_id'],house_id=row['house_id'],objects=row['object_count'],
                    room_type=row['room_type'],floor_area_m2=area,convex_hull_area_m2=hull,
                    area_ratio=ratio,concavity_deficit=max(0.0,1-ratio)))
        except (ValueError,KeyError,AssertionError,IndexError) as e:errors[type(e).__name__]+=1
    return result,dict(errors)


def hssd_level(x):
    n=x['object_origin_count_proxy']
    return 'L3' if x['concave_polygon'] or n>=25 else ('L1' if n<=12 else 'L2')


def main(source,stage):
    index=source/'indexes';out=stage/'complexity_statistics';out.mkdir(parents=True,exist_ok=True)
    frozen={}
    for path in ['existing_3dfront_train.jsonl','reserved_3dfront_dev_test.jsonl']:
        for x in load_rows(index/path):frozen[x['room_id']]=x
    with (stage/'seed/rooms_four_classes.csv').open() as f:catalog=list(csv.DictReader(f))
    front={}
    for split in ['train','dev','test']:
        selected=[x for x in catalog if frozen[x['room_id']]['split']==split];n=[int(x['object_count']) for x in selected]
        front[split]=dict(rooms=len(selected),houses=len({x['house_id'] for x in selected}),
            object_count_quantiles=quantiles(n),object_count_histogram=bins(n,[0,5,8,11,15,21,31,10000]),
            room_types=dict(Counter(x['review_room_class'] for x in selected)))
    features=load_rows(stage/'front_test537_proxy_features.jsonl');floor,errors=floors(features)
    thresholds=[]
    for eps in [0.01,0.02,0.05,0.10,0.20]:
        grouped=defaultdict(list)
        for x in floor:
            d='L3' if x['concavity_deficit']>eps or x['objects']>=21 else ('L2' if x['objects']>=11 else 'L1')
            grouped[d].append(x)
        thresholds.append(dict(concavity_deficit_threshold=eps,
            room_counts={d:len(grouped[d]) for d in ['L1','L2','L3']},
            unique_houses_by_level={d:len({x['house_id'] for x in grouped[d]}) for d in ['L1','L2','L3']}))
    front['test_geometry']=dict(checked_rooms=len(floor),errors=errors,
        floor_area_quantiles=quantiles([x['floor_area_m2'] for x in floor]),
        concavity_deficit_quantiles=quantiles([x['concavity_deficit'] for x in floor]),
        invalid_ratio_gt_1_02=sum(x['area_ratio']>1.02 for x in floor),threshold_sensitivity=thresholds,
        note='Triangle-area/convex-hull deficit is a topology proxy; a small recess can trigger L3. No visual complexity label.')
    front['test_room_type_cross']={typ:dict(rooms=len(a),objects=quantiles([x['objects'] for x in a]),
        concave_at_2pct=sum(x['concavity_deficit']>0.02 for x in a))
        for typ in sorted({x['room_type'] for x in floor}) if (a:=[x for x in floor if x['room_type']==typ])}
    scenes=load_rows(index/'hssd_scenes.jsonl');regions=load_rows(index/'hssd_regions.jsonl')
    non_sparse=[x for x in regions if x['object_origin_count_proxy']>=5]
    size={x['id']:x['scene_glb_bytes'] for x in scenes};caps=[]
    for cap in [180,200,220,250,300,320,350,400,500,1000]:
        a=[x for x in non_sparse if size.get(x['house_id']) and size[x['house_id']]<=cap*10**6]
        houseids={x['house_id'] for x in a}
        caps.append(dict(cap_mb=cap,unique_houses=len(houseids),regions=len(a),
            room_counts_by_level=dict(Counter(hssd_level(x) for x in a)),
            houses_by_level={d:len({x['house_id'] for x in a if hssd_level(x)==d}) for d in ['L1','L2','L3']},
            smallest_28_house_bytes=sum(sorted(size[h] for h in houseids)[:28]) if len(houseids)>=28 else None))
    valid_houses={x['house_id'] for x in non_sparse}
    ordered=sorted(size[h] for h in valid_houses if size.get(h))
    hssd=dict(scenes=len(scenes),regions=len(regions),non_sparse_regions=len(non_sparse),
        sparse_regions=len(regions)-len(non_sparse),zero_origin_regions=sum(x['object_origin_count_proxy']==0 for x in regions),
        object_origin_count_quantiles_all=quantiles([x['object_origin_count_proxy'] for x in regions]),
        object_origin_count_quantiles_nonsparse=quantiles([x['object_origin_count_proxy'] for x in non_sparse]),
        object_histogram=bins([x['object_origin_count_proxy'] for x in regions],[0,1,5,13,25,46,101,100000]),
        scene_glb_mb_quantiles=quantiles([x/1e6 for x in size.values() if x]),
        minimum_cap_for_20_houses_mb=ordered[19]/1e6,minimum_cap_for_28_houses_mb=ordered[27]/1e6,
        size_cap_sensitivity=caps,room_types_all=dict(Counter(x['room_type'] for x in regions)),
        concave_nonsparse=sum(x['concave_polygon'] for x in non_sparse),
        note='Counts use object origins in semantic-region polygons, not true mesh centers; scene sizes cover whole-house GLB.')
    metrics=load_rows(index/'3dcodedata_representative_code_metrics.jsonl')
    full=[x for x in metrics if not x['id'].endswith('_geo')];geo=[x for x in metrics if x['id'].endswith('_geo')]
    bands=lambda a:dict(Counter('L1' if x['loc_nonblank_noncomment']<=250 else ('L2' if x['loc_nonblank_noncomment']<=600 else 'L3') for x in a))
    code=dict(families=len(geo),indexed_instances=12720,measured_seed_per_family=1,
        full_script_loc_quantiles=quantiles([x['loc_nonblank_noncomment'] for x in full]),
        geo_script_loc_quantiles=quantiles([x['loc_nonblank_noncomment'] for x in geo]),
        full_proxy_bands=bands(full),geo_proxy_bands=bands(geo),
        geo_loc_histogram=bins([x['loc_nonblank_noncomment'] for x in geo],[0,151,251,401,601,1001,2001,100000]),
        parse_errors=sum(x['parse_error'] is not None for x in metrics),
        shortest_geo=sorted([dict(generator=x['id'][:-4],loc=x['loc_nonblank_noncomment']) for x in geo],key=lambda x:x['loc'])[:5],
        longest_geo=sorted([dict(generator=x['id'][:-4],loc=x['loc_nonblank_noncomment']) for x in geo],key=lambda x:-x['loc'])[:5],
        note='All measurements are seed000 text. No distribution over all 12,720 instances or true mesh complexity is claimed.')
    licenses=Counter();metakeys=Counter();lvis_candidates=Counter()
    with (index/'objaverse_candidates.jsonl').open() as f:
        for line in f:
            x=json.loads(line);licenses[x['license']]+=1;meta=x['metadata'];meta=json.loads(meta) if isinstance(meta,str) else (meta or {})
            metakeys['empty' if not meta else 'title_present' if 'title' in meta else 'other']+=1
    manifest=json.loads((stage/'test100_candidates_manifest.json').read_text());ox=[x for x in manifest['candidates'] if x['bucket']=='object_objaverse_xl']
    summary=json.loads((stage/'stage1_summary.json').read_text())
    oxl=dict(indexed_objects=sum(licenses.values()),license_counts=dict(licenses),metadata_coverage=dict(metakeys),
        selected_candidate_count=len(ox),category_counts=dict(Counter(x['category'] for x in ox)),
        selected_asset_mb_quantiles=quantiles([x['file_size_bytes']/1e6 for x in ox]),
        selected_difficulty_known=0,global_face_counts_available=False,global_component_counts_available=False,
        selection_diagnostics=summary['bucket_summary']['object_objaverse_xl'],
        note='Selected sizes describe a deliberately filtered LVIS sample, not the 798k-object pool. Difficulty remains unknown.')
    assert front['test']['rooms']==537 and sum(front['test_geometry']['threshold_sensitivity'][1]['room_counts'].values())==537
    assert sum(code['geo_proxy_bands'].values())==212 and sum(licenses.values())==798438
    report=dict(purpose='complexity_statistics_for_replanning_not_final_task_freeze',front=front,hssd=hssd,codedata=code,objaverse=oxl,
        provisional_selection=summary['bucket_summary'],budget=summary['budget'],assets_downloaded=0,
        no_new_task_construction=True,input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
            source/'index_catalog.json',stage/'selection_policy.json',stage/'seed/rooms_four_classes.csv']})
    (out/'complexity_statistics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    with (out/'front_test537_floor_features.jsonl').open('w') as f:
        for x in floor:f.write(json.dumps(x)+'\n')
    compact=dict(front_test_objects=front['test']['object_count_quantiles'],front_2pct=thresholds[1],
        front_5pct=thresholds[2],front_10pct=thresholds[3],hssd_scenes=hssd['scenes'],hssd_regions=hssd['regions'],
        hssd_nonsparse=hssd['non_sparse_regions'],hssd_objects_nonsparse=hssd['object_origin_count_quantiles_nonsparse'],
        hssd_scene_mb=hssd['scene_glb_mb_quantiles'],hssd_cap_20=hssd['minimum_cap_for_20_houses_mb'],hssd_cap_28=hssd['minimum_cap_for_28_houses_mb'],
        hssd_caps=[x for x in caps if x['cap_mb'] in [180,300,320,350]],
        codedata_geo_loc=code['geo_script_loc_quantiles'],codedata_geo_bands=code['geo_proxy_bands'],
        oxl_pool=sum(licenses.values()),oxl_metadata=oxl['metadata_coverage'],oxl_selected=len(ox),oxl_selected_mb=oxl['selected_asset_mb_quantiles'],
        budget=summary['budget'])
    (out/'compact_summary.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(compact,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--stage',type=Path,required=True)
    a=p.parse_args();main(a.source,a.stage)
