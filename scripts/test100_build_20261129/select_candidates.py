#!/usr/bin/env python3
"""Stage 1 only: deterministic candidates, honest unknowns, no 3D asset downloads."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np

LEVELS = ('L1','L2','L3')
OXL_V1 = '556637099bf4fa79ea7b239d0d9c328b8a2e9ac8'
CATEGORY_TERMS = {
    'product_electronics': ['camera','camera_lens','cellular_telephone','computer_keyboard','earphone',
        'laptop_computer','microphone','microwave_oven','printer','radio_receiver','router_(computer_equipment)',
        'speaker_(stero_equipment)','telephone','television_camera','television_set'],
    'machinery': ['motor','sewing_machine','tractor_(farm_equipment)','forklift','vending_machine'],
    'tools': ['drill','hammer','handsaw','pliers','screwdriver','shovel','tape_measure','wrench'],
    'vehicles': ['airplane','bicycle','boat','bus_(vehicle)','car_(automobile)','garbage_truck',
        'motorcycle','pickup_truck','school_bus','tow_truck','trailer_truck','truck'],
    'architecture_parts': ['cornice','doorknob','fireplace','knocker_(on_a_door)'],
}


def read_rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def rows(p, seq):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('w') as f:
        for x in seq:
            f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n')


class Build:
    def __init__(self, source, out):
        self.source, self.out = source, out
        self.policy = json.loads((out/'selection_policy.json').read_text())
        self.seed = self.policy['random_seed']
        self.candidates, self.details, self.remote_files = [], {}, {}
        self.out.mkdir(parents=True,exist_ok=True)
        spec=importlib.util.spec_from_file_location('metadata_prep',source/'prepare_indexes.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.module = module
        self.http = module.Prep(out/'metadata_work',64*1024*1024)

    def stable(self, text):
        return hashlib.sha256((str(self.seed)+'|'+str(text)).encode()).hexdigest()

    def quota(self, bucket):
        cfg=self.policy['buckets'][bucket];target=cfg['candidate_pool_count'];q=cfg['difficulty_quota']
        a={k:int(target*q[k]/sum(q.values())) for k in LEVELS}
        for k in sorted(LEVELS,key=lambda k:(-(target*q[k]/sum(q.values())-a[k]),k))[:target-sum(a.values())]:a[k]+=1
        return a

    def choose(self, bucket, pool, used=None, key='isolation_key'):
        used=used if used is not None else set();chosen=[];q=self.quota(bucket);counts=Counter();classes=Counter()
        for difficulty in sorted(LEVELS,key=lambda d:sum(x['proxy_difficulty']==d for x in pool)):
            options=[x for x in pool if x['proxy_difficulty']==difficulty]
            while counts[difficulty]<q[difficulty]:
                options=[x for x in options if x[key] not in used]
                if not options:break
                x=min(options,key=lambda x:(classes[x.get('room_type','unknown')],self.stable(x['source_id'])))
                chosen.append(x);used.add(x[key]);counts[difficulty]+=1;classes[x.get('room_type','unknown')]+=1
        self.details[bucket]=dict(requested_candidates=sum(q.values()),candidate_proxy_quota=q,
            available_by_proxy=dict(Counter(x['proxy_difficulty'] for x in pool)),selected_by_proxy=dict(counts),
            selected=len(chosen),shortfall=sum(q.values())-len(chosen),room_types=dict(classes))
        return chosen

    def make(self,bucket,source_id,proxy_difficulty,isolation_key,**kw):
        return dict(candidate_id=bucket+'__'+hashlib.sha256(source_id.encode()).hexdigest()[:12],
            bucket=bucket,source_id=source_id,proxy_difficulty=proxy_difficulty,verified_difficulty=None,
            isolation_key=isolation_key,stage='metadata_candidate_not_frozen_task',**kw)

    def front(self):
        with (self.out/'seed/rooms_four_classes.csv').open() as f:catalog={x['room_id']:x for x in csv.DictReader(f)}
        frozen=list(read_rows(self.source/'indexes/reserved_3dfront_dev_test.jsonl'))
        test=[x for x in frozen if x['split']=='test'];pool=[];failures=[]
        for x in test:
            original=catalog[x['room_id']];n=int(original['object_count']);p=Path(original['boxes_path'])
            concave=None;method='unknown'
            if p.exists():
                try:
                    with np.load(p,allow_pickle=False) as z:
                        v=z['floor_plan_vertices'][:,[0,2]];faces=z['floor_plan_faces'].astype(int)
                        a=v[faces[:,1]]-v[faces[:,0]];b=v[faces[:,2]]-v[faces[:,0]]
                        area=float(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).sum()/2)
                        from scipy.spatial import ConvexHull
                        hull=float(ConvexHull(v).volume)
                        concave=bool(area<hull*0.98);method='floor_triangle_area_vs_convex_hull_area_2pct_proxy'
                except (KeyError,ValueError,IndexError) as e:failures.append({'room_id':x['room_id'],'error':type(e).__name__})
            d='L3' if concave or n>=21 else ('L2' if n>=11 else ('L1' if concave is False else None))
            if d is None:continue
            pool.append(dict(source_id=x['room_id'],proxy_difficulty=d,isolation_key='3dfront:house:'+x['house_id'],
                source='3D-FRONT',room_id=x['room_id'],house_id=x['house_id'],source_coordinate_array_hash=x['source_coordinate_array_hash'],
                split_component=x['split_component'],split='test',room_type=x['review_room_class'],object_count=n,
                concave_wall_proxy=concave,concavity_method=method,boxes_path=str(p),
                expected_downloads=[],expected_download_bytes=0,source_assets_status='existing_local_source_dependency_check_pending'))
        used=set()
        # Reserve scarce L3 houses for both camera buckets before balancing their remaining room types.
        picked={b:[] for b in ['indoor_3dfront_cutaway','indoor_3dfront_natural']}
        for d in sorted(LEVELS,key=lambda k:len({x['house_id'] for x in pool if x['proxy_difficulty']==k})):
            for b in picked:
                q=self.quota(b)[d];counts=Counter(x['room_type'] for x in picked[b])
                opts=[x for x in pool if x['proxy_difficulty']==d]
                for _ in range(q):
                    opts=[x for x in opts if x['isolation_key'] not in used]
                    if not opts:break
                    x=min(opts,key=lambda x:(counts[x['room_type']],self.stable(b+x['source_id'])))
                    picked[b].append(x);used.add(x['isolation_key']);counts[x['room_type']]+=1
        for b,selected in picked.items():
            self.details[b]=dict(requested_candidates=self.policy['buckets'][b]['candidate_pool_count'],
                candidate_proxy_quota=self.quota(b),available_by_proxy=dict(Counter(x['proxy_difficulty'] for x in pool)),
                selected_by_proxy=dict(Counter(x['proxy_difficulty'] for x in selected)),selected=len(selected),
                shortfall=self.policy['buckets'][b]['candidate_pool_count']-len(selected),
                room_types=dict(Counter(x['room_type'] for x in selected)),geometry_unreadable=len(failures))
            for x in selected:
                self.candidates.append(self.make(b,**x,camera_mode='cutaway_2views' if b.endswith('cutaway') else 'eye_level_1.5m_non_cutaway_2views',
                    camera_verified=False))
        rows(self.out/'front_test537_proxy_features.jsonl',pool)
        return picked

    def hssd(self):
        scene={x['id']:x for x in read_rows(self.source/'indexes/hssd_scenes.jsonl')};pool=[];rejected=Counter()
        for x in read_rows(self.source/'indexes/hssd_regions.jsonl'):
            size=scene[x['house_id']]['scene_glb_bytes'];n=x['object_origin_count_proxy']
            if n<5:rejected['sparse_lt_5']+=1;continue
            if not size or size>180*10**6:rejected['house_glb_over_180MB_or_unknown']+=1;continue
            d='L3' if x['concave_polygon'] or n>=25 else ('L1' if n<=12 else 'L2')
            house=x['house_id'];asset=f'scenes/{house}.glb'
            pool.append(dict(source_id=x['id'],proxy_difficulty=d,isolation_key='hssd:house:'+house,
                source='HSSD',house_id=house,room_type=x['room_type'],region_id=x['id'],
                object_origin_count_proxy=n,concave_polygon=x['concave_polygon'],
                expected_downloads=[{'repo':'hssd/hssd-scenes','revision':self.module.PINS['hssd/hssd-scenes'],
                    'path':asset,'bytes':size}],expected_download_bytes=size,mesh_validation_pending=True))
        chosen=self.choose('indoor_hssd_ood',pool)
        # Keep hard uniqueness/size rules; fill unused slots across proxy levels only in a separate reserve list.
        self.details['indoor_hssd_ood'].update(unique_eligible_houses=len({x['house_id'] for x in pool}),
            rejected_regions=dict(rejected),size_limit_mb=180,quota_relaxed=False)
        rows(self.out/'hssd_eligible_regions.jsonl',pool)
        caps=[]
        for cap in [180,250,300,350,400]:
            houses={x['id'] for x in scene.values() if x['scene_glb_bytes'] and x['scene_glb_bytes']<=cap*10**6}
            caps.append({'cap_mb':cap,'houses_with_non_sparse_regions':len({x['house_id'] for x in read_rows(self.source/'indexes/hssd_regions.jsonl') if x['house_id'] in houses and x['object_origin_count_proxy']>=5})})
        self.details['indoor_hssd_ood']['alternative_caps_advisory_only']=caps
        self.candidates.extend(self.make('indoor_hssd_ood',**x) for x in chosen)
        return chosen

    def code(self):
        bench=Path('/m2v_intern/xuboshen/benchmarks/3dcodefactory_eval/3DCodeBench/download_manifest.json')
        official=json.loads(bench.read_text());tuples=set()
        for x in official['files']:
            m=re.fullmatch(r'3DCodeBench/(.+)_seed(\d+)/.+\.py',x['path'])
            if m:tuples.add((m[1],int(m[2])))
        assert len(tuples)==212
        dump(self.out/'official_3dcodebench_generator_seed_list.json',dict(dataset_revision=official['dataset_revision'],
            manifest_sha256=hashlib.sha256(bench.read_bytes()).hexdigest(),pairs=[{'generator':g,'seed':s} for g,s in sorted(tuples)]))
        instances=list(read_rows(self.source/'indexes/3dcodedata_instances.jsonl'));pool=[]
        for x in instances:
            if x['seed']==0 or not 10<=x['seed']<=50 or (x['family'],x['seed']) in tuples:continue
            metric=x.get('family_seed0_geo_complexity_proxy') or {};loc=metric.get('loc_nonblank_noncomment')
            if loc is None:continue
            d='L1' if loc<=250 else ('L2' if loc<=600 else 'L3')
            pool.append(dict(source_id=x['id'],proxy_difficulty=d,isolation_key='3dcodedata:generator:'+x['family'],
                source='3DCodeData',generator=x['family'],seed=x['seed'],directory=x['directory'],
                representative_seed0_geo_loc=loc,selected_seed_loc=None,official_exact_generator_seed_overlap=False,
                same_generator_as_official_benchmark=any(g==x['family'] for g,s in tuples),
                difficulty_scope='seed0_family_proxy_pending_selected_seed_script',
                expected_downloads=[],expected_download_bytes=None))
        chosen=self.choose('object_3dcodedata',pool)
        def inventory(x):
            listing=self.http.tree('YipengGao/3DCodeBench',x['directory'],recursive=True)
            files=[r for r in listing if r['type']=='file' and (r['path'].endswith(('.py','.glb')) or
                (('/renders/' in r['path']) and r['path'].endswith(('.webp','.png','.jpg'))))]
            # Several mirrors expose duplicate GLB copies. Exact byte hash identifies the same asset once.
            unique={}
            for f in sorted(files,key=lambda r:(r['path'].count('/'),r['path'])):
                signature=((f.get('lfs') or {}).get('oid') or f.get('oid'),f['size'])
                unique.setdefault(signature,f)
            files=list(unique.values())
            x['expected_downloads']=[dict(repo='YipengGao/3DCodeBench',revision=self.module.PINS['YipengGao/3DCodeBench'],
                path=f['path'],bytes=f['size'],git_oid=f.get('oid'),lfs_sha256=(f.get('lfs') or {}).get('oid')) for f in files]
            x['expected_download_bytes']=sum(f['size'] for f in files)
            x['download_inventory_verified']=True
            return x
        with ThreadPoolExecutor(max_workers=6) as ex:
            chosen=list(ex.map(inventory,chosen))
        self.candidates.extend(self.make('object_3dcodedata',**x) for x in chosen)
        self.details['object_3dcodedata']['official_generator_seed_pairs_checked']=len(tuples)

    def small_gzip_metadata(self, name, cap):
        row=next(x for x in json.loads((self.out/'seed/objaverse_v1_root.json').read_text()) if x['path']==name)
        p=self.out/'metadata'/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            url=f'https://huggingface.co/datasets/allenai/objaverse/resolve/{OXL_V1}/{name}'
            if row['size']>cap:raise ValueError('metadata cap exceeded')
            data=self.http.content(url,row['size']);p.write_bytes(data)
        data=p.read_bytes();assert len(data)==row['size']
        expected=(row.get('lfs') or {}).get('oid') or row.get('oid')
        actual=hashlib.sha256(data).hexdigest() if row.get('lfs') else hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()
        assert expected==actual
        self.remote_files[name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),upstream_hash_verified=True,revision=OXL_V1)
        return json.loads(gzip.decompress(data))

    def oxl(self):
        lvis=self.small_gzip_metadata('lvis-annotations.json.gz',2*1024*1024)
        mapping=defaultdict(list)
        for category,terms in CATEGORY_TERMS.items():
            for label in terms:
                for uid in lvis.get(label,[]):mapping[uid].append((category,label))
        allowed={'Creative Commons - Attribution':'CC-BY','Creative Commons Zero v1.0 Universal':'CC0','Public Domain':'Public Domain'}
        blacklist=self.policy['buckets']['object_objaverse_xl']['filters']['exclude_keywords'];pools=defaultdict(list);stats=Counter()
        for x in read_rows(self.source/'indexes/objaverse_candidates.jsonl'):
            if x['license'] not in allowed:stats['license_excluded']+=1;continue
            uid=x['id'].rstrip('/').split('/')[-1]
            if uid not in mapping:continue
            meta=x['metadata'];meta=json.loads(meta) if isinstance(meta,str) else (meta or {})
            for cat,label in mapping[uid]:
                text=(meta.get('title','')+' '+label).lower()
                if any(re.search(r'\b'+re.escape(k)+r'\b',text) for k in blacklist):stats['observed_label_keyword_excluded']+=1;continue
                pools[cat].append((x,uid,label))
        chosen=[];used=set()
        for cat in CATEGORY_TERMS:
            opts=sorted(pools[cat],key=lambda t:self.stable(cat+t[1]))
            for x,uid,label in opts:
                if uid in used:continue
                used.add(uid);chosen.append((x,uid,label,cat))
                if sum(v[3]==cat for v in chosen)==30:break
        pathmap=self.small_gzip_metadata('object-paths.json.gz',24*1024*1024)
        candidates=[]
        for x,uid,label,cat in chosen:
            remote=pathmap.get(uid);remote='glbs/'+remote if remote and not remote.startswith('glbs/') else remote
            candidates.append(self.make('object_objaverse_xl',uid,None,'objaverse:uid:'+uid,
                source='Objaverse-XL',objaverse_uid=uid,source_identifier=x['id'],sha256=x['sha256'],
                category=cat,category_label=label,category_evidence='Objaverse-LVIS official UID crosswalk',
                license=allowed[x['license']],source_license=x['license'],keyword_filter_scope='available labels only; title/tags absent for Sketchfab',
                face_count=None,connected_components=None,file_size_bytes=None,
                expected_downloads=[dict(repo='allenai/objaverse',revision=OXL_V1,path=remote,bytes=None,sha256=x['sha256'])] if remote else [],
                expected_download_bytes=None,pending_checks=['exact_asset_bytes','faces','components','materials','title_tags_blacklist','render'],
                render_proxy_difficulty_unknown=True))
        # Resolve exact file metadata without downloading GLBs. paths-info is a read-only HF API.
        paths=[x['expected_downloads'][0]['path'] for x in candidates if x['expected_downloads']]
        response=self.http.session().post(f'https://huggingface.co/api/datasets/allenai/objaverse/paths-info/{OXL_V1}',
            json={'paths':paths,'expand':False},timeout=(15,40));response.raise_for_status()
        info={x['path']:x for x in response.json()}
        rejected=[];valid=[]
        for x in candidates:
            file=x['expected_downloads'][0] if x['expected_downloads'] else {};details=info.get(file.get('path'))
            if not details:
                rejected.append(dict(uid=x['objaverse_uid'],reason='asset_path_metadata_missing'));continue
            size=details['size'];file.update(bytes=size,lfs_sha256=(details.get('lfs') or {}).get('oid'))
            x.update(file_size_bytes=size,expected_download_bytes=size)
            if not 50000<=size<=25600000:
                rejected.append(dict(uid=x['objaverse_uid'],reason='size_filter',bytes=size));continue
            x['pending_checks'].remove('exact_asset_bytes');valid.append(x)
        # Replace oversized candidates from the same class before returning 30 UIDs.
        per_category=self.policy['buckets']['object_objaverse_xl']['candidate_pool_count']//len(CATEGORY_TERMS)
        valid=[x for cat in CATEGORY_TERMS for x in [v for v in valid if v['category']==cat][:per_category]]
        # No fabricated equal difficulty labels: true grading requires mesh inspection.
        self.candidates.extend(valid)
        target=self.policy['buckets']['object_objaverse_xl']['candidate_pool_count']
        self.details['object_objaverse_xl']=dict(requested_candidates=target,selected=len(valid),shortfall=target-len(valid),
            category_counts=dict(Counter(x['category'] for x in valid)),proxy_difficulty_unknown=len(valid),
            allowed_category_pools={k:len(v) for k,v in pools.items()},filters=dict(stats),rejections=rejected,
            requested_difficulty_quota=self.quota('object_objaverse_xl'),proxy_quota_not_claimed=True)

    def edits(self,front,hssd):
        f=[x for v in front.values() for x in v];f.sort(key=lambda x:self.stable(x['source_id']));h=sorted(hssd,key=lambda x:self.stable(x['source_id']))
        parents=[('3D-FRONT',x) for x in f[:12]]+[('HSSD',x) for x in h[:12]]
        # Exactly one edit candidate per parent. Missing eligible houses remain a visible deficit.
        q=self.quota('scene_local_edit');levels=[d for d in LEVELS for _ in range(q[d])]
        types=['placement','material','lighting','geometry'];selected=[]
        for i,(source,parent) in enumerate(parents):
            d=levels[i%len(levels)];edit=types[i%4];sid=parent['source_id']+':'+edit
            selected.append(self.make('scene_local_edit',sid,d,parent['isolation_key'],source=source,
                parent_source_id=parent['source_id'],house_id=parent['house_id'],parent_bucket='indoor_hssd_ood' if source=='HSSD' else 'indoor_3dfront',
                edit_type=edit,edit_complexity=self.policy['buckets']['scene_local_edit']['perturbation_rules'][d],
                difficulty_scope='planned_edit_recipe_only_not_verified',expected_downloads=parent['expected_downloads'],
                expected_download_bytes=parent['expected_download_bytes'],paired_with_parent_is_intentional=True,
                perturbation_constructed=False,psnr_checked=False,preservation_checked=False))
        self.candidates.extend(selected)
        self.details['scene_local_edit']=dict(requested_candidates=24,selected=len(selected),shortfall=24-len(selected),
            selected_by_proxy=dict(Counter(x['proxy_difficulty'] for x in selected)),
            parent_source_counts=dict(Counter(x['source'] for x in selected)),edit_types=dict(Counter(x['edit_type'] for x in selected)),
            verified_edits=0,final_10_front_10_hssd_not_yet_frozen=True)

    def audit(self):
        fronttrain=list(read_rows(self.source/'indexes/existing_3dfront_train.jsonl'))
        reserved=list(read_rows(self.source/'indexes/reserved_3dfront_dev_test.jsonl'))
        front_candidates=[x for x in self.candidates if x['bucket'].startswith('indoor_3dfront')]
        intersections={}
        for key in ('room_id','house_id','source_coordinate_array_hash','split_component'):
            testvals={x[key] for x in front_candidates};tr={x[key] for x in fronttrain};dv={x[key] for x in reserved if x['split']=='dev'}
            intersections[key]={'train':len(testvals&tr),'dev':len(testvals&dv)}
        cut={x['house_id'] for x in front_candidates if x['bucket']=='indoor_3dfront_cutaway'}
        natural={x['house_id'] for x in front_candidates if x['bucket']=='indoor_3dfront_natural'}
        h=[x for x in self.candidates if x['bucket']=='indoor_hssd_ood'];code=[x for x in self.candidates if x['bucket']=='object_3dcodedata']
        audit=dict(front_train_dev_intersections=intersections,front_camera_bucket_house_intersection=len(cut&natural),
            all_front_selected_from_frozen_test=all(x['split']=='test' for x in front_candidates),
            hssd_house_unique=len(h)==len({x['house_id'] for x in h}),
            codedata_generator_unique=len(code)==len({x['generator'] for x in code}),
            codedata_seed000_selected=sum(x['seed']==0 for x in code),
            codedata_exact_official_seed_overlap=sum(x['official_exact_generator_seed_overlap'] for x in code),
            codedata_same_generator_as_official=sum(x['same_generator_as_official_benchmark'] for x in code),
            intentional_parent_edit_pairs=True,
            overlap_scope='current frozen 3D-FRONT training source; no claim of independence from model pretraining or unindexed external corpora',
            final_test_exclusions_frozen=False)
        assert not any(v for d in intersections.values() for v in d.values())
        assert audit['front_camera_bucket_house_intersection']==0 and audit['hssd_house_unique'] and audit['codedata_generator_unique']
        assert audit['codedata_seed000_selected']==0 and audit['codedata_exact_official_seed_overlap']==0
        dump(self.out/'leakage_audit.json',audit)
        # Unique assets counted once, including parent/edit reuse.
        unique={};unknown=[]
        for x in self.candidates:
            for f in x['expected_downloads']:
                k=(f['repo'],f['revision'],f['path'])
                if f['bytes'] is None:unknown.append(k)
                unique[k]=f
        known=sum(f['bytes'] or 0 for f in unique.values())
        missing=sum(v.get('shortfall',0) for v in self.details.values())
        budget=dict(stage1_asset_download_bytes=0,unique_known_asset_bytes=known,unique_known_asset_gb=known/1e9,
            asset_files=len(unique),unknown_asset_sizes=len(set(unknown)),hard_download_budget_bytes=15*10**9,
            provisional_derived_output_reserve_bytes=5*10**9,
            known_assets_plus_output_reserve_within_15gb=known+5*10**9<=15*10**9,
            missing_candidates=missing,whole_test100_estimate_complete=missing==0 and not unknown,
            stage2_authorized_to_start=False,
            stage2_hold_reason='Candidate quotas incomplete or verified difficulty unavailable; no automatic rule relaxation or asset downloads.')
        dump(self.out/'download_budget_report.json',budget)
        dump(self.out/'selected_asset_inventory.json',list(unique.values()))
        # Reserve candidates now; deliberately do not impersonate final 100-task exclusions.
        rows(self.out/'provisional_candidate_exclusions.jsonl',[
            {k:x.get(k) for k in ['candidate_id','bucket','isolation_key','house_id','generator','seed','objaverse_uid']}
            for x in self.candidates])
        dump(self.out/'test100_candidates_manifest.json',dict(manifest_name=self.policy['manifest_name'],
            seed=self.seed,stage=1,frozen=False,requested_candidate_total=139,candidate_count=len(self.candidates),
            target_total=100,target_difficulty_split=self.policy['target_difficulty_split'],bucket_summary=self.details,
            candidates=self.candidates))
        dump(self.out/'stage1_summary.json',dict(completed=True,frozen=False,all_candidate_quotas_met=missing==0,
            candidate_count=len(self.candidates),bucket_summary=self.details,budget=budget,
            assets_downloaded=0,metadata_download_receipts=self.remote_files))

    def run(self):
        front=self.front();hssd=self.hssd();self.code();self.oxl();self.edits(front,hssd);self.audit()
        print(json.dumps({'stage1_complete':True,'candidates':len(self.candidates),'buckets':{k:v['selected'] for k,v in self.details.items()}},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();Build(args.source,args.out).run()
