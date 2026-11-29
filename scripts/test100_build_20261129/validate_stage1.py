#!/usr/bin/env python3
"""Independently verify candidate hard filters; do not claim mesh/render readiness."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def check(root):
    p=json.loads((root/'selection_policy.json').read_text())
    m=json.loads((root/'test100_candidates_manifest.json').read_text())
    audit=json.loads((root/'leakage_audit.json').read_text())
    budget=json.loads((root/'download_budget_report.json').read_text())
    candidates=m['candidates'];groups={b:[x for x in candidates if x['bucket']==b] for b in p['buckets']}
    assert len({x['candidate_id'] for x in candidates})==len(candidates)
    assert sum(x['target_count'] for x in p['buckets'].values())==100
    assert not m['frozen'] and all(x['verified_difficulty'] is None for x in candidates)
    for b in ['indoor_3dfront_cutaway','indoor_3dfront_natural']:
        assert all(x['split']=='test' for x in groups[b])
        assert len({x['house_id'] for x in groups[b]})==len(groups[b])
    cut={x['house_id'] for x in groups['indoor_3dfront_cutaway']}
    natural={x['house_id'] for x in groups['indoor_3dfront_natural']}
    assert not cut&natural
    for key,pairs in audit['front_train_dev_intersections'].items():assert all(v==0 for v in pairs.values()),key
    hssd=groups['indoor_hssd_ood']
    assert len({x['house_id'] for x in hssd})==len(hssd)
    assert all(x['expected_download_bytes']<=180000000 and x['object_origin_count_proxy']>=5 for x in hssd)
    official={(x['generator'],x['seed']) for x in json.loads((root/'official_3dcodebench_generator_seed_list.json').read_text())['pairs']}
    code=groups['object_3dcodedata']
    assert len(official)==212 and len({x['generator'] for x in code})==len(code)
    assert all(10<=x['seed']<=50 and (x['generator'],x['seed']) not in official for x in code)
    oxl=groups['object_objaverse_xl']
    assert all(x['license'] in ['CC-BY','CC0','Public Domain'] and 50000<=x['file_size_bytes']<=25600000 for x in oxl)
    assert all(x['proxy_difficulty'] is None and x['connected_components'] is None for x in oxl)
    inventory=json.loads((root/'selected_asset_inventory.json').read_text())
    assert len({(x['repo'],x['revision'],x['path']) for x in inventory})==len(inventory)
    assert sum(x['bytes'] or 0 for x in inventory)==budget['unique_known_asset_bytes']
    assert budget['stage1_asset_download_bytes']==0 and not budget['stage2_authorized_to_start']
    asset_extensions={'.glb','.blend','.obj','.usd','.png','.jpg','.webp'}
    found=[str(x.relative_to(root)) for x in root.rglob('*') if x.is_file() and x.suffix.lower() in asset_extensions]
    assert not found
    matrices={b:{**{d:sum(x['proxy_difficulty']==d for x in xs) for d in ['L1','L2','L3']},
        'unknown':sum(x['proxy_difficulty'] is None for x in xs),'total':len(xs)} for b,xs in groups.items()}
    report=dict(passed=True,candidate_count=len(candidates),proxy_matrix=matrices,
        hard_leakage_checks_passed=True,asset_files=0,verified_render_tasks=0,
        candidate_shortfalls={b:p['buckets'][b]['candidate_pool_count']-len(xs) for b,xs in groups.items()},
        budget=budget,stage2_started=False,final_test100_frozen=False,
        selected_asset_inventory_sha256=hashlib.sha256((root/'selected_asset_inventory.json').read_bytes()).hexdigest())
    (root/'validation_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    check(p.parse_args().root)
