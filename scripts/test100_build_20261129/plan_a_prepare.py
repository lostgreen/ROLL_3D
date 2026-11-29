#!/usr/bin/env python3
"""Pinned, bounded downloads for Plan A. Never execute downloaded scripts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
from urllib.parse import quote


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main(root,baseline,source):
    root.mkdir(parents=True,exist_ok=True);ready=root/'ready';ready.mkdir(exist_ok=True)
    candidates=json.loads((baseline/'test100_candidates_v2.json').read_text())['candidates']
    pilot=json.loads((baseline/'pilot/case_inputs.json').read_text())
    dump(ready/'hssd_inputs.json',[c for c in pilot if c['source']=='HSSD'])
    code=[dict(c,from_initial_pool=True) for c in candidates if c['source']=='3DCodeData']
    initial_generators={c['generator'] for c in code}
    # One deterministic alternate seed for every remaining generator; the
    # workers stop after filling existing 6/8/7 candidate quotas.
    official=json.loads((baseline/'official_3dcodebench_generator_seed_list.json').read_text())
    pairs={(x['generator'],x['seed']) for x in official['pairs']};reserve={}
    with (source/'indexes/3dcodedata_instances.jsonl').open() as f:
        for line in f:
            x=json.loads(line);g=x['family'];seed=x['seed']
            loc=(x.get('family_seed0_geo_complexity_proxy') or {}).get('loc_nonblank_noncomment')
            if g in initial_generators or not 10<=seed<=50 or (g,seed) in pairs or loc is None:continue
            rank=hashlib.sha256(('plan_a_20261129:'+x['id']).encode()).hexdigest()
            if g not in reserve or rank<reserve[g][0]:reserve[g]=(rank,x)
    revision=code[0]['expected_downloads'][0]['revision'];repo='YipengGao/3DCodeBench'
    for g,(rank,x) in sorted(reserve.items(),key=lambda item:item[1][0]):
        loc=x['family_seed0_geo_complexity_proxy']['loc_nonblank_noncomment']
        code.append(dict(candidate_id='plan_a_reserve__'+hashlib.sha256(x['id'].encode()).hexdigest()[:12],source_id=x['id'],source='3DCodeData',
            generator=g,seed=x['seed'],directory=x['directory'],proxy_difficulty='L1' if loc<=250 else ('L2' if loc<=600 else 'L3'),
            representative_seed0_geo_loc=loc,from_initial_pool=False,expected_downloads=[]))
    assert len(code)==len({c['generator'] for c in code})==212
    assert all(c['seed'] and (c['generator'],c['seed']) not in pairs for c in code)
    code_files=[]
    for c in code:
        c['expected_downloads']=[dict(repo=repo,revision=revision,path=c['directory'].rstrip('/')+'/'+c['source_id']+'.py')]
        code_files.extend(c['expected_downloads'])
    oxl=[dict(c) for c in candidates if c['source']=='Objaverse-XL'];assert len(oxl)==40
    spec=importlib.util.spec_from_file_location('index_prep',source/'prepare_indexes.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    http=mod.Prep(root/'http_metadata',64*1024*1024)
    # Paths-info reads only lightweight metadata, never render/mesh contents.
    for start in range(0,len(code_files),80):
        seq=code_files[start:start+80]
        response=http.session().post(f'https://huggingface.co/api/datasets/{repo}/paths-info/{revision}',json={'paths':[x['path'] for x in seq],'expand':False},timeout=(15,60));response.raise_for_status()
        info={x['path']:x for x in response.json()}
        for entry in seq:
            remote=info[entry['path']];entry.update(bytes=remote['size'],git_oid=remote.get('oid'),lfs_sha256=(remote.get('lfs') or {}).get('oid'))
    all_files={}
    for c in code+oxl:
        for item in c['expected_downloads']:
            assert Path(item['path']).suffix in ['.py','.glb']
            all_files[(item['repo'],item['revision'],item['path'])]=dict(item)
    scripts_bytes=sum(x['bytes'] for x in all_files.values() if x['path'].endswith('.py'))
    oxl_bytes=sum(x['bytes'] for x in all_files.values() if x['path'].endswith('.glb'))
    assert scripts_bytes<=40000000 and oxl_bytes<=1500000000
    dump(root/'plan_a_policy.json',dict(version='A_20261129',final_test_frozen=False,codedata_quota=dict(Counter(c['proxy_difficulty'] for c in code if c['from_initial_pool'])),
        codedata_source='local_complete_script_only',codedata_initial_count=21,codedata_max_generator_attempts=212,
        construction_timeout_seconds=120,oxl_candidates=40,oxl_quota={'L1':13,'L2':19,'L3':8},
        hssd_remaining_download_gate='two_pilot_houses_visual_and_structural_acceptance',local_edit_candidate_count=24,local_edits_constructed=False,
        expected_source_script_bytes=scripts_bytes,expected_oxl_source_bytes=oxl_bytes))
    old_receipts=json.loads((baseline/'pilot/download_receipts.json').read_text());old_by_key={(x['repo'],x['revision'],x['path']):x for x in old_receipts.values()}
    receipts={};failures=[]
    def fetch(entry):
        key=(entry['repo'],entry['revision'],entry['path']);target=root/'assets'/entry['repo'].replace('/','__')/entry['path']
        target.parent.mkdir(parents=True,exist_ok=True);expected=entry.get('lfs_sha256') or entry.get('git_oid') or entry.get('sha256')
        assert expected
        def valid(path):
            if not path.is_file() or path.stat().st_size!=entry['bytes']:return None
            data=path.read_bytes();sha=hashlib.sha256(data).hexdigest();digest=sha if len(expected)==64 else hashlib.sha1(('blob '+str(len(data))+'\0').encode()+data).hexdigest()
            return sha if digest==expected else None
        reused=False;sha=valid(target)
        if not sha and key in old_by_key:
            old=Path(old_by_key[key]['local_path']);sha=valid(old)
            if sha:
                if target.exists() or target.is_symlink():target.unlink()
                target.symlink_to(old);reused=True
        if not sha:
            url=f'https://huggingface.co/datasets/{entry["repo"]}/resolve/{entry["revision"]}/'+quote(entry['path'],safe='/')
            try:data,_=http.request(url.replace('https://huggingface.co/','https://hf-mirror.com/',1),entry['bytes'],True,None)
            except Exception:data,_=http.request(url,entry['bytes'],False,None)
            assert len(data)==entry['bytes'],'short_transfer'
            tmp=target.with_suffix(target.suffix+'.partial');tmp.write_bytes(data)
            sha=valid(tmp);assert sha,'source_hash_mismatch';tmp.replace(target)
        if target.suffix=='.glb':assert target.open('rb').read(4)==b'glTF'
        return key,dict(entry,local_path=str(target),sha256=sha,source_hash_verified=True,reused_from_pilot=reused)
    def progress():
        dump(root/'download_status.json',dict(complete=False,expected_files=len(all_files),verified_files=len(receipts),failed_files=len(failures),
            verified_bytes=sum(x['bytes'] for x in receipts.values()),reused_files=sum(x['reused_from_pilot'] for x in receipts.values()),
            latest_failure=failures[-1] if failures else None))
        dump(root/'source_download_failures.json',failures)
    # Prioritize the original21 and all40 Objaverse assets. The native workers
    # can start as soon as their ready manifest is published.
    groups=[('oxl',oxl),('codedata_initial',code[:21]),('codedata_reserve',code[21:])]
    for label,items in groups:
        seq=[all_files[(x['repo'],x['revision'],x['path'])] for c in items for x in c['expected_downloads']]
        with ThreadPoolExecutor(max_workers=6) as pool:
            pending={pool.submit(fetch,entry):entry for entry in seq}
            for future in as_completed(pending):
                try:key,receipt=future.result();receipts[key]=receipt
                except Exception as e:failures.append(dict(path=pending[future]['path'],error=type(e).__name__+': '+str(e)[:180]))
                progress()
        ready_cases=[]
        for case in items:
            c=dict(case);local=[receipts.get((x['repo'],x['revision'],x['path'])) for x in c['expected_downloads']]
            if any(x is None for x in local):continue
            c['local_assets']=local
            if c['source']=='3DCodeData':c.update(local_script_path=local[0]['local_path'],script_sha256=local[0]['sha256'])
            ready_cases.append(c)
        if label=='oxl':dump(ready/'oxl_inputs.json',ready_cases)
        elif label=='codedata_initial':dump(ready/'codedata_initial_inputs.json',ready_cases)
        else:
            initial=json.loads((ready/'codedata_initial_inputs.json').read_text());dump(ready/'codedata_inputs.json',initial+ready_cases)
    dump(root/'source_download_receipts.json',list(receipts.values()));dump(root/'source_download_failures.json',failures)
    summary=dict(complete=True,verified_files=len(receipts),failed_files=len(failures),verified_bytes=sum(x['bytes'] for x in receipts.values()),
        script_count=sum(x['path'].endswith('.py') for x in receipts.values()),oxl_count=sum(x['path'].endswith('.glb') for x in receipts.values()),
        original_code_glbs_or_images_downloaded=False,remaining_hssd_download_started=False,final_test_frozen=False)
    dump(root/'download_status.json',summary);print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    a=p.parse_args();main(a.root,a.baseline,a.source)
