#!/usr/bin/env python3
"""Download only the explicit small pilot; fixed revisions, hashes, byte caps."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import threading
import time
from urllib.parse import quote


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


class Download:
    def __init__(self,root,source):
        self.root,self.source=root,source;self.lock=threading.Lock();self.done=0
        spec=importlib.util.spec_from_file_location('prep',source/'prepare_indexes.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        self.http=m.Prep(root/'pilot_metadata',64*1024*1024)
        self.manifest=json.loads((root/'pilot_manifest.json').read_text());self.receipts={}
        self.folder=root/'pilot';self.folder.mkdir(exist_ok=True)
        if (self.folder/'download_receipts.json').exists():self.receipts=json.loads((self.folder/'download_receipts.json').read_text())

    def progress(self,**kw):
        with self.lock:
            dump(self.folder/'download_status.json',dict(complete=False,verified_files=len(self.receipts),
                verified_bytes=sum(x['bytes'] for x in self.receipts.values()),session_transferred_bytes=self.done,**kw))

    def transfer(self,file):
        repo,rev,path,size=file['repo'],file['revision'],file['path'],file['bytes']
        assert Path(path).suffix.lower() in ['.glb','.py','.webp','.png','.jpg']
        assert not Path(path).is_absolute() and '..' not in Path(path).parts
        target=self.folder/'assets'/repo.replace('/','__')/path;target.parent.mkdir(parents=True,exist_ok=True)
        key=str(target.relative_to(self.folder));expected=file.get('lfs_sha256') or file.get('git_oid')
        def verify(p):
            if not p.exists() or p.stat().st_size!=size:return None
            sha=hashlib.sha256();git=hashlib.sha1(('blob '+str(size)+'\0').encode())
            with p.open('rb') as f:
                for block in iter(lambda:f.read(4*1024*1024),b''):sha.update(block);git.update(block)
            if expected and expected!=(sha.hexdigest() if file.get('lfs_sha256') else git.hexdigest()):return None
            return sha.hexdigest()
        valid=verify(target)
        url=f'https://huggingface.co/datasets/{repo}/resolve/{rev}/'+quote(path,safe='/')
        if not valid:
            parts=target.with_suffix(target.suffix+'.parts');parts.mkdir(exist_ok=True)
            chunk=4*1024*1024;spans=[(start,min(start+chunk,size)-1,size) for start in range(0,size,chunk)]
            def one(span):
                p=parts/str(span[0]);length=span[1]-span[0]+1
                if p.exists() and p.stat().st_size==length:return p
                byte_range=None if len(spans)==1 else span
                try:
                    data,_=self.http.request(url.replace('https://huggingface.co/','https://hf-mirror.com/',1),length,True,byte_range)
                except Exception:
                    data,_=self.http.request(url,length,False,byte_range)
                if len(data)!=length:raise ValueError('short asset range')
                p.write_bytes(data)
                with self.lock:self.done+=len(data)
                self.progress(current_file=path)
                return p
            with ThreadPoolExecutor(max_workers=6) as pool:downloaded=list(pool.map(one,spans))
            tmp=target.with_suffix(target.suffix+'.partial')
            with tmp.open('wb') as dest:
                for p in downloaded:dest.write(p.read_bytes())
            tmp.replace(target);valid=verify(target)
            if not valid:raise ValueError('asset hash mismatch')
            for p in downloaded:p.unlink()
            parts.rmdir()
        if target.suffix=='.glb':assert target.open('rb').read(4)==b'glTF'
        self.receipts[key]=dict(bytes=size,sha256=valid,source_hash=expected,source_hash_verified=bool(expected),
            repo=repo,revision=rev,path=path,local_path=str(target))
        dump(self.folder/'download_receipts.json',self.receipts);self.progress(current_file=path)
        return self.receipts[key]

    def run(self):
        files={}
        for case in self.manifest['cases']:
            for f in case['expected_downloads']:files[(f['repo'],f['revision'],f['path'])]=dict(f)
        total=sum(x['bytes'] for x in files.values());assert total<=self.manifest['hard_download_cap_bytes']
        # Retrieve independent Git/LFS digests for every selected file before transfer.
        grouped={}
        for key,f in files.items():grouped.setdefault((f['repo'],f['revision']),[]).append(f)
        for (repo,rev),seq in grouped.items():
            response=self.http.session().post(f'https://huggingface.co/api/datasets/{repo}/paths-info/{rev}',json={'paths':[f['path'] for f in seq],'expand':False},timeout=(15,40));response.raise_for_status()
            info={x['path']:x for x in response.json()}
            for f in seq:
                remote=info[f['path']];assert remote['size']==f['bytes']
                f.update(git_oid=remote.get('oid'),lfs_sha256=(remote.get('lfs') or {}).get('oid'))
        dump(self.folder/'exact_download_manifest.json',list(files.values()))
        self.progress(expected_asset_bytes=total)
        for f in files.values():self.transfer(f)
        cases=[]
        for case in self.manifest['cases']:
            case=dict(case);case['local_assets']=[self.receipts[str((self.folder/'assets'/f['repo'].replace('/','__')/f['path']).relative_to(self.folder))] for f in case['expected_downloads']]
            if case['bucket']=='indoor_hssd_ood':
                regionid=int(case['region_id'].split(':')[-1]);p=self.source/'metadata/hssd__hssd-hab/semantics/scenes'/(case['house_id']+'.semantic_config.json')
                case['semantic_region']=json.loads(p.read_text())['region_annotations'][regionid]
            if case['bucket']=='object_3dcodedata':
                import ast
                own=next(x for x in case['local_assets'] if x['path'].endswith('_geo.py'))
                text=Path(own['local_path']).read_text();ast.parse(text)
                loc=sum(bool(x.strip()) and not x.lstrip().startswith('#') for x in text.splitlines())
                case.update(selected_seed_geo_loc=loc,selected_seed_loc_grade='L1' if loc<=250 else ('L2' if loc<=600 else 'L3'))
            cases.append(case)
        dump(self.folder/'case_inputs.json',cases)
        result=dict(complete=True,case_count=len(cases),verified_files=len(self.receipts),verified_bytes=sum(x['bytes'] for x in self.receipts.values()),
            all_source_hashes_verified=all(x['source_hash_verified'] for x in self.receipts.values()),
            downloaded_full_candidate_pool=False,final_test_frozen=False)
        dump(self.folder/'download_status.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    a=p.parse_args();Download(a.root,a.source).run()
