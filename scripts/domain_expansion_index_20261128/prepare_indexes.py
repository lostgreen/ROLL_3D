#!/usr/bin/env python3
"""Prepare bounded, pinned metadata only. Never download or execute 3D assets."""
import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import time
from urllib.parse import quote

import requests

PINS = {
    'hssd/hssd-hab': '4369cb9876214c7fbebcf552eb532380e4d287e4',
    'hssd/hssd-scenes': '05778c2a54a97a827e13b662e48fa6a509d7af00',
    'hssd/hssd-models': '208ea6bc22d863bbc1cbaef1829b3e646600dfb6',
    'InternRobotics/InternScenes': '808c1d0669904b6c775189607afdc39011c87728',
    'allenai/objaverse-xl': 'ee4fa27ac534725e24fd1a73c0dcdaccdee75819',
    'YipengGao/3DCodeBench': 'b9ebb354234efcec00573e31917a07fe11603742',
    '3DCodeFactory/3DCodeFactory': '3e626fae85b9faece48b4e47e7a62d3c688d7244',
}
GIT_PINS = {
    'princeton-vl/infinigen': '53033dd55c7191cbc436be6ffbb63c026935a509',
    'InternRobotics/InternScenes': '68c235131c9353fee15256f8c81e79b532a9bdd4',
}
OFFICIAL_PROXY = 'http://oversea-squid1.jp.txyun:11080'
MIRROR_PROXY = 'http://10.66.28.231:11080'
ALLOWED = ('.json', '.jsonl', '.csv', '.yaml', '.yml', '.md', '.txt', '.py', '.gin', '.parquet')
FORBIDDEN = ('.glb', '.gltf', '.blend', '.obj', '.usd', '.usdz', '.zip', '.tar', '.gz', '.zst', '.png', '.jpg', '.webp')


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


class Prep:
    def __init__(self, root, budget):
        self.root, self.budget = root, budget
        self.lock, self.local = threading.Lock(), threading.local()
        self.reserved = 0
        self.receipts, self.states = {}, {}
        self.root.mkdir(parents=True, exist_ok=True)
        receipt = root / 'download_receipts.json'
        if receipt.exists():
            self.receipts = json.loads(receipt.read_text())
        self.candidates = []
        self.fetch_bytes = 0

    def session(self, mirror=False):
        key = 'mirror' if mirror else 'official'
        if not hasattr(self.local, key):
            s = requests.Session()
            s.trust_env = False
            proxy = MIRROR_PROXY if mirror else OFFICIAL_PROXY
            s.proxies = {'http': proxy, 'https': proxy}
            s.headers['User-Agent'] = 'ROLL3D-metadata-only/1.0'
            setattr(self.local, key, s)
        return getattr(self.local, key)

    def request(self, url, cap, mirror=False, byte_range=None):
        for attempt in range(3):
            try:
                headers = {'Range':f'bytes={byte_range[0]}-{byte_range[1]}', 'Accept-Encoding':'identity'} if byte_range else {}
                started = time.monotonic()
                with self.session(mirror).get(url, timeout=(15, 40), stream=True, headers=headers) as r:
                    r.raise_for_status()
                    if byte_range and (r.status_code != 206 or r.headers.get('Content-Range') !=
                                       f'bytes {byte_range[0]}-{byte_range[1]}/{byte_range[2]}'):
                        raise ValueError('server did not honor exact byte range')
                    length = r.headers.get('Content-Length')
                    if length and int(length) > cap:
                        raise ValueError('response exceeds byte cap')
                    chunks, size = [], 0
                    for block in r.iter_content(256 * 1024):
                        if time.monotonic() - started > 120:
                            raise requests.Timeout('bounded metadata request deadline')
                        size += len(block)
                        if size > cap:
                            raise ValueError('stream exceeds byte cap')
                        chunks.append(block)
                    return b''.join(chunks), r.links
            except requests.HTTPError as e:
                if e.response.status_code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
            except requests.RequestException:
                if attempt == 2:
                    raise
            time.sleep(1 + attempt * 2)

    def api(self, url):
        data, links = self.request(url, 4 * 1024 * 1024)
        with self.lock:
            self.fetch_bytes += len(data)
            if self.fetch_bytes > 64 * 1024 * 1024:
                raise ValueError('API metadata transfer cap exceeded')
        return json.loads(data), links

    def ranged(self, url, size, mirror=False):
        chunk = 4 * 1024 * 1024
        ranges = [(start, min(size-1,start+chunk-1), size) for start in range(0,size,chunk)]
        def one(span):
            data, _ = self.request(url, span[1]-span[0]+1, mirror, span)
            if len(data) != span[1]-span[0]+1:
                raise ValueError('short metadata range')
            return data
        with ThreadPoolExecutor(max_workers=8) as pool:
            return b''.join(pool.map(one, ranges))

    def content(self, url, cap, mirror=False):
        if cap > 16 * 1024 * 1024:
            return self.ranged(url, cap, mirror)
        return self.request(url, cap, mirror)[0]

    def tree(self, repo, prefix='', recursive=False):
        url = ('https://huggingface.co/api/datasets/' + repo + '/tree/' + PINS[repo]
               + ('/' + quote(prefix, safe='/') if prefix else '')
               + '?recursive=' + str(recursive).lower() + '&expand=false&limit=1000')
        rows = []
        while url:
            page, links = self.api(url)
            rows.extend(page)
            if len(rows) > 30000:
                raise ValueError('metadata tree entry cap exceeded')
            url = links.get('next', {}).get('url')
        write_json(self.root / 'inventories' / repo.replace('/', '__') / (prefix.replace('/', '__') or 'root'), rows)
        return rows

    def download(self, source, remote, url, size=None, oid=None, lfs=None, cap=128 * 1024 * 1024):
        p = Path(remote)
        plain_license = p.name in ('LICENSE', 'COPYING', 'NOTICE')
        if p.is_absolute() or '..' in p.parts or (not remote.endswith(ALLOWED) and not plain_license) or remote.endswith(FORBIDDEN):
            raise ValueError('non-metadata path forbidden: ' + remote)
        if remote.startswith(('3DCodeBench/', '3DCodeBench_ModelLogs/', '3DCodeBench_extra_ablation_logs/')):
            raise ValueError('evaluation payload forbidden')
        target = self.root / 'metadata' / source / p
        key = str(target.relative_to(self.root))
        expected = lfs or oid
        old = self.receipts.get(key)
        if target.is_file() and old:
            data = target.read_bytes()
            if hashlib.sha256(data).hexdigest() == old['sha256']:
                return target
        reserve = size if size is not None else min(cap, 1024 * 1024)
        if reserve > cap:
            raise ValueError('file exceeds byte cap')
        with self.lock:
            existing = sum(r['bytes'] for r in self.receipts.values())
            if existing + self.reserved + reserve > self.budget:
                raise ValueError('download budget exhausted')
            self.reserved += reserve
        try:
            mirror_used = False
            prefetch = self.root / 'seed/prefetch' / source / p
            if prefetch.is_file() and url.startswith('https://raw.githubusercontent.com/'):
                data = prefetch.read_bytes()
                if len(data) > min(cap, reserve):
                    raise ValueError('prefetch exceeds byte cap')
            elif url.startswith('https://huggingface.co/') and size and size >= 1024 * 1024:
                try:
                    data = self.content(url.replace('https://huggingface.co/', 'https://hf-mirror.com/', 1), min(cap, reserve), True)
                    mirror_used = True
                except (requests.RequestException, ValueError):
                    data = self.content(url, min(cap, reserve))
            else:
                data = self.content(url, min(cap, reserve))
            if size is not None and len(data) != size:
                raise ValueError('size mismatch')
            sha = hashlib.sha256(data).hexdigest()
            git = hashlib.sha1(('blob ' + str(len(data)) + '\0').encode() + data).hexdigest()
            if expected and expected != (sha if lfs else git):
                raise ValueError('source hash mismatch')
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + '.partial')
            temp.write_bytes(data)
            temp.replace(target)
            with self.lock:
                self.receipts[key] = dict(bytes=len(data), sha256=sha, source_hash=expected,
                    source_hash_verified=bool(expected), pinned_url=url, mirror_used=mirror_used,
                    local_prefetch=prefetch.is_file() and url.startswith('https://raw.githubusercontent.com/'))
            return target
        finally:
            with self.lock:
                self.reserved -= reserve

    def hf(self, repo, row, source=None):
        return self.download(source or repo.replace('/', '__'), row['path'],
            'https://huggingface.co/datasets/' + repo + '/resolve/' + PINS[repo] + '/' + quote(row['path'], safe='/'),
            size=row.get('size'), oid=row.get('oid'), lfs=(row.get('lfs') or {}).get('oid'))

    def parallel_files(self, repo, rows, source=None):
        paths, errors = [], []
        with ThreadPoolExecutor(max_workers=10) as pool:
            jobs = {pool.submit(self.hf, repo, r, source): r['path'] for r in rows}
            for job in as_completed(jobs):
                try:
                    paths.append(job.result())
                except Exception as e:
                    errors.append({'path': jobs[job], 'error': self.fingerprint(e)})
        return paths, errors

    @staticmethod
    def fingerprint(e):
        if isinstance(e, requests.HTTPError):
            return 'HTTP_' + str(e.response.status_code)
        return type(e).__name__ + ': ' + str(e).split('https://')[0][:140]

    def save_status(self):
        with self.lock:
            write_json(self.root / 'download_receipts.json', self.receipts)
            write_json(self.root / 'status.json', dict(sources=self.states,
                downloaded_files=len(self.receipts), downloaded_bytes=sum(x['bytes'] for x in self.receipts.values()),
                byte_cap=self.budget, api_metadata_bytes=self.fetch_bytes, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))

    def hssd(self):
        repo = 'hssd/hssd-hab'
        rows = []
        for p in ('metadata', 'semantics', 'semantics/scenes', 'scenes'):
            rows.extend(r for r in self.tree(repo, p) if r['type'] == 'file' and r['path'].endswith(('.json', '.csv')))
        rootrows = self.tree(repo)
        rows.extend(r for r in rootrows if r['type'] == 'file' and r['path'].endswith(('.json', '.yaml', '.md')))
        paths, errors = self.parallel_files(repo, rows)
        # Asset trees are inventoried only; no GLBs or model archive is fetched.
        scene_assets = self.tree('hssd/hssd-scenes', 'scenes')
        asset_map = {Path(x['path']).stem: x for x in scene_assets if x['type'] == 'file'}
        metadata_root = self.root / 'metadata' / repo.replace('/', '__')
        rooms, scenes = [], []
        for p in sorted((metadata_root / 'scenes').glob('*.scene_instance.json')):
            sid = p.name.split('.')[0]
            sem = metadata_root / 'semantics' / 'scenes' / (sid + '.semantic_config.json')
            objects = json.loads(p.read_text()).get('object_instances', [])
            regions = json.loads(sem.read_text()).get('region_annotations', []) if sem.exists() else []
            scenes.append(dict(source='HSSD', unit='whole_house', id=sid, object_count=len(objects),
                region_count=len(regions), scene_glb_bytes=(asset_map.get(sid) or {}).get('size'),
                metadata_path=str(p), asset_downloaded=False, difficulty=None, eligibility='candidate_pending_split_freeze'))
            for i, region in enumerate(regions):
                poly = region.get('poly_loop', [])
                n = sum(point_in_region(o.get('translation'), region) for o in objects)
                vertices = len(poly)
                concave = polygon_concave(poly)
                bucket = 'L1' if n <= 12 and not concave else ('L2' if n <= 25 and not concave else 'L3')
                rooms.append(dict(source='HSSD', unit='region', id=f'{sid}:{i}', house_id=sid,
                    room_name=region.get('name'), room_type=region.get('label'), object_origin_count_proxy=n,
                    object_count_method='XZ point-in-polygon plus region height; object origins, not mesh centroids',
                    polygon_vertices=vertices, concave_polygon=concave, difficulty_proxy=bucket,
                    difficulty_is_ground_truth=False, support_depth=None, opening_count=None,
                    too_sparse_for_initial_pool=n < 5, eligibility='candidate_pending_split_freeze'))
        write_rows(self.root / 'indexes/hssd_scenes.jsonl', scenes)
        write_rows(self.root / 'indexes/hssd_regions.jsonl', rooms)
        self.candidates.extend(rooms)
        return dict(status='ready' if not errors else 'partial', scenes=len(scenes), regions=len(rooms),
            room_types=dict(Counter(x['room_type'] for x in rooms)), difficulty_proxy=dict(Counter(x['difficulty_proxy'] for x in rooms)),
            download_errors=errors[:8], errors=len(errors), model_library_gated=True, assets_downloaded=0)

    def internscenes(self):
        repo = 'InternRobotics/InternScenes'
        root = self.tree(repo)
        self.tree(repo, 'Scenes_info')
        # The layout archive is catalogued, deliberately not downloaded.
        attempt = dict(path='Scenes_info/scene_name_list_final.json', size=366876)
        error = None
        try:
            self.hf(repo, attempt)
        except Exception as e:
            error = self.fingerprint(e)
        github = self.github_metadata('InternRobotics/InternScenes', lambda p:
            p in ('README.md', 'data/README.md', 'LICENSE', 'LICENSE.md', 'InternScenes/InternScenes_Gen/total_scene_ids.json',
                  'data/Layout_info/scannet/scene0000_00/layout.json'))
        names = self.root / 'metadata/InternRobotics__InternScenes_code/InternScenes/InternScenes_Gen/total_scene_ids.json'
        gen_ids = json.loads(names.read_text()) if names.exists() else []
        public = [dict(source='InternScenes-public-Gen-names', unit='scene_name', id=x,
            room_type=x.split('/')[0], provenance='public Gen ID list, not all InternScenes',
            object_count=None, difficulty_proxy=None, layout_downloaded=False,
            eligibility='candidate_pending_layout_access_and_upstream_source_dedup') for x in gen_ids]
        write_rows(self.root / 'indexes/internscenes_public_gen_names.jsonl', public)
        return dict(status='gated_layout_public_names_ready' if error else 'scene_names_only', access_error=error,
            layout_archive_bytes=next(r['size'] for r in root if r['path'] == 'Layout_info.tar.gz'),
            archive_downloaded=False, github=github, public_gen_names=len(public),
            public_room_type_counts=dict(Counter(x['room_type'] for x in public)), full_layout_bucketing_available=False,
            requirement='existing authorized HF credential and explicit later archive budget; shared asset library is separate')

    def oxl(self):
        repo = 'allenai/objaverse-xl'
        rows = []
        for prefix in ('github', 'sketchfab', 'smithsonian', 'thingiverse'):
            rows.extend(r for r in self.tree(repo, prefix) if r['type'] == 'file')
        write_json(self.root / 'indexes/objaverse_available_metadata.json', rows)
        # Public, useful standalone subsets; 797MB GitHub / 340MB Thingiverse deferred.
        selected = [r for r in rows if r['path'] in ('sketchfab/sketchfab.parquet', 'smithsonian/smithsonian.parquet')]
        paths, errors = self.parallel_files(repo, selected)
        import pyarrow.parquet as pq
        summary = []
        out = self.root / 'indexes/objaverse_candidates.jsonl'
        out.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with out.open('w') as dest:
            for p in sorted(paths):
                pf = pq.ParquetFile(p)
                columns = pf.schema_arrow.names
                types, licenses = Counter(), Counter()
                for batch in pf.iter_batches(batch_size=4096):
                    for row in batch.to_pylist():
                        typ = str(row.get('fileType', '')).lower().lstrip('.')
                        types[typ] += 1
                        licenses[str(row.get('license', 'unknown'))[:160]] += 1
                        if typ not in ('glb', 'blend'):
                            continue
                        item = dict(source='Objaverse-XL', unit='object', id=row.get('fileIdentifier'),
                            sha256=row.get('sha256'), file_type=typ, license=row.get('license'),
                            provider=row.get('source') or p.parent.name, metadata=row.get('metadata'),
                            file_size_bytes=None, category=None, difficulty_proxy=None,
                            eligibility='candidate_pending_license_category_size_and_overlap_checks')
                        dest.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
                        count += 1
                summary.append(dict(path=str(p), rows=pf.metadata.num_rows, columns=columns,
                    file_types=dict(types), licenses_top10=licenses.most_common(10)))
        write_json(self.root / 'indexes/objaverse_schema_summary.json', summary)
        return dict(status='ready_subset' if not errors else 'partial', sources=summary,
            glb_blend_candidates=count, errors=errors[:5],
            deferred_metadata=[{'path':r['path'],'bytes':r['size']} for r in rows if r not in selected],
            assets_downloaded=0, note='No reliable universal category or asset byte-size field; filters deferred rather than fabricated.')

    def code_data(self):
        repo = 'YipengGao/3DCodeBench'
        dirs = [r for r in self.tree(repo, '3DCodeData') if r['type'] == 'directory']
        instances, prototypes = [], []
        for r in dirs:
            name = Path(r['path']).name
            match = re.fullmatch(r'(.+)_(\d{3,})', name)
            if not match:
                continue
            family, seed = match.group(1), int(match.group(2))
            row = dict(source='3DCodeData', unit='procedural_instance', id=name, family=family, seed=seed,
                revision=PINS[repo], directory=r['path'], code_path=f'{r["path"]}/{name}.py',
                geo_code_path=f'{r["path"]}/{name}_geo.py', code_path_inferred=True,
                official_benchmark_same_generator=True, exact_test_overlap_checked=False,
                eligibility='candidate_pending_official_seed0_and_generator_overlap_policy')
            instances.append(row)
            if seed == 0:
                prototypes.append(row)
        # Download one full+geometry text pair per family, never all meshes/images or parquet.
        files = [dict(path=row[k]) for row in prototypes for k in ('code_path', 'geo_code_path')]
        paths, errors = self.parallel_files(repo, files)
        metrics = {}
        for p in paths:
            metric = code_metrics(p)
            metrics[p.parent.name + ('_geo' if p.stem.endswith('_geo') else '')] = metric
        for row in instances:
            seed0 = f'{row["family"]}_000'
            row['family_seed0_geo_complexity_proxy'] = metrics.get(seed0 + '_geo')
            row['complexity_scope'] = 'one representative seed per generator; not measured on this instance'
        write_rows(self.root / 'indexes/3dcodedata_instances.jsonl', instances)
        write_rows(self.root / 'indexes/3dcodedata_representative_code_metrics.jsonl', [dict(id=k, **v) for k,v in sorted(metrics.items())])
        self.candidates.extend(instances)
        return dict(status='ready' if not errors else 'partial', instances=len(instances),
            families=len(set(x['family'] for x in instances)), representative_text_files=len(paths),
            representative_geo_proxy_buckets=dict(Counter(v['loc_proxy_bucket'] for k,v in metrics.items() if k.endswith('_geo'))),
            errors=errors[:12], error_count=len(errors), scripts_executed=0, assets_downloaded=0,
            official_benchmark_same_generator=True, benchmark_directories_downloaded=False)

    def github_metadata(self, repo, select):
        sha = GIT_PINS[repo]
        local_tree = self.root / 'seed/github_trees' / (repo.replace('/', '__') + '.json')
        if local_tree.exists():
            tree = json.loads(local_tree.read_text())
            if tree.get('sha') != sha:
                raise ValueError('prefetched GitHub revision mismatch')
        else:
            tree, _ = self.api(f'https://api.github.com/repos/{repo}/git/trees/{sha}?recursive=1')
        if tree.get('truncated'):
            raise ValueError('GitHub metadata tree truncated')
        rows = [r for r in tree['tree'] if r['type'] == 'blob' and select(r['path'])]
        write_json(self.root / 'inventories' / (repo.replace('/', '__') + '_github.json'),
                   dict(revision=sha, selected=rows))
        paths, errors = [], []
        for r in rows:
            try:
                paths.append(self.download(repo.replace('/', '__') + '_code', r['path'],
                    f'https://raw.githubusercontent.com/{repo}/{sha}/{r["path"]}', r.get('size'), r['sha']))
            except Exception as e:
                errors.append(dict(path=r['path'], error=self.fingerprint(e)))
        return dict(revision=sha, files=len(paths), errors=errors)

    def infinigen(self):
        result = self.github_metadata('princeton-vl/infinigen', lambda p:
            p in ('README.md', 'LICENSE', 'LICENSE.md', 'docs/HelloRoom.md') or
            ('/configs_indoor/' in p and p.endswith(('.gin', '.json', '.py'))))
        folder = self.root / 'metadata/princeton-vl__infinigen_code'
        configs = []
        for p in sorted(folder.rglob('*.gin')):
            text = p.read_text()
            configs.append(dict(source='Infinigen', unit='generator_config', id=str(p.relative_to(folder)),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(), lines=len(text.splitlines()),
                includes=re.findall(r'^\s*include\s+[\'\"]([^\'\"]+)', text, re.M),
                difficulty_proxy=None, eligibility='generation_not_started'))
        write_rows(self.root / 'indexes/infinigen_configs.jsonl', configs)
        return dict(status='config_index_ready' if not result['errors'] else 'partial', **result,
            configs=len(configs), installed=False, scenes_generated=0)

    def existing(self):
        seed = self.root / 'seed'
        split = seed / 'split_manifest.csv'
        counts = Counter()
        train, reserved = [], []
        if split.exists():
            with split.open() as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                counts[r['split']] += 1
                row = dict(source='3D-FRONT-existing', unit='room', id=r['room_id'], **r,
                    eligibility='existing_train_candidate' if r['split']=='train' else 'reserved_eval_no_training')
                (train if r['split']=='train' else reserved).append(row)
            # Check group leakage, keeping frozen IDs unchanged.
            overlaps = {}
            for field in ('room_id','house_id','source_coordinate_array_hash','split_component'):
                groups = {s:{r[field] for r in rows if r['split']==s} for s in counts}
                overlaps[field] = {a+'__'+b:len(groups[a] & groups[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
            if any(v for d in overlaps.values() for v in d.values()):
                raise ValueError('frozen 3D-FRONT split leakage')
            write_json(self.root / 'indexes/existing_split_audit.json', dict(counts=counts, overlaps=overlaps,
                split_sha256=hashlib.sha256(split.read_bytes()).hexdigest()))
            write_rows(self.root / 'indexes/existing_3dfront_train.jsonl', train)
            write_rows(self.root / 'indexes/reserved_3dfront_dev_test.jsonl', reserved)
            self.candidates.extend(train)
        sample = seed / 'factory_candidates.jsonl'
        factory_rows = [json.loads(x) for x in sample.read_text().splitlines()] if sample.exists() else []
        write_rows(self.root / 'indexes/factory_audit_candidates.jsonl', factory_rows)
        self.candidates.extend(x for x in factory_rows if x.get('backend') == 'blender')
        return dict(status='ready' if counts else 'missing_frozen_split', frozen_3dfront_counts=dict(counts),
            factory_audited_tasks=len(factory_rows), factory_blender_tasks=sum(x.get('backend')=='blender' for x in factory_rows),
            factory_new_shards_downloaded=0, audit_is_random_domain_sample=False)

    def source_cards(self):
        errors, files = [], 0
        for repo in PINS:
            try:
                # Cards are small public provenance text, never training payloads.
                self.hf(repo, dict(path='README.md'))
                files += 1
            except Exception as e:
                errors.append(dict(repo=repo, error=self.fingerprint(e)))
        return dict(status='ready' if not errors else 'partial', files=files, errors=errors)

    def run(self):
        write_json(self.root / 'source_locks.json', dict(huggingface=PINS, github=GIT_PINS,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), download_cap_bytes=self.budget,
            no_assets=True, no_training=True, no_model_api_calls=True))
        funcs = {'existing': self.existing, 'HSSD': self.hssd, 'InternScenes': self.internscenes,
                 'Objaverse-XL': self.oxl, '3DCodeData': self.code_data, 'Infinigen': self.infinigen,
                 'source_cards': self.source_cards}
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(fn): name for name,fn in funcs.items()}
            for job in as_completed(jobs):
                name = jobs[job]
                try:
                    self.states[name] = job.result()
                except Exception as e:
                    self.states[name] = dict(status='failed', error=self.fingerprint(e))
                self.save_status()
                print(json.dumps({'source':name,'status':self.states[name]['status']}, ensure_ascii=False), flush=True)
        write_rows(self.root / 'indexes/unified_candidates.jsonl', self.candidates)
        self.save_status()
        status = json.loads((self.root / 'status.json').read_text())
        status['complete'] = True
        status['all_sources_ready'] = all(v['status'] not in ('failed','gated','partial','gated_layout_public_names_ready') for v in self.states.values())
        status['output_bytes'] = sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
        status['assets_downloaded'] = 0
        write_json(self.root / 'status.json', status)
        return 1 if any(v['status']=='failed' for v in self.states.values()) else 0


def point_in_region(point, region):
    if not point or len(point) != 3:
        return False
    poly = region.get('poly_loop', [])
    if len(poly) < 3:
        return False
    lo, hi = region.get('min_bounds'), region.get('max_bounds')
    if lo and hi and not (lo[1] - 0.05 <= point[1] <= hi[1] + 0.05):
        return False
    x, z = point[0], point[2]
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        ax, az = poly[i][0], poly[i][2]
        bx, bz = poly[j][0], poly[j][2]
        if ((az > z) != (bz > z)) and x < (bx-ax)*(z-az)/(bz-az)+ax:
            inside = not inside
        j = i
    return inside


def polygon_concave(poly):
    signs = set()
    for i in range(len(poly)):
        a,b,c = poly[i-2], poly[i-1], poly[i]
        cross = (b[0]-a[0])*(c[2]-b[2]) - (b[2]-a[2])*(c[0]-b[0])
        if abs(cross) > 1e-6:
            signs.add(cross > 0)
    return len(signs) > 1


def code_metrics(path):
    text = path.read_text(errors='replace')
    loc = sum(bool(x.strip()) and not x.lstrip().startswith('#') for x in text.splitlines())
    names, parse_error = Counter(), None
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else '')
                if any(k in name.lower() for k in ('boolean','bevel','curve','geometry','modifier','array','subsurf','node')):
                    names[name] += 1
    except SyntaxError as e:
        parse_error = f'SyntaxError:{e.lineno}'
    return dict(code_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
        loc_nonblank_noncomment=loc, loc_proxy_bucket='L1' if loc < 250 else ('L2' if loc <= 600 else 'L3'),
        ast_feature_calls=dict(names), parse_error=parse_error, executed=False,
        note='LoC is code length, affected by helper/material boilerplate; not a geometric difficulty label.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--max-download-mib', type=int, default=512)
    args = parser.parse_args()
    if not str(args.root.resolve()).startswith('/m2v_intern/xuboshen/'):
        raise SystemExit('Output must be under /m2v_intern/xuboshen/')
    raise SystemExit(Prep(args.root, args.max_download_mib * 1024 * 1024).run())
