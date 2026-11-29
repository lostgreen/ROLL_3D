"""Fetch the four public benchmark releases used by 3DCodeFactory.

No model calls or GPU jobs. Revisions, exact download lists, and verified
checksums are stored next to the data. Partial downloads can be resumed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import threading
import time
from urllib.parse import quote

import requests

SOURCES = {
    'BlenderWorld': ('QwenLM/BlenderWorld', 'Qwen/BlenderWorld', ''),
    'P3D-Bench': ('SpatiaOS/P3D-Bench', 'SpatiaOS/P3D-Bench', ''),
    '3DCodeBench': ('gaoypeng/3dcodebench', 'YipengGao/3DCode', '3DCodeBench'),
    'BlenderGym': ('richard-guyunqi/BlenderGym-Open', 'richard-guyunqi/BG_bench_data', ''),
}
CODE_REVISIONS = {
    'BlenderWorld': 'dd4f3571faed4ed45cc720ac94835534b9f67836',
    'P3D-Bench': '983866fcbba8a275c0b8731418ef4579e6858aff',
    '3DCodeBench': '42c7780ed3fcbd466f17f058f62e7996233777f7',
    'BlenderGym': '67c8b48bf8c548c701b6873db6fcc6527d756385',
}
HTTP = threading.local()
HF_ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')
DOWNLOAD_PROXY = os.environ.get('BENCH_DOWNLOAD_PROXY')
MIRROR_MIN_BYTES = int(os.environ.get('BENCH_MIRROR_MIN_BYTES', '1048576'))


def http(mirror=False):
    key = 'mirror_session' if mirror else 'session'
    if not hasattr(HTTP, key):
        session = requests.Session()
        if mirror and DOWNLOAD_PROXY:
            session.trust_env = False
            session.proxies = {'http': DOWNLOAD_PROXY, 'https': DOWNLOAD_PROXY}
        setattr(HTTP, key, session)
    return getattr(HTTP, key)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def get(url):
    for attempt in range(5):
        try:
            response = http().get(url, timeout=(20, 90))
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 15))


def inventory(root, name):
    github, hub, prefix = SOURCES[name]
    folder = root / name
    repo = folder / 'repo'
    folder.mkdir(parents=True, exist_ok=True)
    commit = CODE_REVISIONS[name]
    check = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                           capture_output=True, text=True)
    marker = repo / '.source_revision.json'
    ready = check.returncode == 0 and check.stdout.strip() == commit
    if marker.exists():
        ready = json.loads(marker.read_text())['commit'] == commit
    if not ready:
        if repo.exists():
            repo.rename(folder / ('repo.incomplete_' + str(time.time_ns())))
        archive = folder / ('source_' + commit + '.tar.gz')
        if not archive.exists():
            response = get('https://codeload.github.com/' + github + '/tar.gz/' + commit)
            temporary = archive.with_suffix('.partial')
            temporary.write_bytes(response.content)
            temporary.replace(archive)
        unpack = folder / 'source_unpack'
        unpack.mkdir(exist_ok=True)
        with tarfile.open(archive) as stream:
            members = stream.getmembers()
            for item in members:
                path = Path(item.name)
                if path.is_absolute() or '..' in path.parts or not (item.isfile() or item.isdir()):
                    raise ValueError('Unsafe source archive member')
            stream.extractall(unpack)
        roots = [x for x in unpack.iterdir() if x.is_dir()]
        assert len(roots) == 1
        roots[0].rename(repo)
        dump(marker, dict(commit=commit, method='github-codeload',
                          archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
    meta_path = folder / 'dataset_revision.json'
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text())
    else:
        metadata = get('https://huggingface.co/api/datasets/' + hub + '/revision/main').json()
        dump(meta_path, {k: metadata.get(k) for k in ('id', 'sha', 'gated', 'private')})
    revision = metadata['sha']
    endpoint = 'https://huggingface.co/api/datasets/' + hub + '/tree/' + revision
    if prefix:
        endpoint += '/' + prefix
    endpoint += '?recursive=true&expand=false&limit=1000'
    files = []
    while endpoint:
        response = get(endpoint)
        for row in response.json():
            if row['type'] == 'file':
                path = Path(row['path'])
                if path.is_absolute() or '..' in path.parts:
                    raise ValueError('Unsafe release path')
                lfs = row.get('lfs') or {}
                files.append(dict(path=row['path'], size=row['size'],
                                  lfs_sha256=lfs.get('oid'), git_oid=row.get('oid')))
        endpoint = response.links.get('next', {}).get('url')
    result = dict(name=name, github='https://github.com/' + github,
                  code_commit=commit, dataset=hub, dataset_revision=revision,
                  prefix=prefix, files=files, file_count=len(files),
                  bytes=sum(x['size'] for x in files))
    dump(folder / 'download_manifest.json', result)
    return result


def hashes(path, size):
    sha256 = hashlib.sha256()
    git = hashlib.sha1(('blob ' + str(size) + '\0').encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha256.update(block)
            git.update(block)
    return sha256.hexdigest(), git.hexdigest()


def verify(path, row):
    if not path.is_file() or path.stat().st_size != row['size']:
        return None
    sha256, git = hashes(path, row['size'])
    expected = row['lfs_sha256'] or row['git_oid']
    actual = sha256 if row['lfs_sha256'] else git
    if expected and actual != expected:
        return None
    return sha256


def download(root, manifest, row):
    folder = root / manifest['name'] / 'data'
    dest = folder / row['path']
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = verify(dest, row)
    if existing:
        return dict(path=row['path'], sha256=existing, bytes=row['size'], reused=True)
    partial = dest.with_name(dest.name + '.partial')
    suffix = ('/datasets/' + manifest['dataset'] + '/resolve/' +
              manifest['dataset_revision'] + '/' + quote(row['path'], safe='/'))
    for attempt in range(6):
        try:
            mirror = HF_ENDPOINT != 'https://huggingface.co' and row['size'] >= MIRROR_MIN_BYTES and attempt < 3
            endpoint = HF_ENDPOINT if mirror else 'https://huggingface.co'
            url = endpoint + suffix
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= row['size'] and offset:
                partial.unlink()
                offset = 0
            headers = {'Range': 'bytes=' + str(offset) + '-'} if offset else {}
            with http(mirror).get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if offset and response.status_code == 206:
                    assert response.headers.get('Content-Range', '').startswith('bytes ' + str(offset) + '-')
                    mode = 'ab'
                else:
                    mode = 'wb'
                with partial.open(mode) as stream:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            stream.write(block)
            checksum = verify(partial, row)
            if checksum is None:
                partial.unlink(missing_ok=True)
                raise ValueError('Release checksum/size mismatch: ' + row['path'])
            partial.replace(dest)
            return dict(path=row['path'], sha256=checksum, bytes=row['size'], reused=False,
                        download_endpoint=endpoint)
        except (requests.RequestException, ValueError, AssertionError):
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/m2v_intern/xuboshen/benchmarks/3dcodefactory_eval'))
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    progress = dict(stage='inventory',started_at=time.time(),benchmarks={},errors=[])
    dump(root/'progress.json', progress)
    manifests = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(inventory, root, name): name for name in SOURCES}
        for future in as_completed(tasks):
            name = tasks[future]
            try:
                manifest = future.result()
                manifests[name] = manifest
                progress['benchmarks'][name] = dict(stage='downloading', total_files=manifest['file_count'],
                    total_bytes=manifest['bytes'], completed_files=0, completed_bytes=0)
            except Exception as exc:
                progress['errors'].append(dict(name=name,stage='inventory',error=type(exc).__name__,detail=str(exc)[:180]))
            dump(root/'progress.json', progress)
    progress['stage'] = 'downloading'
    dump(root/'progress.json',progress)
    receipts = {name: [] for name in manifests}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, root, manifest, row): (name, row)
                   for name, manifest in manifests.items() for row in manifest['files']}
        for future in as_completed(futures):
            name, row = futures[future]
            try:
                result = future.result()
                receipts[name].append(result)
                state = progress['benchmarks'][name]
                state['completed_files'] += 1
                state['completed_bytes'] += row['size']
            except Exception as exc:
                progress['errors'].append(dict(name=name,stage='download',path=row['path'],error=type(exc).__name__,detail=str(exc)[:180]))
            progress['updated_at'] = time.time()
            dump(root / 'progress.json', progress)
    for name, manifest in manifests.items():
        receipts[name].sort(key=lambda x:x['path'])
        dump(root/name/'verified_files.json',receipts[name])
        state=progress['benchmarks'][name]
        state['stage']='verified' if len(receipts[name])==manifest['file_count'] else 'incomplete'
        dump(root/'progress.json',progress)
    progress['stage']='complete' if not progress['errors'] else 'incomplete'
    progress['finished_at']=time.time()
    dump(root/'progress.json',progress)
    print(json.dumps(progress))
    if progress['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
