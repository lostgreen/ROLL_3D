"""Cache the official Fusion 360 archives needed by P3D image/assembly tasks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import struct
import threading
import time
import zlib

import requests

ROOT = Path('/m2v_intern/xuboshen/benchmarks/3dcodefactory_eval/P3D-Bench/upstream/fusion360')
BASE = 'https://fusion-360-gallery-dataset.s3-us-west-2.amazonaws.com/assembly/a1.0.0/'
LOCK = threading.Lock()
STATE = dict(stage='downloading', started_at=time.time(), archives={}, errors=[])


def save():
    path = ROOT / 'progress.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(STATE, indent=2) + '\n')
    temp.replace(path)


def update(name, **values):
    with LOCK:
        STATE['archives'].setdefault(name, {}).update(values)
        STATE['updated_at'] = time.time()
        save()


def verify(path, size):
    assert path.stat().st_size == size
    with path.open('rb') as stream:
        header = stream.read(32)
        assert header[:6] == b'7z\xbc\xaf\x27\x1c'
        start_crc, offset, length, next_crc = struct.unpack('<IQQI', header[8:])
        assert zlib.crc32(header[12:]) == start_crc
        assert 32 + offset + length <= size
        stream.seek(32 + offset)
        crc = 0
        remaining = length
        while remaining:
            block = stream.read(min(remaining, 1024 * 1024))
            assert block
            crc = zlib.crc32(block, crc)
            remaining -= len(block)
        assert crc == next_crc
        stream.seek(0)
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def download(index):
    name = 'a1.0.0_%02d.7z' % index
    url = BASE + name
    dest = ROOT / 'archives' / name
    partial = dest.with_suffix('.7z.partial')
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            response = requests.head(url, allow_redirects=True, timeout=(20, 60))
            response.raise_for_status()
            size = int(response.headers['Content-Length'])
            etag = response.headers.get('ETag')
            update(name, url=url, total_bytes=size, etag=etag, stage='downloading')
            if dest.exists():
                sha = verify(dest, size)
            else:
                offset = partial.stat().st_size if partial.exists() else 0
                if offset == size:
                    sha = verify(partial, size)
                    partial.replace(dest)
                    update(name, stage='verified', completed_bytes=size, sha256=sha,
                           header_crc_verified=True)
                    return
                if offset > size:
                    partial.unlink()
                    offset = 0
                headers = {'Range': 'bytes=%d-' % offset} if offset else {}
                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                    r.raise_for_status()
                    append = bool(offset and r.status_code == 206)
                    if append:
                        assert r.headers.get('Content-Range', '').startswith('bytes %d-' % offset)
                    else:
                        offset = 0
                    last = time.monotonic()
                    with partial.open('ab' if append else 'wb') as stream:
                        for block in r.iter_content(1024 * 1024):
                            if block:
                                stream.write(block)
                                offset += len(block)
                            if time.monotonic() - last > 3:
                                update(name, completed_bytes=offset)
                                last = time.monotonic()
                sha = verify(partial, size)
                partial.replace(dest)
            update(name, stage='verified', completed_bytes=size, sha256=sha,
                   header_crc_verified=True)
            return
        except (requests.RequestException, AssertionError, ValueError) as exc:
            update(name, last_error=type(exc).__name__, attempt=attempt + 1)
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 20))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(download, index): index for index in range(11)}
        for future in as_completed(jobs):
            try:
                future.result()
            except Exception as exc:
                with LOCK:
                    STATE['errors'].append(dict(index=jobs[future], error=type(exc).__name__))
                    save()
    with LOCK:
        STATE.update(stage='complete' if not STATE['errors'] else 'incomplete', finished_at=time.time())
        save()
    print(json.dumps(dict(stage=STATE['stage'], archive_count=len(STATE['archives']), errors=STATE['errors'])))
    if STATE['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
