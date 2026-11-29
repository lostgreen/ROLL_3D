"""Finish downloaded benchmark layouts without running a model or Blender."""
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import time
import zipfile

ROOT = Path('/m2v_intern/xuboshen/benchmarks/3dcodefactory_eval')
BASE = ROOT.parent


def dump(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def wait_for_download():
    until = time.monotonic() + 48 * 3600
    while time.monotonic() < until:
        progress = json.loads((ROOT / 'progress.json').read_text())
        if progress['stage'] in ('complete', 'incomplete'):
            return progress
        pidfile = BASE / 'download_parallel_20261128.pid'
        if pidfile.exists():
            proc = Path('/proc') / pidfile.read_text().strip()
            if not proc.exists() or (proc / 'stat').read_text().split()[2] == 'Z':
                return progress
        time.sleep(60)
    raise TimeoutError('Benchmark download exceeded 48 hours')


def finalize():
    progress = wait_for_download()
    for attempt in range(3):
        if progress['stage'] == 'complete':
            break
        with (BASE / ('resume_%d.log' % attempt)).open('a') as log:
            subprocess.run([sys.executable, str(BASE / 'download_factory_benchmarks.py'),
                            '--root', str(ROOT), '--workers', '8'], stdout=log,
                           stderr=subprocess.STDOUT, timeout=48 * 3600)
        progress = json.loads((ROOT / 'progress.json').read_text())
    assert progress['stage'] == 'complete', 'Download retries exhausted; inspect progress.json'
    gym = ROOT / 'BlenderGym'
    archive = gym / 'data/bench_data.zip'
    unpack = gym / 'unpacked'
    stamp = gym / 'extraction_receipt.json'
    if not stamp.exists():
        unpack.mkdir(exist_ok=True)
        with zipfile.ZipFile(archive) as stream:
            members = stream.infolist()
            for item in members:
                path = Path(item.filename)
                mode = item.external_attr >> 16
                assert not path.is_absolute() and '..' not in path.parts
                assert not stat.S_ISLNK(mode)
            required = sum(item.file_size for item in members)
            assert shutil.disk_usage(unpack).free > required + 1024 ** 3
            stream.extractall(unpack)  # Python verifies each member CRC while extracting.
        data = unpack / 'bench_data'
        assert data.is_dir()
        copied = 0
        for blend in (data / 'blender_files').iterdir():
            if blend.suffix != '.blend':
                continue
            task, start, end = blend.stem.rsplit('_', 2)
            for index in range(int(start), int(end) + 1):
                destination = data / (task + str(index)) / 'blender_file.blend'
                assert destination.parent.is_dir()
                shutil.copy2(blend, destination)
                copied += 1
        dump(stamp, dict(zip_members=len(members), expanded_bytes=required,
                         zip_crc_verified=True, per_case_blends=copied))
    target = gym / 'repo/bench_data'
    if not target.exists():
        target.symlink_to(unpack / 'bench_data', target_is_directory=True)
    codebench = ROOT / '3DCodeBench'
    categories = codebench / 'repo/benchmark/categories'
    categories.mkdir(exist_ok=True)
    count = 0
    for source in sorted((codebench / 'data/3DCodeBench').iterdir()):
        if source.is_dir():
            dest = categories / source.name
            if not dest.exists():
                dest.symlink_to(source, target_is_directory=True)
            count += 1
    summary = dict(public_downloads_verified=True, model_evaluation_started=False,
                   data_root=str(ROOT), blenderworld_tasks=len(list((ROOT / 'BlenderWorld/data').glob('bw_*'))),
                   codebench_categories=count, blendergym=json.loads(stamp.read_text()),
                   followups=['Render 3DCodeBench image references from pinned GT factories before image-to-3D.',
                              'Materialize P3D image/assembly inputs from the separate Fusion 360 archives.',
                              'Install benchmark-specific evaluation dependencies before inference.'])
    dump(ROOT / 'public_release_receipt.json', summary)
    dump(ROOT / 'preparation_status.json', dict(stage='public_releases_prepared', **summary))
    print(json.dumps(summary))


if __name__ == '__main__':
    dump(ROOT / 'preparation_status.json', dict(stage='waiting_for_downloads', started_at=time.time()))
    try:
        finalize()
    except Exception as exc:
        dump(ROOT / 'preparation_status.json', dict(stage='failed', error=type(exc).__name__, detail=str(exc)[:180]))
        raise
