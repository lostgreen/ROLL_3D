"""Stage official Blender and Ubuntu runtime packages in the task directory only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import re
import shlex
import subprocess
import urllib.parse
import os

ROOT = Path('/data/zgw/claude_code_teacher_pilot_20261128/runtime/factory_blender')
BLENDER_SHA = '7b888b36cf5bd7e35d495eb9717f7a9b645ea5f2fb4fe9850991800b8f08d531'
PACKAGES = ['xvfb','xauth','x11-xkb-utils','xkb-data','libxkbcommon0','libegl1','libegl-mesa0','libgl1-mesa-dri','fonts-dejavu-core']


def hash_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, urls, sha):
    dest = ROOT/'downloads'/name
    if dest.is_file() and hash_file(dest) == sha:
        return dest
    part = dest.with_suffix(dest.suffix+'.partial')
    for url in urls:
        for proxy in ('http://10.66.72.150:11080','http://oversea-squid1.jp.txyun:11080',''):
            argv=['curl','--location','--silent','--fail','--connect-timeout','7','--speed-time','16','--speed-limit','1000','--max-time','420','--proxy',proxy,'--output',str(part),url]
            if subprocess.run(argv).returncode == 0 and part.exists() and hash_file(part)==sha:
                part.replace(dest)
                return dest
    raise RuntimeError('Unable to retrieve SHA-verified '+name)


def package(row):
    url, _, _, _ = shlex.split(row)
    file = Path(urllib.parse.urlparse(url).path).name
    pkg=file.split('_')[0]
    stanzas=subprocess.check_output(['apt-cache','show',pkg],text=True).split('\n\n')
    sha=next(re.search(r'^SHA256: (\w+)$',s,re.M).group(1) for s in stanzas if re.search(r'^Filename: .*/'+re.escape(file)+r'$',s,re.M))
    dest=fetch(file,[url.replace('http://','https://'),url.replace('http://archive.ubuntu.com','https://mirrors.tuna.tsinghua.edu.cn'),url],sha)
    return dest


def prepare_display():
    rows=subprocess.check_output(['apt-get','--print-uris','-qq','--no-install-recommends','install',*PACKAGES],text=True).splitlines()
    with ThreadPoolExecutor(max_workers=4) as pool:
        deps=list(pool.map(package,[row for row in rows if row.startswith("'")]))
    sysroot=ROOT/'display';sysroot.mkdir(exist_ok=True)
    for deb in deps:subprocess.run(['dpkg-deb','-x',str(deb),str(sysroot)],check=True)
    (ROOT/'display_receipt.json').write_text(json.dumps({p.name:hash_file(p) for p in deps},indent=2))
    return len(deps)


def prepare_blender():
    name='blender-4.2.10-linux-x64.tar.xz'
    arch=fetch(name,[x+'/'+name for x in ('https://download.blender.org/release/Blender4.2','https://mirrors.ocf.berkeley.edu/blender/release/Blender4.2','https://mirrors.tuna.tsinghua.edu.cn/blender/release/Blender4.2')], BLENDER_SHA)
    out=ROOT/'blender-4.2.10';out.mkdir(exist_ok=True)
    subprocess.run(['tar','-xJf',str(arch),'-C',str(out),'--strip-components=1'],check=True)
    (ROOT/'blender_receipt.json').write_text(json.dumps(dict(archive=str(arch),sha256=BLENDER_SHA,binary=str(out/'blender'))))
    return str(out/'blender')


if __name__=='__main__':
    (ROOT/'downloads').mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={'blender':pool.submit(prepare_blender),'display':pool.submit(prepare_display)}
        for label, job in tasks.items():
            try: print(label,job.result(),flush=True)
            except Exception as exc: print(label,'FAILED',str(exc)[:200],flush=True)
    if not all((ROOT/f'{n}_receipt.json').exists() for n in tasks):raise SystemExit(1)
