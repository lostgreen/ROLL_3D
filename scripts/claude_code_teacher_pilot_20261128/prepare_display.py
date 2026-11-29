"""Use a matching X server pair still available in the host's signed Ubuntu index."""
from prepare_factory_blender import *


def staged_display():
    # The host's cached .17 update is retired; the signed focal release version
    # remains on the mirror, and the two packages must use the same version.
    pins={'xvfb':'2:1.20.8-2ubuntu2','xserver-common':'2:1.20.8-2ubuntu2'}
    packages=[p for p in PACKAGES if p not in pins]+[f'{k}={v}' for k,v in pins.items()]
    rows=subprocess.check_output(['apt-get','--print-uris','-qq','--no-install-recommends','install',*packages],text=True).splitlines()
    with ThreadPoolExecutor(max_workers=4) as pool:
        deps=list(pool.map(package,[row for row in rows if row.startswith("'")]))
    sysroot=ROOT/'display';sysroot.mkdir(exist_ok=True)
    for deb in deps:subprocess.run(['dpkg-deb','-x',str(deb),str(sysroot)],check=True)
    binaries=[sysroot/'usr/bin'/name for name in ('Xvfb','xvfb-run','xauth','xkbcomp')];assert all(p.is_file() for p in binaries)
    (ROOT/'display_receipt.json').write_text(json.dumps({p.name:hash_file(p) for p in deps},indent=2))
    print('verified packages',len(deps))

if __name__=='__main__':staged_display()
