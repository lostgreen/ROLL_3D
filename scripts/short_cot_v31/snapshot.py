"""Copy compact immutable response artifacts for incremental review, no wire logs."""
import json
from pathlib import Path
import tarfile
from common import OUT,sha,read

def main():
    files=set()
    for directory in ['rewrites','review_repairs']:
        for p in (OUT/directory).rglob('*'):
            if p.is_file() and p.name not in ['request.json.gz','response.sse']:
                # Do not capture partially written provider response files.
                complete=(p.parent/'validation.json').exists() or p.name=='selection.json'
                if complete:files.add(p)
    for name in ['rewrite_status.json','rewrite_results.json']:
        p=OUT/name
        if p.exists():files.add(p)
    dst=OUT/'outputs_snapshot.tar.gz'
    with tarfile.open(dst,'w:gz') as t:
        for p in sorted(files):t.add(p,arcname=str(p.relative_to(OUT)))
    print(json.dumps(dict(status=read(OUT/'rewrite_status.json'),bytes=dst.stat().st_size,sha256=sha(dst))))

if __name__=='__main__':main()
