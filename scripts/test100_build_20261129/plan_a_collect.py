#!/usr/bin/env python3
"""Small review snapshots; original assets and logs stay on the remote disk."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

from PIL import Image,ImageDraw


def read(path,default=None):return json.loads(path.read_text()) if path.exists() else default
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def sheet(panels,path,cols=3):
    if not panels:return
    out=Image.new('RGB',(384*cols,330*((len(panels)+cols-1)//cols)),'#edf1f4')
    for i,(file,label) in enumerate(panels):
        im=Image.open(file).convert('RGBA');bg=Image.new('RGBA',im.size,'#dfe6ec');im=Image.alpha_composite(bg,im).convert('RGB');im.thumbnail((370,290))
        x=(i%cols)*384;y=(i//cols)*330;out.paste(im,(x+(384-im.width)//2,y+3));ImageDraw.Draw(out).text((x+8,y+300),label[:58],fill='#223344')
    out.save(path,quality=92)


def main(root):
    out=root/'review';out.mkdir(exist_ok=True)
    result=dict(final_test_frozen=False,download=read(root/'download_status.json'),codedata=read(root/'codedata/summary.json',read(root/'codedata_status.json')),
        oxl=read(root/'oxl/summary.json',read(root/'oxl_status.json')),hssd=read(root/'hssd/summary.json',read(root/'hssd_status.json')))
    files=[];hssd=[];panels=[];patches=[]
    for case in read(root/'hssd/results.json',[]):
        row=dict(case);receipt=Path(case.get('receipt',''))
        if receipt.is_file():
            audit=read(receipt);files.append(receipt)
            row.update({k:audit.get(k) for k in ['geometric_cleanup_gate','double_sided_provenance_gate','camera_gate','two_sided_patch_gate','texture_presence_gate','untouched_mesh_gate','camera_search_candidates']})
            unresolved=[x for x in audit['repairs'] if not x['applied']]
            row['unresolved_reasons']=dict(Counter(x.get('reason','unknown') for x in unresolved))
            row['conflict_reasons']=dict(Counter(c.get('reason','unknown') for x in unresolved for c in x.get('attribute_conflicts',x.get('conflicts',[]))))
            row['unresolved_examples']=[{k:x.get(k) for k in ['object','reason','attribute_gate_pass','bbox_gate_pass','double_sided_provenance_gate']} for x in unresolved[:3]]
            row['previews']=[{k:x.get(k) for k in ['path','near_foreground_fraction_0_5m','lens_mm','primary_candidate','numeric_preview_pass']} for x in audit.get('previews',[])]
            row['max_cleaned_bbox_delta_m']=max((x.get('bbox_max_delta_m',0) for x in audit['repairs'] if x['applied']),default=0)
            for i,p in enumerate(audit.get('previews',[])):
                files.append(Path(p['path']));panels.append((p['path'],case.get('house_id','house')+f' view{i} near='+str(round(p['near_foreground_fraction_0_5m'],3))))
            for p in audit.get('representative_side_previews',[]):
                files.append(Path(p['path']));patches.append((p['path'],case.get('house_id','house')+' / side'+str(p['side'])))
        hssd.append(row)
    result['hssd_cases']=hssd;sheet(panels,out/'hssd_camera_contact.jpg',cols=2);sheet(patches,out/'hssd_side_contact.jpg',cols=2)
    code=read(root/'codedata/results.json',[]);accepted=[x for x in code if x.get('accepted')]
    result['codedata_cases']=[{k:x.get(k) for k in ['candidate_id','generator','seed','proxy_difficulty','from_initial_pool','faces','vertices','bound_material_count','truth_blend_bytes','renders']} for x in accepted]
    result['codedata_failure_top']=Counter(x.get('failure_fingerprint','unknown') for x in code if not x.get('accepted')).most_common(6)
    for start in range(0,len(accepted),8):
        panels=[]
        for row in accepted[start:start+8]:
            for p in row.get('renders',[])[:2]:
                files.append(Path(p['path']));panels.append((p['path'],row['generator']+' / '+row['proxy_difficulty']))
        sheet(panels,out/f'codedata_contact_{start//8:02}.jpg',cols=4)
    oxl=read(root/'oxl/results.json',[])
    result['oxl_distributions']=read(root/'oxl/distributions.json')
    result['oxl_difficulty_policy']=read(root/'oxl/difficulty_policy.json')
    result['oxl_difficulty_table']=read(root/'oxl/difficulty_table.json')
    for start in range(0,len(oxl),16):
        panels=[]
        for row in oxl[start:start+16]:
            p=(row.get('renders') or [None])[0]
            if p:
                files.append(Path(p['path']));panels.append((p['path'],str(row.get('category'))+' / '+str(row.get('candidate_difficulty'))+' / '+str(row.get('uid'))[:10]))
        sheet(panels,out/f'oxl_contact_{start//16:02}.jpg',cols=4)
    dump(out/'evidence_summary.json',result)
    for name in ['plan_a_policy.json','download_status.json','codedata/results.json','codedata/summary.json','oxl/results.json','oxl/summary.json','oxl/difficulty_policy.json','oxl/difficulty_table.json','oxl/difficulty_table.csv','oxl/distributions.json','hssd/results.json','hssd/summary.json']:
        path=root/name
        if path.is_file():files.append(path)
    files+=list(out.glob('*.json'))+list(out.glob('*.jpg'))
    bundle=root/'plan_a_review_evidence.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(files)):z.write(path,path.relative_to(root))
    receipt=dict(files=len(set(files)),bytes=bundle.stat().st_size,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),path=str(bundle),source_assets_and_blends_included=False,
        queues_complete={k:bool(result.get(k) and result[k].get('complete')) for k in ['codedata','hssd','oxl']})
    dump(root/'review_bundle_receipt.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
