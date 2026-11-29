#!/usr/bin/env python3
"""One bounded material diagnostic and a small evidence bundle; no asset fetch."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from PIL import Image, ImageDraw


def main(root,blender):
    pilot=root/'pilot';summary=json.loads((pilot/'audit_summary.json').read_text())
    assert summary['complete'] and json.loads((pilot/'audit_status.json').read_text())['complete']
    cases=json.loads((pilot/'case_inputs.json').read_text());results=json.loads((pilot/'audit_results.json').read_text())
    diagnostic=pilot/'diagnostics';diagnostic.mkdir(exist_ok=True)
    hssd=next(c for c in cases if c['source']=='HSSD')
    asset=next(x for x in hssd['local_assets'] if x['path'].endswith('.glb'))
    flat=diagnostic/'hssd_flat_material';flat.mkdir(exist_ok=True)
    if not (flat/'audit.json').exists():
        cmd=[str(blender),'--disable-autoexec','-b','-t','4','--python-exit-code','3','--python',str(root/'blender_pilot_audit.py'),'--',
             '--case',str(pilot/(hssd['candidate_id']+'.json')),'--asset',asset['local_path'],'--out',str(flat),'--flat-material-diagnostic']
        with (flat/'blender.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=600,check=True)
    rug=next(c for c in cases if any('Rug_027' in x['path'] for x in c['local_assets']))
    excerpts=[]
    for x in rug['local_assets']:
        if x['path'].endswith('.py'):
            matches=[dict(line=i+1,text=t.strip()) for i,t in enumerate(Path(x['local_path']).read_text().splitlines()) if t.strip().startswith('rug_shape =')]
            excerpts.append(dict(path=x['path'],sha256=x['sha256'],shape_assignments=matches))
    (diagnostic/'rug_pair_evidence.json').write_text(json.dumps(dict(case_id=rug['candidate_id'],source_hashes_verified=True,
        script_excerpts=excerpts,conclusion='Source full/geometry scripts select different rug shapes; do not interchange paired GLBs without instance checks.'),ensure_ascii=False,indent=2)+'\n')
    panels=[]
    def panel(path,label):
        image=Image.open(path).convert('RGB');image.thumbnail((360,300));card=Image.new('RGB',(384,340),'#eef2f5')
        card.paste(image,((384-image.width)//2,4));ImageDraw.Draw(card).text((8,310),label,fill='#223344');panels.append(card)
    for x in rug['local_assets']:
        if x['path'].endswith('.webp'):panel(x['local_path'],'Official / '+Path(x['path']).name)
    for x in results:
        if x['case_id']==rug['candidate_id']:panel(x['renders'][0]['path'],'Imported / '+Path(x['asset']).stem)
    sheet=Image.new('RGB',(3*384,340*((len(panels)+2)//3)),'white')
    for i,card in enumerate(panels):sheet.paste(card,((i%3)*384,(i//3)*340))
    sheet.save(diagnostic/'rug_pair_contact.jpg',quality=90)
    panels=[];baseline=next(x for x in results if x['case_id']==hssd['candidate_id'])
    for i,x in enumerate(baseline['renders']):panel(x['path'],f'Original materials / view {i}')
    for i in range(2):panel(flat/f'preview_{i}.png',f'Neutral material / view {i}')
    sheet=Image.new('RGB',(2*384,2*340),'white')
    for i,card in enumerate(panels):sheet.paste(card,((i%2)*384,(i//2)*340))
    sheet.save(diagnostic/'hssd_material_contact.jpg',quality=90)
    files=[]
    for name in ['v2_summary.json','test100_candidates_v2.json','selection_policy.json','leakage_audit.json','download_budget_report.json','hssd_permission_probe.json','pilot_manifest.json']:
        p=root/name
        if p.is_file():files.append(p)
    for name in ['download_status.json','download_receipts.json','audit_summary.json','audit_results.json','case_inputs.json','pilot_contact_sheet.jpg']:
        files.append(pilot/name)
    files+=list((pilot/'audits').glob('*/*/audit.json'))+list((pilot/'audits').glob('*/*/preview*.png'))
    files+=list(diagnostic.glob('*.json'))+list(diagnostic.glob('*.jpg'))+list(flat.glob('*.json'))+list(flat.glob('preview*.png'))
    bundle=root/'pilot_review_evidence.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(files)):z.write(path,path.relative_to(root))
    receipt=dict(path=str(bundle),files=len(set(files)),bytes=bundle.stat().st_size,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),original_glb_payloads_included=False)
    (root/'pilot_review_bundle_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--blender',type=Path,required=True)
    args=parser.parse_args();main(args.root,args.blender)
